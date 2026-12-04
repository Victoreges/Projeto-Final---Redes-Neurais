"""V6.8N: separar detecção global e identificação seletiva.

N1 reutiliza G1 e F2 local congelados. N3 mantém o mesmo detector e ajusta
especialistas locais com seleção de atributos exclusivamente no treino.
"""
from dataclasses import dataclass
import json
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from classifiers import encode
from decision_stage import Candidate
from ensemble_calibration import calibrate_individual
from individual_features import specialist_features, LOCAL_DIM
from individual_models import fit_classifier
from diagnostics import ATTR_NAMES

N_METHODS = ('N1_g1_local', 'N3_g1_selected_local')
TOP_K = 9


def selective_mask(labels):
    encode(labels)
    counts = np.asarray(labels, bool).sum(axis=1)
    return (counts == 1) | (counts == 2)


def auc_pair(y, scores):
    """Sem ambas as classes, a separabilidade não está definida."""
    if len(np.unique(y)) != 2:
        return np.nan, np.nan
    return float(roc_auc_score(y, scores)), float(average_precision_score(y, scores))


def selective_metrics(labels, probabilities, gate=None):
    """Dois universos distintos: todos FDIA e apenas k=1/2; sem gate no AUC."""
    y = np.asarray(labels, bool)
    p = np.asarray(probabilities, float)
    mask = selective_mask(labels)
    if p.shape != y.shape or not np.isfinite(p).all():
        raise ValueError('Scores individuais inválidos.')
    rows = []
    for j in range(3):
        result = {}
        for name, m in (('within_attacks', y.any(1)), ('selective', mask)):
            a, b = auc_pair(y[m, j], p[m, j])
            result.update({f'roc_auc_{name}': a, f'pr_auc_{name}': b,
                           f'n_{name}_positive': int(y[m, j].sum()),
                           f'n_{name}_negative': int((~y[m, j]).sum())})
        if gate is not None:
            m = mask & np.asarray(gate, bool)
            a, b = auc_pair(y[m,j], p[m,j])
            result.update(roc_auc_selective_detected=a, pr_auc_selective_detected=b,
                          n_selective_detected_positive=int(y[m,j].sum()),
                          n_selective_detected_negative=int((~y[m,j]).sum()))
        rows.append(result)
    return rows


def select_local(x, labels, channel, top_k=TOP_K):
    """Ranking por |AUC-.5| (equivale a max(AUC,1-AUC)); desempate por índice.

    Não inverte os atributos: a MLP aprende a direção. Em caso de falta de
    positivos/negativos seletivos, preserva todos os atributos do canal.
    """
    own = specialist_features(x, channel, False)
    y = np.asarray(labels, bool)
    mask = selective_mask(labels)
    if len(own) != len(y) or not 1 <= top_k <= LOCAL_DIM or not np.isfinite(own).all():
        raise ValueError('Entrada de seleção inválida.')
    target = y[mask, channel]
    if len(np.unique(target)) != 2:
        return np.arange(LOCAL_DIM), np.full(LOCAL_DIM, np.nan), True
    auc = np.array([roc_auc_score(target, own[mask, i]) for i in range(LOCAL_DIM)])
    order = np.lexsort((np.arange(LOCAL_DIM), -np.round(np.abs(auc - .5), 12)))
    return np.sort(order[:top_k]), auc, False


def selected_input(full, channel, columns):
    own = specialist_features(full, channel, False)
    # Em caso de fallback, preserva inclusive o layout original da matriz.
    return own if len(columns) == LOCAL_DIM else own[:, columns]


@dataclass
class SelectedSpecialists:
    models: list
    columns: list
    details: dict

    def predict(self, full):
        return np.column_stack([m.predict(selected_input(full, j, cols))[:,1]
                                for j,(m,cols) in enumerate(zip(self.models,self.columns))])


def fit_selected_specialists(full, labels, seed, iterations, top_k=TOP_K):
    models, columns, metadata = [], [], {'n_selection_top_k': top_k,
                  'n_selection_partition': 'classifier_train',
                  'n_selection_metric': 'abs(ROC_AUC-0.5), k=1/2'}
    mask = selective_mask(labels)
    for j in range(3):
        cols, auc, fallback = select_local(full, labels, j, top_k)
        models.append(fit_classifier(selected_input(full, j, cols), labels[:,j], 'mlp', 2, seed, iterations))
        columns.append(cols)
        metadata.update({f'n_channel_{j}_columns': ','.join(map(str,cols)),
                         f'n_channel_{j}_attributes': ','.join(ATTR_NAMES[i] for i in cols),
                         f'n_channel_{j}_train_auc': json.dumps({n: float(a) if np.isfinite(a) else None for n,a in zip(ATTR_NAMES,auc)}),
                         f'n_channel_{j}_fallback': fallback,
                         f'n_channel_{j}_selection_positive': int(np.asarray(labels)[mask,j].sum()),
                         f'n_channel_{j}_selection_negative': int(mask.sum()-np.asarray(labels)[mask,j].sum())})
    return SelectedSpecialists(models, columns, metadata)


def fixed_detector_candidate(name, detector, local_scores, cal, cal_labels, source, metadata=None):
    def inference(blocks):
        return detector.scores(blocks)[0], local_scores(blocks), None
    candidate = Candidate(name, name.split('_')[0], 'multiple', inference,
                          source_model=detector.name, metadata={'n_event_source':detector.name,
                          'n_channel_source':source, **(metadata or {})})
    return calibrate_individual(candidate, cal, cal_labels, detector.threshold)


def fit_n_candidates(args, timer, candidates, fit, cal, fit_labels, cal_labels, seed):
    g1, local = candidates['G1_equal_ensemble'], candidates['F2_mlp_local']
    n1 = timer.measure('N_calibration', N_METHODS[0], fixed_detector_candidate,
                       N_METHODS[0], g1, lambda b: local.scores(b)[1], cal, cal_labels, local.name)
    model = timer.measure('N3_specialists', N_METHODS[1], fit_selected_specialists,
                          fit['relative'], fit_labels, seed, args.classifier_mlp_iterations)
    n3 = timer.measure('N_calibration', N_METHODS[1], fixed_detector_candidate,
                       N_METHODS[1], g1, lambda b: model.predict(b['relative']), cal, cal_labels,
                       'N3_selected_local', model.details)
    return {n1.name: n1, n3.name: n3}
