"""V6.8O: calibração seletiva e atributos causais do regime de consumo.

G1 permanece congelada. Nenhum ajuste usa rótulos, dados ou distribuição do teste.
"""
from dataclasses import dataclass
import numpy as np
from classifiers import encode
from decision_stage import Candidate
from individual_models import fit_classifier, fit_gated_threshold
from individual_features import specialist_features
from n_refinement import fixed_detector_candidate, selective_mask
from pipeline import classification_counts

O_METHODS = ('O1_selective_calibration', 'O2_regime_local', 'O3_regime_selective_calibration')
REGIME_NAMES = ('history_zero_fraction', 'history_near_nonzero_fraction',
                'last_zero', 'last_near_nonzero', 'last_nonzero',
                'history_last_regime_run_fraction', 'history_transition_fraction')
NEAR_FRACTION = .01


def regime_features(raw, starts, context, scale):
    """Sete descritores por canal, em unidades originais, só de t-context..t-1.

    Zeros exatos não são inferidos de floats padronizados. Próximo de zero:
    0 < |x| <= 1% da escala de ataque ajustada no treino limpo.
    Não usa o alvo atual, outros canais, rótulos ou observações futuras.
    """
    raw = np.asarray(raw, float)
    starts = np.asarray(starts, int)
    scale = np.asarray(scale, float)
    if (raw.ndim != 2 or raw.shape[1] != 3 or scale.shape != (3,) or
            not np.isfinite(raw).all() or not np.isfinite(scale).all() or
            np.any(scale <= 0) or context < 2 or starts.ndim != 1 or
            np.any(starts < 0) or np.any(starts + context >= len(raw))):
        raise ValueError('Histórico ou escala de regime inválidos.')
    h = np.abs(raw[starts[:, None] + np.arange(context)[None, :]])
    regime = np.where(h == 0., 0, np.where(h <= NEAR_FRACTION * scale, 1, 2))
    last = regime[:, -1, :]
    # Comprimento da sequência final do mesmo regime (inclui t-1).
    run = np.cumprod(regime[:, ::-1, :] == last[:, None, :], axis=1).sum(1) / context
    transitions = (regime[:, 1:, :] != regime[:, :-1, :]).mean(1)
    return np.stack(((regime == 0).mean(1), (regime == 1).mean(1),
                     last == 0, last == 1, last == 2, run, transitions), axis=2).astype(float)


def regime_input(blocks, channel):
    own = specialist_features(blocks['relative'], channel, False)
    regime = np.asarray(blocks['regime'], float)
    if regime.shape != (len(own), 3, len(REGIME_NAMES)) or not np.isfinite(regime).all():
        raise ValueError('Dimensões de regime inválidas.')
    return np.column_stack((own, regime[:, channel, :]))


@dataclass
class RegimeSpecialists:
    models: list
    def predict(self, blocks):
        return np.column_stack([m.predict(regime_input(blocks, j))[:, 1]
                                for j, m in enumerate(self.models)])


def fit_regime_specialists(blocks, labels, seed, iterations):
    encode(labels)
    return RegimeSpecialists([fit_classifier(regime_input(blocks, j), labels[:, j],
                                             'mlp', 2, seed, iterations) for j in range(3)])


def selective_threshold(p, y, gate, selective):
    """Maximiza 0.5 F1 operacional + 0.5 balanced accuracy seletiva.

    BA calculada somente em FDIA k=1/2 que passaram pelo detector congelado.
    F1 inclui TODOS os positivos e alarmes falsos. Busca exata por score >= limiar,
    inclui rejeitar tudo e desempata pelo maior limiar. Se classe ausente no
    subconjunto seletivo, usa a calibração F1 convencional, com fallback auditado.
    """
    p = np.asarray(p, float)
    y, gate, selective = [np.asarray(a, bool) for a in (y, gate, selective)]
    if p.ndim != 1 or any(a.shape != p.shape for a in (y,gate,selective)) or not np.isfinite(p).all():
        raise ValueError('Calibração seletiva inválida.')
    mask = gate & selective
    npos, nneg = int((mask & y).sum()), int((mask & ~y).sum())
    fallback = not (npos and nneg)
    if fallback:
        th, _ = fit_gated_threshold(p, y, gate)
    else:
        ids = np.flatnonzero(gate)
        ids = ids[np.argsort(-p[ids], kind='stable')]
        end = np.flatnonzero(np.r_[p[ids][1:] != p[ids][:-1], True])
        f1 = 2 * np.cumsum(y[ids])[end] / (end + 1 + y.sum())
        tpr = np.cumsum((mask & y)[ids])[end] / npos
        fpr = np.cumsum((mask & ~y)[ids])[end] / nneg
        ba = (tpr + 1 - fpr) / 2
        objectives = np.r_[.25, .5 * f1 + .5 * ba]
        th = float(np.r_[np.inf, p[ids[end]]][np.argmax(objectives)])
    pred = gate & (p >= th)
    f1 = classification_counts(y, pred)['f1']
    tpr = float(pred[mask & y].mean()) if npos else np.nan
    fpr = float(pred[mask & ~y].mean()) if nneg else np.nan
    ba = (tpr + 1 - fpr) / 2
    return th, f1, dict(fallback=fallback, n_positive=npos, n_negative=nneg,
                        tpr=tpr, fpr=fpr, balanced_accuracy=ba,
                        objective=(f1 + ba)/2)


def recalibrate_selective(name, detector, local_scores, cal, labels, source, metadata=None):
    candidate = fixed_detector_candidate(name, detector, local_scores, cal, labels, source, metadata)
    event, p, _ = candidate.scores(cal)
    gate = event > detector.threshold
    labels = np.asarray(labels, bool)
    selective = selective_mask(labels)
    pairs = [selective_threshold(p[:,j], labels[:,j], gate, selective) for j in range(3)]
    candidate.variable_thresholds = np.asarray([a[0] for a in pairs])
    candidate.variable_validation_f1 = np.asarray([a[1] for a in pairs])
    candidate.validation_macro_f1 = float(candidate.variable_validation_f1.mean())
    candidate.metadata['o_calibration_objective'] = '0.5*F1_operational+0.5*BA_selective_detected'
    for j, (_, _, audit) in enumerate(pairs):
        candidate.metadata.update({f'o_channel_{j}_{k}': v for k,v in audit.items()})
    return candidate


def fit_o_candidates(args, timer, candidates, fit, cal, fit_labels, cal_labels, seed):
    g1 = candidates['G1_equal_ensemble']
    local = candidates['F2_mlp_local']
    local_scores = lambda b: local.scores(b)[1]
    n1 = timer.measure('N_calibration', 'N1_g1_local', fixed_detector_candidate,
                       'N1_g1_local', g1, local_scores, cal, cal_labels, local.name)
    o1 = timer.measure('O_calibration', O_METHODS[0], recalibrate_selective,
                       O_METHODS[0], g1, local_scores, cal, cal_labels, local.name)
    model = timer.measure('O_regime_specialists', O_METHODS[1], fit_regime_specialists,
                          fit, fit_labels, seed, args.classifier_mlp_iterations)
    meta = {'o_regime_attributes': ','.join(REGIME_NAMES), 'o_local_dim': 18+len(REGIME_NAMES),
            'o_near_fraction_attack_scale': NEAR_FRACTION, 'o_regime_source': 'observed_history_only'}
    o2 = timer.measure('O_calibration', O_METHODS[1], fixed_detector_candidate,
                       O_METHODS[1], g1, model.predict, cal, cal_labels, 'O_regime_local', meta)
    o3 = timer.measure('O_calibration', O_METHODS[2], recalibrate_selective,
                       O_METHODS[2], g1, model.predict, cal, cal_labels, 'O_regime_local', meta)
    return {c.name:c for c in (n1,o1,o2,o3)}
