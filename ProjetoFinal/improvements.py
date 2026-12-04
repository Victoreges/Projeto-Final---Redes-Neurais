"""V6.8E: atributos relativos, ponderação de casos difíceis e oito estados.

As funções de inferência recebem apenas atributos observáveis. Rótulos e
magnitudes são usados no ajuste ou na calibração, nunca na inferência.
"""
from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from alora_core import choose_threshold_from_validation
from classifiers import MASKS, encode, decode, marginals, fit_fusion
from classifiers import fit_set_model, fit_balanced_set_model, fit_rejection

EXPERIMENTS = ("E0", "E1", "E2", "E3", "E4")


# =============================================================================
# 1. Contexto de consumo e resíduos relativos em unidades originais
# =============================================================================

def relative_floor(clean_training):
    """Piso por canal: 10% da mediana dos módulos não nulos do treino."""
    raw = np.asarray(clean_training, float)
    if raw.ndim != 2 or raw.shape[1] != 3 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError("Treino limpo inválido")
    result = []
    for column in raw.T:
        positive = np.abs(column[column != 0])
        result.append(max(1e-8, .1 * np.median(positive)) if len(positive) else 1e-8)
    return np.asarray(result)


def relative_features(scores, scaler, floor):
    """Quatro atributos por canal, sem estimar estatísticas no teste."""
    prediction = scaler.inverse_transform(scores.predictions)
    observed = scaler.inverse_transform(scores.targets)
    relative = (observed - prediction) / np.maximum(np.abs(prediction), floor)
    extra = np.stack((prediction, observed, relative, np.abs(relative)), axis=-1)
    result = extra.reshape(len(prediction), 12)
    if not np.isfinite(result).all():
        raise ValueError("Atributos relativos não finitos")
    return result


# =============================================================================
# 2. Ponderação supervisionada de casos difíceis
# =============================================================================

def hard_weights(labels, magnitudes, preliminary_scores, low_weight=2., normal_weight=2.):
    """Ataques <=5% e normais com falso alarme no pré-ajuste recebem peso 2.

    O pré-ajuste e a escolha de seu limiar usam somente o bloco de ajuste.
    Não se trata de avaliação fora da amostra; é mineração de erros de treino.
    Os pesos são normalizados para média unitária.
    """
    event = encode(labels) > 0
    magnitudes = np.asarray(magnitudes, float)
    scores = np.asarray(preliminary_scores, float)
    if (magnitudes.shape != event.shape or scores.shape != event.shape
            or not np.isfinite(magnitudes).all() or not np.isfinite(scores).all()
            or np.any(magnitudes[event] <= 0) or np.any(magnitudes[~event] != 0)
            or not event.any() or event.all()):
        raise ValueError("Metadados de treino incompatíveis")
    threshold, _ = choose_threshold_from_validation(scores, event)
    low = event & (magnitudes <= .05 + 1e-12)
    hard_normal = ~event & (scores > threshold)
    weights = np.ones(len(event))
    weights[low] = low_weight
    weights[hard_normal] = normal_weight
    return weights / weights.mean(), {
        "hard_low_count": int(low.sum()),
        "hard_normal_count": int(hard_normal.sum()),
        "hard_prefit_threshold": float(threshold),
    }


# =============================================================================
# 3. Classificador conjunto: normal + sete conjuntos atacados
# =============================================================================

@dataclass
class JointModel:
    scaler: object
    model: object
    classes: np.ndarray
    warning: bool

    def predict(self, features):
        z = self.scaler.transform(np.asarray(features, float))
        probabilities = np.zeros((len(z), 8))
        probabilities[:, self.classes] = self.model.predict_proba(z)
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1):
            raise RuntimeError("Probabilidades conjuntas inválidas")
        return probabilities


def fit_joint(features, labels, kind, seed, iterations, sample_weight=None):
    x = np.asarray(features, float)
    y = encode(labels)
    if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all() or not (y == 0).any() or not (y > 0).any():
        raise ValueError("O classificador conjunto exige exemplos normais e atacados")
    scaler = StandardScaler().fit(x)
    if kind == "logistic":
        model = LogisticRegression(C=1., solver="lbfgs", max_iter=500, random_state=seed)
    elif kind == "mlp":
        model = MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
                              alpha=1e-4, batch_size=min(256, len(x)), learning_rate_init=1e-3,
                              max_iter=iterations, early_stopping=False, shuffle=True, random_state=seed)
    else:
        raise ValueError(kind)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if sample_weight is None:
            model.fit(scaler.transform(x), y)
        else:
            model.fit(scaler.transform(x), y, sample_weight=sample_weight)
    return JointModel(scaler, model, model.classes_.astype(int),
                      any(issubclass(w.category, ConvergenceWarning) for w in caught))


@dataclass
class Experiment:
    detector: object
    detector_mode: str
    detector_columns: object
    localizer: object
    localizer_mode: str
    rejection: float
    joint: bool = False

    def infer(self, features):
        x = features[self.detector_mode]
        if self.joint:
            p = self.detector.predict(x[:, self.detector_columns])
            event_score = 1. - p[:, 0]
            # Ranking não condicionado à existência de um ataque; a escolha do
            # conjunto é feita entre os sete estados atacados quando há alarme.
            return event_score, p @ MASKS.astype(float), p[:, 1:].argmax(1) + 1
        scores = self.detector.predict(x)
        p = self.localizer.predict(features[self.localizer_mode])
        classes, _ = decode(p, self.rejection)
        return scores.max(1), marginals(p), classes


# =============================================================================
# 4. Ablação pareada: mesma família escolhida em E0, sem novo Transformer
# =============================================================================

def fit_experiments(args, timer, xf, xc, yf, yc, magnitudes, seed,
                    detectors, localizers, v, compromise):
    mode, detector = detectors[v]
    loc_mode, localizer, reject = localizers[compromise]
    kind = "mlp" if detector.mlp else "logistic"
    extended_mode = mode + "_relative"
    extended_loc_mode = loc_mode + "_relative"
    columns = detector.columns
    extended_columns = np.r_[columns, np.arange(xf[mode].shape[1], xf[extended_mode].shape[1])]
    out = {"E0": Experiment(detector, mode, columns, localizer, loc_mode, reject)}
    details = {name: {} for name in EXPERIMENTS}

    def fit_detector(name, feature_mode, cols, weights=None):
        return timer.measure("ablation_detector", name, fit_fusion, xf[feature_mode], yf, v,
                             seed, args.classifier_mlp_iterations,
                             full_feature_count=xf[feature_mode].shape[1],
                             sample_weight=weights, columns_override=cols)

    # E1: novos atributos; mantém famílias, política de balanceamento e rejeição.
    relative_detector = fit_detector("E1", extended_mode, extended_columns)
    loc_kind = "mlp" if "mlp" in compromise else "logistic"
    lx = xf[extended_loc_mode]
    policy = getattr(localizer, "balance_policy", None)
    if policy is None:
        relative_localizer = timer.measure("ablation_localizer", "E1", fit_set_model,
                                           lx, yf, loc_kind, seed, args.x_mlp_iterations,
                                           full_feature_count=lx.shape[1])
    else:
        relative_localizer = timer.measure("ablation_localizer", "E1", fit_balanced_set_model,
                                           lx, yf, loc_kind, policy, seed, args.x_mlp_iterations,
                                           full_feature_count=lx.shape[1])
    relative_reject = 0.
    if compromise.endswith("_reject"):
        event = relative_detector.predict(xc[extended_mode]).max(1)
        th, _ = choose_threshold_from_validation(event, yc.any(1))
        relative_reject, _ = fit_rejection(relative_localizer.predict(xc[extended_loc_mode]),
                                            yc, event > th, args.x_rejection_penalty)
    out["E1"] = Experiment(relative_detector, extended_mode, extended_columns,
                           relative_localizer, extended_loc_mode, relative_reject)

    # E2: somente a ponderação do detector; conserva o localizador de E0.
    w, details["E2"] = hard_weights(yf, magnitudes, detector.predict(xf[mode]).max(1))
    weighted_detector = fit_detector("E2", mode, columns, w)
    out["E2"] = Experiment(weighted_detector, mode, columns, localizer, loc_mode, reject)

    # E3: oito estados com os atributos e família do detector de E0.
    joint = timer.measure("ablation_joint", "E3", fit_joint, xf[mode][:, columns],
                          yf, kind, seed, args.classifier_mlp_iterations)
    out["E3"] = Experiment(joint, mode, columns, None, "", 0., True)

    # E4: oito estados + contexto relativo + ponderação de casos difíceis.
    extended = xf[extended_mode][:, extended_columns]
    preliminary = timer.measure("ablation_joint", "E4_prefit", fit_joint, extended,
                                yf, kind, seed, args.classifier_mlp_iterations)
    w, details["E4"] = hard_weights(yf, magnitudes, 1. - preliminary.predict(extended)[:, 0])
    joint = timer.measure("ablation_joint", "E4", fit_joint, extended,
                          yf, kind, seed, args.classifier_mlp_iterations, sample_weight=w)
    out["E4"] = Experiment(joint, extended_mode, extended_columns, None, "", 0., True)
    return out, details
