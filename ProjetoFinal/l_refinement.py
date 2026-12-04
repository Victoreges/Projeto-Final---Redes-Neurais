"""V6.8L — ponderação de positivos fracos e negativos seletivos por grandeza.

G1 e K2 são controles. L2 e L3 usam rótulos e magnitudes exclusivamente
no ajuste supervisionado; a inferência recebe apenas atributos observáveis.
"""

import numpy as np

from classifiers import encode
from decision_stage import Candidate, variable_outputs
from ensemble_calibration import ENSEMBLE_MEMBERS, average_outputs
from individual_features import specialist_features
from individual_models import Specialists, fit_classifier

L_METHODS = (
    "K2_selective_negative_ensemble",
    "L2_low_intensity_positive_ensemble",
    "L3_joint_weighted_ensemble",
)


def negative_weights(labels, channel, factor=2.):
    """Peso 2 apenas no canal normal de uma medição com outro canal atacado."""
    encode(labels)
    y = np.asarray(labels, bool)
    if channel not in range(3) or not np.isfinite(factor) or factor < 1:
        raise ValueError("Parâmetro de ponderação inválido.")
    mask = y.any(1) & ~y[:, channel]
    w = np.where(mask, factor, 1.)
    return w / w.mean(), int(mask.sum())


def fit_weighted_specialists(x, labels, context, seed, iterations, factor=2.):
    models = []
    for j in range(3):
        weights, _ = negative_weights(labels, j, factor)
        models.append(fit_classifier(specialist_features(x, j, context), labels[:, j],
                                     "mlp", 2, seed, iterations, sample_weight=weights))
    return Specialists(models, context)


def fit_negative_ensemble(args, timer, members, fit, cal, fit_labels, cal_labels, seed):
    """K2: conserva F1 e substitui os dois F2 por especialistas ponderados."""
    factor = 2.
    fixed_joint = members[ENSEMBLE_MEMBERS[0]]
    weighted = []
    for context in (False, True):
        name = "K2_context" if context else "K2_local"
        weighted.append(timer.measure("K2_specialists", name, fit_weighted_specialists,
                                      fit["relative"], fit_labels, context, seed,
                                      args.classifier_mlp_iterations, factor))

    def inference(blocks):
        x = blocks["relative"]
        return average_outputs([fixed_joint.scores(blocks),
                                *(variable_outputs(model, x) for model in weighted)])

    candidate = Candidate(L_METHODS[0], "K2", "multiple", inference,
                          source_model="F1_mlp_individual+K2_local+K2_context",
                          metadata={"k_negative_weight": factor,
                                    **{f"k_negative_count_{j}": negative_weights(fit_labels, j, factor)[1]
                                       for j in range(3)}})
    return candidate.calibrate(cal, cal_labels)


# =============================================================================
# Ponderação dos positivos de baixa intensidade (L2/L3)
# =============================================================================


def selective_weights(labels, magnitudes, channel, positive_factor=2.,
                      negative_factor=1.):
    """Pesos relativos por canal, normalizados para média unitária.

    A magnitude nominal do episódio é conhecida apenas na simulação de treino.
    Positivos fracos e negativos seletivos são conjuntos disjuntos.
    """
    encode(labels)
    y = np.asarray(labels, bool)
    m = np.asarray(magnitudes, float)
    if (not len(y) or m.shape != (len(y),) or not np.isfinite(m).all()
            or np.any(m[y.any(1)] <= 0) or np.any(m[~y.any(1)] != 0)
            or channel not in range(3)
            or not np.isfinite([positive_factor, negative_factor]).all()
            or min(positive_factor, negative_factor) < 1):
        raise ValueError("Rótulos, magnitudes ou pesos inválidos.")
    positive = y[:, channel] & (m <= .05 + 1e-12)
    negative = y.any(1) & ~y[:, channel]
    weights = np.ones(len(y), dtype=float)
    weights[positive] = positive_factor
    weights[negative] = negative_factor
    return weights / weights.mean(), int(positive.sum()), int(negative.sum())


def fit_selective_specialists(x, labels, magnitudes, context, seed, iterations,
                              positive_factor, negative_factor):
    """Mantém a arquitetura, o scaler não ponderado e a semente dos F2."""
    models = []
    for j in range(3):
        weights, _, _ = selective_weights(
            labels, magnitudes, j, positive_factor, negative_factor,
        )
        models.append(fit_classifier(
            specialist_features(x, j, context), labels[:, j], "mlp", 2,
            seed, iterations, sample_weight=weights,
        ))
    return Specialists(models, context)


def fit_positive_ensemble(args, timer, members, fit, cal, fit_labels,
                          cal_labels, magnitudes, seed, joint_weights=False):
    """L2: positivos fracos; L3: positivos fracos e negativos seletivos.

    O MLP marginal F1 é compartilhado com G1/K2, sem novo ajuste.
    Os limiares de evento e canais são calibrados pela mesma política da G1.
    """
    experiment = "L3" if joint_weights else "L2"
    method = L_METHODS[2 if joint_weights else 1]
    positive_factor = 2.
    negative_factor = 2. if joint_weights else 1.
    fixed_joint = members[ENSEMBLE_MEMBERS[0]]
    specialists = []
    for context in (False, True):
        name = f"{experiment}_{'context' if context else 'local'}"
        specialists.append(timer.measure(
            f"{experiment}_specialists", name, fit_selective_specialists,
            fit["relative"], fit_labels, magnitudes, context, seed,
            args.classifier_mlp_iterations, positive_factor, negative_factor,
        ))

    def inference(blocks):
        x = blocks["relative"]
        return average_outputs([fixed_joint.scores(blocks),
                                *(variable_outputs(model, x) for model in specialists)])

    metadata = {"l_positive_weight": positive_factor,
                "l_negative_weight": negative_factor,
                "l_low_intensity_max": .05}
    for j in range(3):
        _, n_pos, n_neg = selective_weights(
            fit_labels, magnitudes, j, positive_factor, negative_factor,
        )
        metadata[f"l_low_positive_count_{j}"] = n_pos
        metadata[f"l_selective_negative_count_{j}"] = n_neg
    candidate = Candidate(
        method, experiment, "multiple", inference,
        source_model=f"F1_mlp_individual+{experiment}_local+{experiment}_context",
        metadata=metadata,
    )
    return candidate.calibrate(cal, cal_labels)
