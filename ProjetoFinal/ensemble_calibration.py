"""V6.8G: fusão de classificadores e calibração temporal conservadora.

O ajuste dos classificadores F permanece inalterado. Todos os pesos de fusão,
seleções e limiares são fixados antes de acessar os cenários de teste.
"""

import numpy as np
from sklearn.metrics import average_precision_score

from classifiers import fpr_budget_threshold
from individual_models import fit_gated_threshold, fit_individual_thresholds
from pipeline import classification_counts


ENSEMBLE_MEMBERS = ("F1_mlp_individual", "F2_mlp_local", "F2_mlp_context")
CHANNEL_POOL = (*ENSEMBLE_MEMBERS, "F1_E4_individual")
G_METHODS = ("G1_equal_ensemble", "G2_channel_selection",
             "G3_channel_temporal_fpr", "G4_ensemble_temporal_fpr")
G_SELECTOR = "g_validation_selected_balanced"


# =============================================================================
# 1. Fusão de scores e seleção independente por grandeza
# =============================================================================


def average_outputs(outputs):
    """Média aritmética dos scores de evento e das três grandezas (pesos 1/3)."""
    outputs = list(outputs)
    if not outputs:
        raise ValueError("Ensemble sem classificadores.")
    return (np.mean([o[0] for o in outputs], axis=0),
            np.mean([o[1] for o in outputs], axis=0), None)


def select_channels(scores, labels, gate):
    """Escolhe uma fonte por canal pelo F1 operacional na calibração.

    PR-AUC é o desempate, seguida da ordem fixa do conjunto de candidatos.
    O gate é fixo e todos os ataques perdidos entram no denominador do F1.
    """
    y = np.asarray(labels, bool)
    chosen = []
    for j in range(3):
        def key(name):
            p = scores[name][:, j]
            _, f1 = fit_gated_threshold(p, y[:, j], gate)
            ap = (average_precision_score(y[:, j], p)
                  if y[:, j].any() else 0.0)
            return f1, ap
        chosen.append(max(scores, key=key))
    return tuple(chosen)


def combine_channels(scores, sources):
    """A fonte de cada coluna é congelada na calibração."""
    return np.column_stack([scores[name][:, j] for j, name in enumerate(sources)])


# =============================================================================
# 2. Limiar com restrição de FPR em blocos cronológicos
# =============================================================================


def temporal_fpr_threshold(scores, labels, budget=0.05, blocks=3):
    """Maximiza F1 na calibração sob teto de FPR em cada bloco contíguo.

    O limite é empírico, não uma garantia para dados futuros. Blocos sem
    normais são explicitamente ignorados (não há denominador para FPR).
    A busca exata respeita a convenção de alarme estritamente maior (>).
    """
    p, y = np.asarray(scores, float), np.asarray(labels, bool)
    if (p.ndim != 1 or y.shape != p.shape or not len(p) or
            not np.isfinite(p).all() or not y.any() or y.all() or
            not 0 <= budget < 1 or blocks < 1):
        raise ValueError("Dados de calibração temporal inválidos.")
    partitions = np.array_split(np.arange(len(p)), blocks)
    valid = [ix for ix in partitions if len(ix) and (~y[ix]).any()]
    lower = max(fpr_budget_threshold(p[ix], y[ix], budget) for ix in valid)
    # Para cada limiar único >= piso, conta os positivos estritamente acima.
    order = np.argsort(p, kind="stable")
    ordered = p[order]
    values = np.unique(np.r_[lower, ordered[ordered >= lower]])
    end = np.searchsorted(ordered, values, side="right")
    suffix = np.r_[np.cumsum(y[order][::-1])[::-1], 0]
    tp = suffix[end]
    f1 = 2.0 * tp / (len(p) - end + y.sum())
    # Empate: maior limiar, portanto menos alarmes.
    best = len(values) - 1 - int(np.argmax(f1[::-1]))
    threshold = float(values[best])
    alarms = p > threshold
    rates = [float(alarms[ix][~y[ix]].mean()) for ix in valid]
    if max(rates) > budget + 1e-12:
        raise RuntimeError("Restrição de FPR violada na calibração.")
    return threshold, float(f1[best]), {
        "g_fpr_budget": budget, "g_temporal_blocks": blocks,
        "g_valid_normal_blocks": len(valid),
        "g_block_fpr_max": max(rates),
        "g_block_fprs": ",".join(f"{r:.10g}" for r in rates),
        "g_threshold_floor": lower,
    }


def calibrate_individual(candidate, blocks, labels, threshold, metadata=None):
    """Recalibra os três limiares sob o gate escolhido, sem alterar scores."""
    event, variables, _ = candidate.scores(blocks)
    labels = np.asarray(labels, bool)
    truth = labels.any(axis=1)
    candidate.threshold = float(threshold)
    alarm = event > threshold
    candidate.validation_f1 = classification_counts(truth, alarm)["f1"]
    candidate.validation_fpr = float(alarm[~truth].mean())
    candidate.variable_thresholds, candidate.variable_validation_f1 = (
        fit_individual_thresholds(variables, labels, alarm))
    candidate.validation_macro_f1 = float(candidate.variable_validation_f1.mean())
    candidate.metadata.update(metadata or {})
    return candidate


# =============================================================================
# 3. Ablação G — modelos F congelados, sem novos ajustes de redes neurais
# =============================================================================


def fit_equal_ensemble(candidates, cal, labels, candidate_type):
    """G1 original, sem ajuste de pesos e sem depender dos seletores G."""
    fixed = dict(candidates)
    y = np.asarray(labels, bool)
    def ensemble(blocks):
        return average_outputs(fixed[n].scores(blocks) for n in ENSEMBLE_MEMBERS)

    g1 = candidate_type(G_METHODS[0], "G1", "multiple", ensemble,
                        source_model="+".join(ENSEMBLE_MEMBERS),
                        metadata={"g_event_source": "+".join(ENSEMBLE_MEMBERS),
                                  "g_channel_sources": "+".join(ENSEMBLE_MEMBERS),
                                  "g_fusion_weights": "1/3,1/3,1/3"})
    g1.calibrate(cal, y)

    return g1


def add_g_candidates(candidates, selected, cal, labels, candidate_type):
    """Retorna quatro políticas novas e um seletor com orçamento de FPR."""
    fixed = dict(candidates)
    base = fixed[selected["f_validation_selected_detection"]]
    y = np.asarray(labels, bool)
    cached = {name: fixed[name].scores(cal) for name in CHANNEL_POOL}

    g1 = fit_equal_ensemble(fixed, cal, y, candidate_type)

    base_scores = base.scores(cal)[0]
    gate = base_scores > base.threshold
    pool = {name: values[1] for name, values in cached.items()}
    # Inclui a nova fusão e o classificador escolhido na F como controles.
    pool[g1.name] = average_outputs(cached[n] for n in ENSEMBLE_MEMBERS)[1]
    pool[base.name] = base.scores(cal)[1]
    sources = select_channels(pool, y, gate)
    models = {**fixed, g1.name: g1}

    def hybrid(blocks):
        unique = dict.fromkeys((base.name, *sources))
        outputs = {name: models[name].scores(blocks) for name in unique}
        variables = combine_channels({n: o[1] for n, o in outputs.items()}, sources)
        return outputs[base.name][0], variables, None

    g2 = candidate_type(G_METHODS[1], "G2", "multiple", hybrid,
                        source_model=base.name,
                        metadata={"g_event_source": base.name,
                                  "g_channel_sources": ",".join(sources),
                                  **{f"g_channel_{j}_source": n for j, n in enumerate(sources)}})
    calibrate_individual(g2, cal, y, base.threshold)

    # G3/G4 isolam o efeito do limiar: mesmo score e fontes de G2/G1.
    result = {g1.name: g1, g2.name: g2}
    for name, parent in zip(G_METHODS[2:], (g2, g1)):
        candidate = candidate_type(name, name[:2], "multiple", parent.inference,
                                   source_model=parent.source_model,
                                   metadata={**parent.metadata, "g_parent": parent.name})
        threshold, _, detail = temporal_fpr_threshold(parent.scores(cal)[0], y.any(1))
        calibrate_individual(candidate, cal, y, threshold, detail)
        result[name] = candidate

    # A regra é pré-definida: média de F1 evento e macro-F1 individual,
    # entre as políticas com FPR global de calibração <= 5%.
    eligible = [c for c in (*fixed.values(), *result.values())
                if c.validation_fpr <= .05 + 1e-12]
    winner = max(eligible, key=lambda c: (
        (c.validation_f1 + c.validation_macro_f1) / 2,
        c.validation_f1, -c.validation_fpr))
    return result, winner.name
