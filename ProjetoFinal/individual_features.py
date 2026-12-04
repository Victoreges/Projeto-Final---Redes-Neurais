"""Atributos locais e de contexto para a identificação individual de FDIA."""

import numpy as np

from features import augment_five, augment_temporal, quantile_features
from classifiers import fusion_features
from pipeline import empirical_tail_score
from improvements import relative_features


# Cada canal possui 6 atributos base, 1 resíduo assinado, 7 descritores
# de cinco quantis e 4 atributos relativos (18 ao todo).
LOCAL_DIM = 18
FULL_DIM = 3 * LOCAL_DIM


def feature_blocks(scores, timestamps, empirical, qref, fref, scaler, scale):
    """Preserva os atributos D e adiciona atributos relativos em unidades reais.

    O denominador depende da previsão Q50, nunca do valor adulterado nem
    de rótulos. A escala mínima é obtida exclusivamente do treino limpo.
    O valor observado no instante atual é permitido somente no scoring.
    """
    matrices = quantile_features(scores.quantiles, scores.targets, qref)
    matrices["empirical_global"] = empirical_tail_score(
        scores.residuals, empirical, per_feature=True
    )
    base = fusion_features(scores.residuals, scores.quantiles, matrices)
    q5 = augment_five(base, scores.quantiles_full, scores.targets, fref)
    n = len(base)
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (3,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Escala relativa inválida.")

    # A definição dos atributos relativos é a original da E (inclusive o piso).
    extra = relative_features(scores, scaler, scale)
    blocks = {
        "base": base,
        "signed": augment_temporal(base, scores.residuals, timestamps, "signed"),
        "temporal": augment_temporal(base, scores.residuals, timestamps, "temporal"),
        "q5": q5,
    }
    # Preserva exatamente a ordem de colunas da E para reproduzir E0–E4.
    blocks.update({name + "_relative": np.column_stack((x, extra))
                   for name, x in list(blocks.items())})
    # Reordenação, sem novos atributos, para os especialistas F.
    local = np.concatenate(
        (base.reshape(n, 3, 6), q5[:, 18:21, None],
         q5[:, 21:].reshape(n, 3, 7), extra.reshape(n, 3, 4)), axis=2,
    )
    blocks["relative"] = local.reshape(n, FULL_DIM)
    if not np.isfinite(blocks["relative"]).all():
        raise ValueError("Atributos relativos não finitos.")
    return blocks


def specialist_features(full, channel, context):
    """Atributos próprios e, opcionalmente, resumo causal dos demais canais.

    O contexto contém média, máximo e contraste local-média de seis
    descritores de anomalia, sem utilizar a cardinalidade verdadeira.
    """
    full = np.asarray(full, dtype=float)
    if full.ndim != 2 or full.shape[1] != FULL_DIM or channel not in range(3):
        raise ValueError("Entrada inválida para especialista.")
    local = full.reshape(len(full), 3, LOCAL_DIM)
    own = local[:, channel]
    if not context:
        return own

    # Erro absoluto, resíduo normalizado, violação, caudas e erro relativo.
    indices = [0, 2, 3, 4, 5, 17]
    other = local[:, [i for i in range(3) if i != channel]][..., indices]
    mean = other.mean(axis=1)
    return np.column_stack((own, mean, other.max(axis=1), own[:, indices] - mean))
