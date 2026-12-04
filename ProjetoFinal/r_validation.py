"""Validação fora do gerador original, sem ajuste dos modelos no teste."""
from dataclasses import replace
import numpy as np
from pipeline import mean_or_nan

POLICIES = ('original', 'nonnegative')


def enforce_nonnegative(raw, attack):
    """Inverte a direção de todo o canal no episódio se algum alvo ficaria negativo.

    Não trunca a amplitude, não muda rótulos, cardinalidade, início ou duração.
    Para medições limpas não negativas, uma direção positiva é sempre viável.
    Não impõe restrições de balanço elétrico ou de potência conjunta.
    """
    raw = np.asarray(raw)
    x = attack.data.copy()
    y = attack.variable_labels.astype(bool)
    if raw.shape != x.shape or y.shape != raw.shape or np.any(raw < 0):
        raise ValueError('A política nonnegative exige medições limpas não negativas.')
    if np.any(x[~y] != raw[~y]):
        raise ValueError('Alteração fora dos canais selecionados.')
    for ep in np.unique(attack.episode_id[(x < 0).any(axis=1)]):
        mask = attack.episode_id == ep
        for j in np.flatnonzero((x[mask] < 0).any(axis=0)):
            x[mask, j] = raw[mask, j] + np.abs(x[mask, j] - raw[mask, j])
    if np.any(x < 0) or np.any(x[~y] != raw[~y]):
        raise AssertionError('Restrição não negativa violada.')
    return replace(attack, data=x)


def attack_audit(raw, attack, original, ix):
    """Estratos de avaliação; nenhum destes dados chega à inferência."""
    clean, changed, base = raw[ix], attack.data[ix], original.data[ix]
    y = attack.variable_labels[ix].astype(bool)
    delta = np.abs(changed-clean)
    base_delta = np.abs(base-clean)
    zero = (clean == 0) & y
    negative = (changed < 0) & y
    audit = dict(r_n_attacked_values=int(y.sum()),
                 r_n_attacked_from_zero=int(zero.sum()),
                 r_n_negative_attacked=int(negative.sum()),
                 r_n_negative_original=int(((base<0)&y).sum()),
                 r_n_direction_changed=int(((np.sign(changed-clean)!=np.sign(base-clean))&y).sum()),
                 r_n_unchanged_attacked=int(((delta==0)&y).sum()),
                 r_mean_absolute_perturbation=mean_or_nan(delta[y]),
                 r_max_absolute_perturbation_difference=float(np.max(np.abs(delta-base_delta), initial=0.)))
    return audit, zero, negative, y


def recall_counts(prefix, mask, prediction):
    return {f'r_n_{prefix}':int(mask.sum()),
            f'r_tp_{prefix}':int((mask & prediction).sum()),
            f'r_recall_{prefix}':mean_or_nan(prediction[mask])}


def stratified_detection(alarm, zero, negative, y):
    event = y.any(1)
    any_zero = zero.any(1)
    all_zero = event & (zero.sum(1)==y.sum(1))
    masks = {'all_zero_origin':all_zero, 'mixed_zero_origin':any_zero & ~all_zero,
             'nonzero_origin':event & ~any_zero, 'negative_value':negative.any(1),
             'no_negative_value':event & ~negative.any(1)}
    return {k:v for name, mask in masks.items() for k,v in recall_counts(name,mask,alarm).items()}


def stratified_channel(prediction, zero, negative, y):
    masks = {'zero_origin':zero, 'nonzero_origin':y & ~zero,
             'negative_value':negative, 'no_negative_value':y & ~negative}
    return {k:v for name,mask in masks.items() for k,v in recall_counts(name,mask,prediction).items()}
