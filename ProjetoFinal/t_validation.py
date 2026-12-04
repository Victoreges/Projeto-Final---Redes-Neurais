"""Protocolo de sensibilidade às sementes dos modelos, mantendo os dados fixos."""
from s_validation import digest

TRAIN_OFFSETS = (0, 100000, 200000)
S_COHORT = ('167256','179024','122803','104545','123299','166974','166206',
            '122625','182792','161197','174968','174868','175951','106595',
            '125057','178946','178964','191622','129071','154607')
S_COHORT_HASH = '3492c75ebc22cc74e5e099f756bf0cf26261577f9c10c83a63968f3e7090f032'


def validate_training_offsets(offsets):
    values = tuple(offsets)
    if not values or len(set(values)) != len(values) or min(values) < 0 or max(values)>10000000:
        raise ValueError('Offsets de treinamento devem ser únicos, não negativos e <= 10000000.')
    return values


def training_seeds(base, offset):
    """Varia a RNG de ajuste, não a dos dados ou da perturbação robusta."""
    return dict(t_train_seed_offset=offset, t_base_train_seed=base,
                train_seed=base+offset, t_classifier_seed=base+offset,
                t_history_seed=base+700000)


def validate_cohort(ids):
    if tuple(ids) != S_COHORT or digest(ids) != S_COHORT_HASH:
        raise ValueError('A coorte/ordem da T deve coincidir com os 20 medidores da S. '
                         'Confira smart_meters_aprovados.txt e os arquivos originais.')
