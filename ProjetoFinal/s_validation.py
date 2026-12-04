"""Seleção prévia e auditável de medidores inéditos para a V6.8S."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
from pipeline import read_approved_meter_ids, discover_meter_paths

# Dez medidores da V6.8 e dois IDs recuperados de registros anteriores.
DEVELOPMENT_IDS = frozenset(('100003','100045','100058','100092','100130',
    '100150','100164','100199','100234','100286','100006','100429'))
SELECTION_SEED = 20261202


def digest(ids):
    return sha256('\n'.join(ids).encode('utf-8')).hexdigest()


def validate_ids(ids):
    if any(not re.fullmatch(r'[0-9]+', mid) for mid in ids):
        raise ValueError('IDs de medidores devem conter apenas dígitos.')


@dataclass(frozen=True)
class Cohort:
    paths: tuple
    approved: tuple
    eligible: tuple
    excluded: tuple
    mode: str
    requested: int
    available: tuple = ()

    @property
    def selected(self):
        return tuple(p.stem for p in self.paths)

    def metadata(self):
        return dict(s_cohort='independent_known_history', s_selection_mode=self.mode,
            s_selection_seed=SELECTION_SEED if self.mode.startswith('hash_rank') else None,
            s_n_requested=self.requested, s_n_selected=len(self.paths),
            s_n_approved=len(self.approved), s_n_eligible=len(self.eligible),
            s_n_available=len(self.available),
            s_approved_sha256=digest(self.approved), s_eligible_sha256=digest(self.eligible),
            s_excluded_sha256=digest(self.excluded), s_cohort_sha256=digest(self.selected))


def available_eligible_ids(data_dir: Path, eligible):
    """Interseção da triagem com CSVs locais, sem carregar dados."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f'Pasta do dataset não encontrada: {data_dir}. Consulte o README.')
    return tuple(mid for mid in eligible if (data_dir / f'{mid}.csv').is_file())


def select_cohort(data_dir: Path, approved_file: Path, n: int,
                  manual_ids=(), extra_excluded=(), *, available_only=False):
    """Ordena por SHA-256(seed:ID), sem ler desempenho ou consumo para selecionar.

    Com available_only, seleciona entre os CSVs locais. Nunca reduz N
    silenciosamente nem substitui um CSV inválido após a seleção.
    """
    if n < 1:
        raise ValueError('A V6.8S exige --n_meters positivo.')
    approved = tuple(sorted(read_approved_meter_ids(approved_file)))
    manual = tuple(manual_ids or ())
    extra = tuple(extra_excluded or ())
    validate_ids((*approved, *manual, *extra))
    excluded = tuple(sorted(DEVELOPMENT_IDS | set(extra)))
    eligible = tuple(mid for mid in approved if mid not in excluded)
    available = available_eligible_ids(data_dir, eligible)
    pool = available if available_only else eligible
    if manual:
        if len(manual) != n or len(set(manual)) != n:
            raise ValueError('Lista manual deve conter exatamente --n_meters IDs únicos.')
        forbidden = set(manual) - set(eligible)
        if forbidden:
            raise ValueError('IDs manuais excluídos ou não aprovados: ' + ', '.join(sorted(forbidden)))
        selected, mode = manual, 'explicit_ids'
    else:
        if len(pool) < n:
            raise ValueError(f'Solicitados {n} medidores independentes; apenas {len(pool)} elegíveis no conjunto de seleção. '
                             'Confira a lista de aprovados ou declare outro --n_meters antes do experimento.')
        selected = tuple(sorted(pool, key=lambda m: (sha256(f'{SELECTION_SEED}:{m}'.encode()).hexdigest(), m))[:n])
        mode = 'hash_rank_available' if available_only and len(available) < len(eligible) else 'hash_rank'
    # Valida somente os arquivos já selecionados. Não há substituição automática.
    paths = tuple(discover_meter_paths(data_dir, approved_file, selected, n))
    return Cohort(paths, approved, eligible, excluded, mode, n, available)
