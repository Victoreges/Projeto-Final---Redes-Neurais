"""Dados, simulação controlada e métricas da V6.8D."""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
FEATURES = ["kWh_to_installation", "kvarh_to_installation", "kvarh_to_grid"]
REQUIRED_COLUMNS = ["timestamp_utc", *FEATURES]
SAMPLING_MINUTES = 15
WEIGHT_CONFIGS = {"equal": (1.,1.,1.), "A": (2.,1.,1.), "B": (2.,1.,2.), "C": (3.,1.,2.)}

def parse_weight_configs(text):
    names = [x.strip() for x in text.split(",") if x.strip()]
    if not names or len(set(names)) != len(names) or any(n not in WEIGHT_CONFIGS for n in names):
        raise ValueError("--weight_configs deve conter nomes únicos entre equal,A,B,C.")
    return names

@dataclass
class MeterData:
    meter_id: str
    raw: np.ndarray
    timestamps: pd.DatetimeIndex

@dataclass
class SplitData:
    train_raw: np.ndarray
    train_ts: pd.DatetimeIndex
    val_raw: np.ndarray
    val_ts: pd.DatetimeIndex
    test_raw: np.ndarray
    test_ts: pd.DatetimeIndex

@dataclass
class AttackResult:
    data: np.ndarray
    event_labels: np.ndarray
    variable_labels: np.ndarray
    episode_position: np.ndarray
    episode_id: np.ndarray
    magnitude: Optional[np.ndarray] = None

def _read_csv_auto(path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Lê CSV separado por ';' ou ',' sem exigir ajuste manual."""
    df = pd.read_csv(path, sep=";", nrows=nrows)
    if df.shape[1] == 1:
        df = pd.read_csv(path, nrows=nrows)
    return df

def _looks_like_meter_csv(path: Path) -> bool:
    """Verifica rapidamente se um CSV contém as colunas necessárias."""
    try:
        df = _read_csv_auto(path, nrows=2)
        return all(c in df.columns for c in REQUIRED_COLUMNS)
    except Exception:
        return False

def read_approved_meter_ids(path: Path) -> List[str]:
    """
    Lê a lista persistente gerada por `analisar_smart_meters.py`.

    Formato esperado: um ID por linha. Linhas vazias e comentários iniciados por
    `#` são ignorados. O arquivo é lido em milissegundos e evita varrer todos os
    CSVs em cada experimento.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Lista de medidores aprovados não encontrada: {path}\n"
            "Execute primeiro: python analisar_smart_meters.py"
        )

    ids: List[str] = []
    seen = set()
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        meter_id = line.split(",", 1)[0].strip()
        if meter_id and meter_id not in seen:
            ids.append(meter_id)
            seen.add(meter_id)

    if not ids:
        raise ValueError(f"A lista {path} está vazia.")
    return ids

def discover_meter_paths(
    data_dir: Path,
    approved_list: Path,
    meter_ids: Optional[Sequence[str]],
    n_meters: int,
) -> List[Path]:
    """
    Seleciona smart meters SEM fazer triagem de atividade.

    Prioridade:
      1. se `--meter_ids` for informado, usa somente esses IDs;
      2. caso contrário, lê `--approved_meters_file`;
      3. se `--n_meters > 0`, limita aos primeiros N IDs da lista;
      4. carrega somente os CSVs selecionados.

    A análise de atividade é responsabilidade exclusiva de
    `analisar_smart_meters.py`, executado previamente.
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Pasta não encontrada: {data_dir}")

    ids = list(meter_ids) if meter_ids else read_approved_meter_ids(approved_list)
    if n_meters > 0:
        ids = ids[:n_meters]

    paths = [data_dir / f"{mid}.csv" for mid in ids]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Arquivos listados como aprovados não foram encontrados: " + ", ".join(missing)
        )

    invalid = [str(p) for p in paths if not _looks_like_meter_csv(p)]
    if invalid:
        raise ValueError("CSVs inválidos para a V6.8D: " + ", ".join(invalid))

    if not paths:
        raise ValueError("Nenhum smart meter foi selecionado.")
    return paths

def load_meter(path: Path, quick_rows: Optional[int] = None) -> MeterData:
    """Carrega uma única residência e preserva seu eixo temporal próprio."""
    df = _read_csv_auto(path, nrows=quick_rows)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: colunas ausentes: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.sort_values("timestamp_utc")
    df = df.drop_duplicates("timestamp_utc", keep="first")

    if len(df) < 500:
        raise ValueError(f"{path.name}: poucas medições válidas ({len(df)}).")

    return MeterData(
        meter_id=path.stem,
        raw=df[FEATURES].to_numpy(np.float64),
        timestamps=pd.DatetimeIndex(df["timestamp_utc"]),
    )

def regular_predictive_starts(
    timestamps: pd.DatetimeIndex,
    total_window_size: int,
) -> np.ndarray:
    """
    Encontra sequências sem lacunas temporais.

    Exemplo para janela total 16:
        pontos 1..15 -> histórico de entrada
        ponto 16    -> target previsto
    """
    if len(timestamps) < total_window_size:
        return np.array([], dtype=np.int64)

    ns = timestamps.view("i8")
    expected = pd.Timedelta(minutes=SAMPLING_MINUTES).value
    diffs_ok = np.diff(ns) == expected
    bad = (~diffs_ok).astype(np.int64)
    prefix = np.concatenate([[0], np.cumsum(bad)])

    starts: List[int] = []
    for s in range(0, len(timestamps) - total_window_size + 1):
        n_bad = prefix[s + total_window_size - 1] - prefix[s]
        if n_bad == 0:
            starts.append(s)
    return np.asarray(starts, dtype=np.int64)

class PredictiveMeterDataset(Dataset):
    """
    Cada item é uma janela preditiva de uma única residência.

    Retorna:
        histórico [N-1, 3]
        target    [3]
        rótulo binário do target
        rótulo por variável do target
        índice do medidor
    """

    def __init__(
        self,
        data: np.ndarray,
        timestamps: pd.DatetimeIndex,
        total_window_size: int,
        meter_index: int = 0,
        event_labels: Optional[np.ndarray] = None,
        variable_labels: Optional[np.ndarray] = None,
        max_windows: Optional[int] = None,
    ):
        if total_window_size < 3:
            raise ValueError("total_window_size deve ser >= 3.")

        self.data = torch.tensor(data, dtype=torch.float32)
        self.total_window_size = int(total_window_size)
        self.context_len = self.total_window_size - 1
        self.meter_index = int(meter_index)
        self.starts = regular_predictive_starts(timestamps, total_window_size)

        if max_windows is not None and len(self.starts) > max_windows:
            pos = np.linspace(0, len(self.starts) - 1, max_windows, dtype=int)
            self.starts = self.starts[pos]

        n, d = data.shape
        if event_labels is None:
            event_labels = np.zeros(n, dtype=np.int64)
        if variable_labels is None:
            variable_labels = np.zeros((n, d), dtype=np.int64)

        self.event_labels = torch.tensor(event_labels, dtype=torch.long)
        self.variable_labels = torch.tensor(variable_labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        s = int(self.starts[idx])
        target_idx = s + self.context_len

        # O ponto que será previsto não aparece no histórico de entrada.
        x_hist = self.data[s:target_idx]
        target = self.data[target_idx]

        return (
            x_hist,
            target,
            self.event_labels[target_idx],
            self.variable_labels[target_idx],
            torch.tensor(self.meter_index, dtype=torch.long),
        )

def attack_reference_scale(train_raw: np.ndarray) -> np.ndarray:
    """Obtém uma escala robusta de ataque a partir SOMENTE do treino normal."""
    std = np.std(train_raw, axis=0)
    q95 = np.quantile(np.abs(train_raw), 0.95, axis=0)
    scale = np.maximum(std, 0.10 * q95)
    return np.maximum(scale, 1e-8)

def _sample_spaced_episode_starts(
    n: int,
    episode_len: int,
    n_episodes: int,
    clean_gap: int,
    rng: np.random.Generator,
) -> List[int]:
    """Seleciona episódios com histórico limpo antes de cada novo ataque.

    Regras temporais
    ----------------
    1. O primeiro episódio só pode começar após ``clean_gap`` medições normais.
    2. Entre o fim de um episódio e o início do próximo existem pelo menos
       ``clean_gap`` medições normais.

    Para episode_len=4 e clean_gap=15, os inícios ficam separados por pelo
    menos 19 amostras: 4 atacadas + 15 limpas. Isso garante que, com uma
    janela preditiva total N=16, o primeiro target de cada episódio tenha
    histórico composto apenas por medições normais.

    A amostragem usa uma transformação de coordenadas que respeita a distância
    mínima por construção, em vez de uma busca gulosa aleatória.
    """
    episode_len = max(1, int(episode_len))
    clean_gap = max(0, int(clean_gap))
    n_episodes = max(0, int(n_episodes))

    if n_episodes == 0:
        return []

    first_allowed = clean_gap
    max_start = int(n) - episode_len
    min_start_gap = episode_len + clean_gap

    if max_start < first_allowed:
        raise ValueError(
            'Trecho curto demais para inserir um episódio após o histórico limpo: '
            f'n={n}, episode_len={episode_len}, clean_gap={clean_gap}.'
        )

    capacity = 1 + (max_start - first_allowed) // min_start_gap
    if n_episodes > capacity:
        max_attacked_fraction = (capacity * episode_len) / max(int(n), 1)
        raise ValueError(
            'Não é possível atingir a fração de ataque solicitada mantendo os '
            'episódios temporalmente isolados. '
            f'Solicitados={n_episodes} episódios; capacidade={capacity}; '
            f'fração atacada máxima aproximada={max_attacked_fraction:.4f}. '
            'Reduza --attack_fraction, --episode_len ou a janela.'
        )

    # Se y_i são posições inteiras distintas em ordem crescente,
    # s_i = y_i + i*(min_start_gap-1) produz s_(i+1)-s_i >= min_start_gap.
    shifted_max = max_start - first_allowed
    compressed_max = shifted_max - (n_episodes - 1) * (min_start_gap - 1)
    base = np.sort(
        rng.choice(compressed_max + 1, size=n_episodes, replace=False)
    ).astype(np.int64)
    starts = first_allowed + base + np.arange(n_episodes) * (min_start_gap - 1)
    return [int(v) for v in starts]

def _apply_attack_segment(
    segment: np.ndarray,
    cols: np.ndarray,
    magnitude: float,
    ref_scale: np.ndarray,
    attack_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Aplica o tipo de FDIA escolhido sobre as variáveis selecionadas."""
    out = segment.copy()
    signs = rng.choice([-1.0, 1.0], size=len(cols))

    if attack_type == "scale":
        out[:, cols] *= (1.0 + magnitude * signs[None, :])
    elif attack_type == "bias":
        out[:, cols] += magnitude * ref_scale[cols][None, :] * signs[None, :]
    elif attack_type == "coordinated":
        common = float(rng.choice([-1.0, 1.0]))
        out[:, cols] += magnitude * ref_scale[cols][None, :] * common
    elif attack_type == "relative":
        base = np.maximum(np.abs(out[:, cols]), ref_scale[cols][None, :])
        out[:, cols] += magnitude * base * signs[None, :]
    else:
        raise ValueError(f"attack_type desconhecido: {attack_type}")

    return out

def inject_fdi(
    raw: np.ndarray,
    magnitude: float,
    n_attacked: int,
    attack_fraction: float,
    episode_len: int,
    ref_scale: np.ndarray,
    attack_type: str,
    seed: int,
    clean_gap: int = 0,
) -> AttackResult:
    """Injeta FDIA no teste mantendo episódios temporalmente isolados.

    ``clean_gap`` define quantas medições normais devem existir antes do primeiro
    episódio e entre episódios consecutivos. Para a configuração principal
    (N=16), usamos clean_gap=15.
    """
    rng = np.random.default_rng(seed)
    x = raw.copy()
    n, d = x.shape
    n_attacked = max(1, min(int(n_attacked), d))

    y_event = np.zeros(n, dtype=np.int64)
    y_var = np.zeros((n, d), dtype=np.int64)
    episode_position = np.zeros(n, dtype=np.int64)
    episode_id = np.full(n, -1, dtype=np.int64)
    magnitude_by_target = np.zeros(n, dtype=float)

    target_attacked_samples = int(round(attack_fraction * n))
    n_episodes = max(1, target_attacked_samples // max(episode_len, 1))
    starts = _sample_spaced_episode_starts(
        n, episode_len, n_episodes, clean_gap, rng
    )

    for ep_idx, s in enumerate(starts):
        e = min(n, s + episode_len)
        cols = rng.choice(d, size=n_attacked, replace=False)
        x[s:e] = _apply_attack_segment(
            x[s:e], cols, magnitude, ref_scale, attack_type, rng
        )
        y_event[s:e] = 1
        y_var[s:e, cols] = 1
        episode_position[s:e] = np.arange(1, e - s + 1, dtype=np.int64)
        episode_id[s:e] = ep_idx
        magnitude_by_target[s:e] = magnitude

    return AttackResult(x, y_event, y_var, episode_position, episode_id, magnitude_by_target)

def inject_mixed_validation_fdi(
    raw: np.ndarray,
    magnitudes: Sequence[float],
    attack_fraction: float,
    episode_len: int,
    ref_scale: np.ndarray,
    attack_type: str,
    seed: int,
    clean_gap: int = 0,
) -> AttackResult:
    """Cria validação atacada com os mesmos espaçamentos usados no teste."""
    rng = np.random.default_rng(seed)
    x = raw.copy()
    n, d = x.shape
    y_event = np.zeros(n, dtype=np.int64)
    y_var = np.zeros((n, d), dtype=np.int64)
    episode_position = np.zeros(n, dtype=np.int64)
    episode_id = np.full(n, -1, dtype=np.int64)
    magnitude_by_target = np.zeros(n, dtype=float)

    target_attacked_samples = int(round(attack_fraction * n))
    n_episodes = max(1, target_attacked_samples // max(episode_len, 1))
    starts = _sample_spaced_episode_starts(
        n, episode_len, n_episodes, clean_gap, rng
    )

    for ep_idx, s in enumerate(starts):
        e = min(n, s + episode_len)
        mag = float(rng.choice(magnitudes))
        k = int(rng.integers(1, d + 1))
        cols = rng.choice(d, size=k, replace=False)
        x[s:e] = _apply_attack_segment(
            x[s:e], cols, mag, ref_scale, attack_type, rng
        )
        y_event[s:e] = 1
        y_var[s:e, cols] = 1
        episode_position[s:e] = np.arange(1, e - s + 1, dtype=np.int64)
        episode_id[s:e] = ep_idx
        magnitude_by_target[s:e] = mag

    return AttackResult(x, y_event, y_var, episode_position, episode_id, magnitude_by_target)

def parse_str_list(text: Optional[str]) -> Optional[List[str]]:
    if not text:
        return None
    return [x.strip() for x in text.split(",") if x.strip()]

def parse_int_list(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]

def parse_float_list(text: str) -> List[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]

def make_loader(ds: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

def fit_empirical_tail_model(
    normal_residuals: np.ndarray,
) -> Dict[str, np.ndarray | int]:
    """
    Ajusta a referência empírica das caudas dos resíduos NORMAIS.

    Para cada feature j, armazenamos os valores |r_j| da validação limpa em
    ordem crescente. Nenhuma hipótese Gaussiana é imposta. Isso é útil quando
    os resíduos possuem caudas longas ou escalas muito diferentes entre as
    grandezas elétricas.

    A referência é ajustada exclusivamente na validação limpa da MESMA
    residência. Dados atacados e dados de teste não participam do ajuste.
    """
    r = np.asarray(normal_residuals, dtype=float)
    if r.ndim != 2 or r.shape[0] < 2:
        raise ValueError(
            "São necessários pelo menos 2 resíduos multivariados para a cauda empírica."
        )

    sorted_abs = np.sort(np.abs(r), axis=0)
    return {
        "sorted_abs_residuals": sorted_abs,
        "n_reference": int(r.shape[0]),
    }

def empirical_tail_score(
    residuals: np.ndarray,
    model: Dict[str, np.ndarray | int],
    per_feature: bool = False,
) -> np.ndarray:
    """
    Calcula o score máximo de surpresa por cauda empírica.

    Para cada feature j e amostra t:
        p_j,t = (1 + #{|r_j,clean| >= |r_j,t|}) / (n + 1)
        s_j,t = -log(p_j,t)

    O +1 implementa suavização de Laplace e impede p=0. O score do evento é:
        S_t = max_j s_j,t

    Assim, cada grandeza é comparada com sua própria distribuição normal de
    resíduos. Uma feature naturalmente mais previsível pode contribuir mais
    quando sofre um desvio raro, sem definir pesos manuais por variável.
    """
    r = np.asarray(residuals, dtype=float)
    sorted_abs = np.asarray(model["sorted_abs_residuals"], dtype=float)
    n = int(model["n_reference"])

    if r.ndim != 2 or sorted_abs.ndim != 2:
        raise ValueError("residuals e referência empírica devem ser matrizes 2-D.")
    if r.shape[1] != sorted_abs.shape[1]:
        raise ValueError("Número de features incompatível na cauda empírica.")
    if n != sorted_abs.shape[0] or n < 2:
        raise ValueError("Referência empírica inválida.")

    abs_r = np.abs(r)
    surprise = np.empty_like(abs_r, dtype=float)

    for j in range(abs_r.shape[1]):
        ref = sorted_abs[:, j]
        # Primeiro índice com ref >= valor observado. Logo, n-idx é a
        # quantidade de resíduos limpos tão extremos quanto o observado.
        idx = np.searchsorted(ref, abs_r[:, j], side="left")
        n_ge = n - idx
        p_tail = (n_ge + 1.0) / (n + 1.0)
        surprise[:, j] = -np.log(p_tail)

    return surprise if per_feature else np.max(surprise, axis=1)

def _safe_auc(labels: np.ndarray, values: np.ndarray) -> float:
    """ROC-AUC seguro para subconjuntos diagnósticos."""
    y = np.asarray(labels, dtype=int)
    x = np.asarray(values, dtype=float)
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, x))

def _safe_pr_auc(labels: np.ndarray, values: np.ndarray) -> float:
    """PR-AUC seguro para subconjuntos diagnósticos."""
    y = np.asarray(labels, dtype=int)
    x = np.asarray(values, dtype=float)
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(average_precision_score(y, x))

def build_attack_structure_diagnostic(
    *, meter_id: str, window_size: int, lambda_reg: float,
    magnitude: float, n_attacked: int, attack_type: str,
    attacked: AttackResult, intended_episode_len: int,
    required_clean_gap: int,
) -> dict:
    """Resume a estrutura temporal efetiva dos episódios simulados."""
    starts = np.flatnonzero(np.asarray(attacked.episode_position) == 1)
    event = np.asarray(attacked.event_labels, dtype=int)
    gaps = np.diff(starts) if starts.size >= 2 else np.asarray([], dtype=int)

    # Comprimento máximo de um bloco contínuo atacado. Se episódios de 4 pontos
    # ficarem encostados, este valor pode superar 4.
    max_run = 0
    current = 0
    for v in event:
        if v == 1:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0

    required_clean_gap = max(0, int(required_clean_gap))
    required_min_start_gap = int(intended_episode_len) + required_clean_gap
    touching = int(np.sum(gaps == int(intended_episode_len))) if gaps.size else 0
    violations = int(np.sum(gaps < required_min_start_gap)) if gaps.size else 0
    first_start = int(starts[0]) if starts.size else -1
    first_has_clean_history = bool(first_start >= required_clean_gap) if starts.size else True

    return {
        "meter_id": meter_id,
        "window_size_total": window_size,
        "lambda_reg": lambda_reg,
        "attack_type": attack_type,
        "magnitude": magnitude,
        "n_attacked": n_attacked,
        "intended_episode_len_samples": int(intended_episode_len),
        "required_clean_gap_samples": required_clean_gap,
        "required_min_start_gap_samples": required_min_start_gap,
        "n_episodes": int(starts.size),
        "actual_attack_fraction": float(event.mean()) if event.size else float("nan"),
        "first_episode_start_index": first_start,
        "first_episode_has_clean_history": first_has_clean_history,
        "min_episode_start_gap_samples": int(gaps.min()) if gaps.size else float("nan"),
        "median_episode_start_gap_samples": float(np.median(gaps)) if gaps.size else float("nan"),
        "n_touching_episode_pairs": touching,
        "fraction_touching_episode_pairs": float(touching / gaps.size) if gaps.size else 0.0,
        "n_clean_gap_violations": violations,
        "all_episode_gaps_valid": bool(violations == 0 and first_has_clean_history),
        "max_continuous_attacked_run_samples": int(max_run),
        "max_continuous_attacked_run_minutes": int(max_run * SAMPLING_MINUTES),
    }

def split_rank_statistics(score_out) -> Dict[str, float]:
    """Calcula rank médio total, normal e durante FDIA para um conjunto."""
    ranks = np.asarray(score_out.rank_score, dtype=float)
    labels = np.asarray(score_out.y_event, dtype=int)

    normal = ranks[labels == 0]
    attack = ranks[labels == 1]

    mean_all = float(np.mean(ranks)) if ranks.size else float("nan")
    mean_normal = float(np.mean(normal)) if normal.size else float("nan")
    mean_fdia = float(np.mean(attack)) if attack.size else float("nan")
    delta = mean_fdia - mean_normal if np.isfinite(mean_fdia) and np.isfinite(mean_normal) else float("nan")

    return {
        "mean_rank_all": mean_all,
        "mean_rank_normal": mean_normal,
        "mean_rank_fdia": mean_fdia,
        "delta_rank_fdia_minus_normal": delta,
    }

def meter_seed_offset(meter_id: str) -> int:
    """Cria um deslocamento determinístico de seed a partir do ID do medidor."""
    return sum((i + 1) * ord(ch) for i, ch in enumerate(str(meter_id)))

def array_digest(*arrays) -> str:
    """Identificador de auditoria: forma, tipo e conteúdo de cada array."""
    h = hashlib.sha256()
    for values in arrays:
        a = np.ascontiguousarray(values)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def fit_variable_threshold(values, labels):
    """Maximiza F1 na validação atacada, usando >= e desempate conservador."""
    labels = np.asarray(labels, dtype=bool)
    if not labels.any():
        return float("inf"), 0.0
    p, r, thresholds = precision_recall_curve(labels, values)
    f1 = np.divide(2*p[:-1]*r[:-1], p[:-1]+r[:-1],
                   out=np.zeros_like(thresholds, dtype=float), where=(p[:-1]+r[:-1])>0)
    i = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[i]), float(f1[i])

def fit_violation_threshold(values, labels):
    """Never classify a zero violation as a violated interval."""
    values, labels = np.asarray(values,float), np.asarray(labels,bool)
    if not labels.any() or not (values>0).any():
        return float("inf"), 0.0
    p,r,thresholds = precision_recall_curve(labels,values)
    f1=np.divide(2*p[:-1]*r[:-1],p[:-1]+r[:-1],out=np.zeros_like(thresholds,dtype=float),where=(p[:-1]+r[:-1])>0)
    eligible=np.flatnonzero(thresholds>0)
    i=eligible[np.flatnonzero(f1[eligible]==f1[eligible].max())[-1]]
    return float(thresholds[i]),float(f1[i])

def mean_or_nan(x):
    return float(np.mean(x)) if np.size(x) else float("nan")

def rank_metrics(values, truth):
    """Ranking legado (mesmo desempate V6.7L) e recall esperado sob empates.

    K verdadeiro é usado somente para avaliação, nunca para decisão operacional.
    """
    truth = np.asarray(truth, dtype=bool)
    keep = truth.any(axis=1)
    values, truth = values[keep], truth[keep]
    if not len(truth):
        return {x: float("nan") for x in ("top1_hit", "recall_at_true_k", "ndcg_at_true_k", "recall_at_true_k_tie_expected", "top_score_tie_fraction")}
    k = truth.sum(axis=1)
    order = np.argsort(values, axis=1)[:, ::-1]
    ranked = np.take_along_axis(truth, order, axis=1)
    topk = np.arange(values.shape[1])[None,:] < k[:,None]
    discount = 1/np.log2(np.arange(2, values.shape[1]+2))
    # Probabilidade de cada variável estar no top-K sob desempate uniforme.
    greater = (values[:,None,:] > values[:,:,None]).sum(axis=2)
    equal = (values[:,None,:] == values[:,:,None]).sum(axis=2)
    inclusion = np.clip((k[:,None]-greater)/equal, 0., 1.)
    return {"top1_hit": mean_or_nan(ranked[:,0]),
            "recall_at_true_k": mean_or_nan((ranked & topk).sum(axis=1)/k),
            "ndcg_at_true_k": mean_or_nan((ranked*topk*discount).sum(axis=1)/(topk*discount).sum(axis=1)),
            "recall_at_true_k_tie_expected": mean_or_nan((inclusion*truth).sum(axis=1)/k),
            "top_score_tie_fraction": mean_or_nan((values==values.max(axis=1,keepdims=True)).sum(axis=1)>1)}

def classification_counts(truth, pred):
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    tp = int((truth & pred).sum()); fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum()); tn = int((~truth & ~pred).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp/(tp+fp) if tp+fp else 0.,
            "recall": tp/(tp+fn) if tp+fn else 0.,
            "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}

def prefixed(d, prefix):
    return {prefix+k: v for k,v in d.items()}

def evaluate_localization(meta, scores, test_features, calibration, event_alarm, explicit_predictions=None):
    truth = np.asarray(scores.y_var, dtype=bool)
    attacked = np.asarray(scores.y_event, dtype=bool)
    event_alarm = np.asarray(event_alarm, dtype=bool)
    if not np.array_equal(truth.any(axis=1), attacked):
        raise RuntimeError("Rótulos de evento e variável incompatíveis.")
    detected = attacked & event_alarm
    rows, per_var = [], []
    for method, values in test_features.items():
        thresholds, val_f1 = calibration[method]
        pred = (values >= thresholds[None,:] if explicit_predictions is None else np.asarray(explicit_predictions[method],bool))
        if pred.shape != truth.shape:
            raise ValueError("Predições de localização incompatíveis.")
        gated = pred & event_alarm[:,None]
        rank_all = rank_metrics(values, truth)
        rank_detected = rank_metrics(values[detected], truth[detected])
        def set_metrics(p, mask):
            return {"exact_set_accuracy": mean_or_nan(np.all(p[mask]==truth[mask],axis=1)),
                    "mean_predicted_k": mean_or_nan(p[mask].sum(axis=1)),
                    **classification_counts(truth[mask],p[mask])}
        row = {**meta, "localization_method": method, "n_attacked_targets": int(attacked.sum()),
               "n_detected_attacked_targets": int(detected.sum()), "n_event_alarms": int(event_alarm.sum()),
               "event_detection_coverage": mean_or_nan(event_alarm[attacked]),
               **rank_all, **prefixed(rank_detected,"detected_"),
               "end_to_end_recall_at_true_k": (rank_detected["recall_at_true_k"]*detected.sum()/attacked.sum() if detected.any() else (0. if attacked.any() else float("nan"))),
               **prefixed(set_metrics(pred,np.ones(len(truth),bool)),"independent_"),
               **prefixed(set_metrics(gated,np.ones(len(truth),bool)),"gated_"),
               **prefixed(set_metrics(gated,attacked),"gated_attacked_"),
               "gated_detected_exact_set_accuracy": mean_or_nan(np.all(gated[detected]==truth[detected],axis=1)),
               "gated_false_localization_on_normal_fraction": mean_or_nan(gated[~attacked].any(axis=1)),
               "independent_false_localization_on_normal_fraction": mean_or_nan(pred[~attacked].any(axis=1))}
        rows.append(row)
        for j, feature in enumerate(FEATURES):
            y=truth[:,j]; v=values[:,j]
            per_var.append({**meta, "localization_method":method, "feature":feature,
                "variable_threshold":float(thresholds[j]), "variable_validation_f1":float(val_f1[j]),
                "n_targets":len(y), "n_positive_targets":int(y.sum()),
                "roc_auc":_safe_auc(y,v), "pr_auc":_safe_pr_auc(y,v),
                "roc_auc_within_attacks":_safe_auc(y[attacked],v[attacked]),
                "pr_auc_within_attacks":_safe_pr_auc(y[attacked],v[attacked]),
                **prefixed(classification_counts(y,pred[:,j]),"independent_"),
                **prefixed(classification_counts(y,gated[:,j]),"gated_"),
                **prefixed(classification_counts(y[detected],gated[detected,j]),"detected_")})
    return rows, per_var
