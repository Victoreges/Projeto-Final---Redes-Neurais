"""Núcleo ALoRa-FDI V6.8D: Transformer preditivo individual e cinco quantis.

Entrada: histórico de N-1 medições; saída: quantis Q05/Q25/Q50/Q75/Q95
por grandeza no próximo instante. A regularização low-rank mantém a função
TNN-Geman da V6.8C. A perturbação dos históricos ocorre fora deste módulo.
As classes-base pontual e de três quantis são mantidas por herança e testes;
a execução D usa exclusivamente ALoRaFiveQuantilePredictor.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader


# =============================================================================
# 1) Reprodutibilidade
# =============================================================================

def set_seed(seed: int) -> None:
    """Fixa sementes para tornar as execuções o mais reproduzíveis possível."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# 2) Embedding aprendido 3 -> d_model
# =============================================================================

class PositionalEmbedding(nn.Module):
    """Codificação posicional senoidal para representar a ordem temporal."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / max(d_model, 1))
        )
        pe[:, 0::2] = torch.sin(position * div)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.size(1)]


class LearnedFeatureEmbedding(nn.Module):
    """
    Expande as três grandezas reais da residência para um espaço latente maior.

    A projeção é aplicada em cada instante do histórico:
        R^3 -> R^hidden -> R^d_model
    """

    def __init__(self, c_in: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        hidden = max(16, min(64, d_model))
        self.net = nn.Sequential(
            nn.Linear(c_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# 3) Self-attention explícita
# =============================================================================

class SelfAttention(nn.Module):
    """Self-attention multi-head que também devolve a matriz de atenção."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model deve ser divisível por n_heads.")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        h = self.n_heads
        hd = self.head_dim

        q = self.query_proj(x).view(b, t, h, hd)
        k = self.key_proj(x).view(b, t, h, hd)
        v = self.value_proj(x).view(b, t, h, hd)

        scores = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(hd)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.einsum("bhts,bshd->bthd", attn, v).reshape(b, t, d)
        return self.out_proj(out), attn


class ALoRaEncoderLayer(nn.Module):
    """Bloco Transformer com atenção, residual, FFN e normalização."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = SelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a, sa = self.attn(x)
        x = self.norm1(x + self.dropout(a))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x, sa


# =============================================================================
# 4) Modelo preditivo
# =============================================================================

class ALoRaTFDIPredictor(nn.Module):
    """
    Transformer que prevê a próxima medição a partir do histórico da MESMA casa.

    Entrada:
        [batch, context_len, 3]

    Saída:
        [batch, 3] -> previsão do próximo instante
    """

    def __init__(
        self,
        context_len: int,
        n_features: int = 3,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.context_len = context_len
        self.n_features = n_features
        self.d_model = d_model

        self.embedding = LearnedFeatureEmbedding(n_features, d_model, dropout)
        self.position = PositionalEmbedding(d_model)
        self.encoder = nn.ModuleList(
            [ALoRaEncoderLayer(d_model, n_heads, dropout) for _ in range(e_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # O último estado latente resume o histórico e é usado para prever o
        # próximo ponto, que ainda não foi observado pelo modelo.
        self.prediction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, n_features),
        )

    def forward(self, x_hist: torch.Tensor):
        z = self.embedding(x_hist)
        z = z + self.position(z)

        attentions: List[torch.Tensor] = []
        for layer in self.encoder:
            z, sa = layer(z)
            attentions.append(sa)

        z = self.final_norm(z)
        pred_next = self.prediction_head(z[:, -1, :])
        return pred_next, attentions


# =============================================================================
# 5) Regularização low-rank inspirada no ALoRa-T
# =============================================================================

class ALoRaQuantilePredictor(ALoRaTFDIPredictor):
    """Shared encoder, original median head, two strictly positive offsets.

    Output [B,3 features,3 quantiles] in Q05,Q50,Q95 order. No target input.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Preserve the RNG sequence of the baseline for shuffled training batches.
        with torch.random.fork_rng(devices=[]):
            self.interval_head = nn.Linear(self.d_model, 2 * self.n_features)

    def forward(self, x_hist):
        z = self.embedding(x_hist)
        z = z + self.position(z)
        attentions = []
        for layer in self.encoder:
            z, sa = layer(z)
            attentions.append(sa)
        z = self.final_norm(z)[:, -1, :]
        median = self.prediction_head(z)
        widths = F.softplus(self.interval_head(z).reshape(-1, self.n_features, 2)) + 1e-6
        return torch.stack((median-widths[...,0], median, median+widths[...,1]),dim=-1), attentions


class ALoRaFiveQuantilePredictor(ALoRaQuantilePredictor):
    """Same initial encoder, median and outer head; learn two nested fractions."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        with torch.random.fork_rng(devices=[]):
            self.inner_fraction_head=nn.Linear(self.d_model,2*self.n_features)
            # Initial inner distances at 50% of the outer distances.
            nn.init.zeros_(self.inner_fraction_head.weight)
            nn.init.zeros_(self.inner_fraction_head.bias)

    def forward(self,x_hist):
        z=self.embedding(x_hist)
        z=z+self.position(z)
        attentions=[]
        for layer in self.encoder:
            z,sa=layer(z); attentions.append(sa)
        z=self.final_norm(z)[:,-1,:]
        median=self.prediction_head(z)
        widths=F.softplus(self.interval_head(z).reshape(-1,self.n_features,2))+1e-6
        frac=torch.sigmoid(self.inner_fraction_head(z).reshape(-1,self.n_features,2))
        inner=widths*frac
        return torch.stack((median-widths[...,0],median-inner[...,0],median,median+inner[...,1],median+widths[...,1]),dim=-1),attentions


def tnn_geman_low_rank_loss(
    attentions: Sequence[torch.Tensor],
    r: int = 1,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Penaliza valores singulares após os r primeiros em cada atenção."""
    losses = []
    for sa in attentions:
        # [B,H,T,T] -> média das heads -> [B,T,T]
        a = sa.mean(dim=1)
        sv = torch.linalg.svdvals(a)
        tail = sv[:, r:]
        if tail.numel() == 0:
            losses.append(torch.zeros((), device=a.device))
        else:
            per_sample = (tail / (tail + gamma)).sum(dim=1)
            losses.append(per_sample.mean())
    return torch.stack(losses).mean()


# =============================================================================
# 6) Treinamento preditivo
# =============================================================================

def prediction_objective(pred: torch.Tensor, target: torch.Tensor,
                         loss_name: str = "mse", huber_delta: float = 1.0, feature_weights=None) -> torch.Tensor:
    """Perda preditiva média sobre amostras e grandezas padronizadas."""
    if loss_name == "quantile":
        if pred.ndim != 3 or pred.shape[-1] not in (3,5) or pred.shape[:-1] != target.shape:
            raise ValueError("Expected [B,features,3 or 5 quantiles].")
        q = pred.new_tensor([0.05, 0.50, 0.95] if pred.shape[-1]==3 else [0.05,0.25,0.50,0.75,0.95])
        residual = target.unsqueeze(-1) - pred
        loss = 2 * torch.maximum(q * residual, (q - 1) * residual)
        if feature_weights is not None:
            w = pred.new_tensor(feature_weights)
            if w.ndim != 1 or w.numel() != target.shape[-1] or not torch.isfinite(w).all() or (w <= 0).any():
                raise ValueError("Invalid feature weights.")
            loss = loss * (w / w.mean())[None,:,None]
        return loss.mean()
    if loss_name == "mse":
        return F.mse_loss(pred, target)
    if loss_name == "mae":
        if feature_weights is None or tuple(feature_weights) == (1.,1.,1.):
            return F.l1_loss(pred, target)
        w = pred.new_tensor(feature_weights)
        if w.ndim != 1 or w.numel() != pred.shape[-1] or not torch.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Pesos incompatíveis ou inválidos.")
        return ((pred - target).abs() * (w / w.mean())).mean()
    if loss_name == "huber":
        if not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError("huber_delta deve ser positivo e finito.")
        return F.huber_loss(pred, target, delta=huber_delta)
    raise ValueError(f"Função de perda desconhecida: {loss_name}")


@torch.no_grad()
def prediction_loss(model: nn.Module, loader: DataLoader, device: torch.device,
                    loss_name: str = "mse", huber_delta: float = 1.0, feature_weights=None) -> float:
    """Perda correspondente ao treinamento, avaliada em dados limpos."""
    model.eval()
    vals = []
    for batch in loader:
        x_hist = batch[0].to(device)
        target = batch[1].to(device)
        pred, _ = model(x_hist)
        vals.append(prediction_objective(pred, target, loss_name, huber_delta, feature_weights).item())
    return float(np.mean(vals)) if vals else float("inf")



def train_model(
    model: ALoRaTFDIPredictor,
    train_loader: DataLoader,
    val_clean_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    lambda_reg: float,
    patience: int,
    checkpoint_path: Path,
    verbose: bool = False,
    loss_name: str = "mse",
    huber_delta: float = 1.0,
    feature_weights=None,
) -> List[Dict[str, float]]:
    """Treina um modelo individual com alvos normais da mesma casa; os históricos podem ser perturbados pela V6.8D."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val = float("inf")
    bad = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        pred_vals, reg_vals, total_vals = [], [], []

        for batch in train_loader:
            x_hist = batch[0].to(device)
            target = batch[1].to(device)
            pred, attentions = model(x_hist)

            pred_loss = prediction_objective(pred, target, loss_name, huber_delta, feature_weights)
            reg_loss = tnn_geman_low_rank_loss(attentions, r=1, gamma=1.0)
            loss = pred_loss + lambda_reg * reg_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            pred_vals.append(pred_loss.item())
            reg_vals.append(reg_loss.item())
            total_vals.append(loss.item())

        val_clean = prediction_loss(model, val_clean_loader, device, loss_name, huber_delta, feature_weights)
        row = {
            "epoch": epoch,
            "total": float(np.mean(total_vals)),
            "prediction": float(np.mean(pred_vals)),
            "lowrank": float(np.mean(reg_vals)),
            "val_clean": float(val_clean),
        }
        history.append(row)

        if verbose:
            print(
                f"[Epoch {epoch:02d}] total={row['total']:.5f} "
                f"pred={row['prediction']:.5f} lowrank={row['lowrank']:.5f} "
                f"val_clean={row['val_clean']:.5f}"
            )

        row["checkpoint_saved"] = bool(val_clean < best_val - 1e-6)
        if row["checkpoint_saved"]:
            best_val = val_clean
            bad = 0
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"[Early stopping] melhor val_clean={best_val:.5f}")
                break

    if not history or not math.isfinite(best_val):
        raise RuntimeError("Nenhum checkpoint com perda de validação finita.")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return history


# =============================================================================
# 7) Scoring da previsão
# =============================================================================

@dataclass
class ScoreOutput:
    pred_mean: np.ndarray
    pred_max: np.ndarray
    pred_topk: np.ndarray

    alora_mean: np.ndarray
    alora_max: np.ndarray
    alora_topk: np.ndarray

    rank_score: np.ndarray
    feature_error: np.ndarray
    residuals: np.ndarray
    predictions: np.ndarray
    targets: np.ndarray
    y_event: np.ndarray
    y_var: np.ndarray
    meter_ids: np.ndarray
    quantiles: np.ndarray | None = None
    quantiles_full: np.ndarray | None = None
    layer_rank_mean: np.ndarray | None = None
    layer_geman_mean: np.ndarray | None = None


@torch.no_grad()
def score_loader(
    model: ALoRaTFDIPredictor,
    loader: DataLoader,
    device: torch.device,
    rank_threshold: float,
    top_k: int = 2,
    collect_layer_diagnostics: bool = False,
) -> ScoreOutput:
    """
    Calcula scores usando o erro do próximo ponto previsto.

    O target atual nunca é fornecido ao modelo antes da previsão. O rank efetivo
    é calculado sobre a atenção do histórico anterior.
    """
    model.eval()
    top_k = max(1, min(int(top_k), model.n_features))

    out = {
        "pred_mean": [], "pred_max": [], "pred_topk": [],
        "alora_mean": [], "alora_max": [], "alora_topk": [],
        "rank_score": [], "feature_error": [], "residuals": [],
        "predictions": [], "targets": [],
        "y_event": [], "y_var": [], "meter_ids": [], "quantiles": [], "quantiles_full": [],
    }

    layer_rank_sums = None
    layer_geman_sums = None
    diagnostic_count = 0
    for batch in loader:
        x_hist, target, y, yv, meter_idx = batch
        x_hist = x_hist.to(device)
        target = target.to(device)

        pred, attentions = model(x_hist)

        if pred.ndim == 3:
            if pred.shape[-1]==5:
                out["quantiles_full"].append(pred.cpu().numpy())
                pred=pred[..., [0,2,4]]
            out["quantiles"].append(pred.cpu().numpy())
            pred = pred[..., 1]  # preserve all legacy scores using Q50

        # Resíduo assinado e erro quadrático por grandeza no instante que acabou de chegar.
        # O resíduo assinado é mantido porque o score de Mahalanobis precisa
        # preservar a direção conjunta dos desvios entre as três grandezas.
        residual = target - pred
        feat_err = residual.pow(2)
        pred_mean = feat_err.mean(dim=1)
        pred_max = feat_err.max(dim=1).values
        pred_topk = feat_err.topk(k=top_k, dim=1).values.mean(dim=1)

        # Rank efetivo da atenção do histórico.
        last_sa = attentions[-1].mean(dim=1)
        sv = torch.linalg.svdvals(last_sa)
        rank = (sv > rank_threshold).sum(dim=1).float()
        if collect_layer_diagnostics:
            # Mesma média de heads e mesmos parâmetros r=1, gamma=1 da perda.
            # Acumular por amostra (não por lote), incluindo o último lote menor.
            spectra = [torch.linalg.svdvals(sa.mean(dim=1)) for sa in attentions[:-1]] + [sv]
            rank_sums = np.array([(z > rank_threshold).sum().item() for z in spectra], dtype=float)
            geman_sums = np.array([(z[:, 1:] / (z[:, 1:] + 1.0)).sum().item()
                                   for z in spectra], dtype=float)
            layer_rank_sums = rank_sums if layer_rank_sums is None else layer_rank_sums + rank_sums
            layer_geman_sums = geman_sums if layer_geman_sums is None else layer_geman_sums + geman_sums
            diagnostic_count += len(rank)
        rank_safe = torch.clamp(rank, min=1.0)

        alora_mean = pred_mean * rank_safe
        alora_max = pred_max * rank_safe
        alora_topk = pred_topk * rank_safe

        out["pred_mean"].append(pred_mean.cpu().numpy())
        out["pred_max"].append(pred_max.cpu().numpy())
        out["pred_topk"].append(pred_topk.cpu().numpy())
        out["alora_mean"].append(alora_mean.cpu().numpy())
        out["alora_max"].append(alora_max.cpu().numpy())
        out["alora_topk"].append(alora_topk.cpu().numpy())
        out["rank_score"].append(rank.cpu().numpy())
        out["feature_error"].append(feat_err.cpu().numpy())
        out["residuals"].append(residual.cpu().numpy())
        out["predictions"].append(pred.cpu().numpy())
        out["targets"].append(target.cpu().numpy())
        out["y_event"].append(y.numpy())
        out["y_var"].append(yv.numpy())
        out["meter_ids"].append(meter_idx.numpy())

    return ScoreOutput(
        pred_mean=np.concatenate(out["pred_mean"]),
        pred_max=np.concatenate(out["pred_max"]),
        pred_topk=np.concatenate(out["pred_topk"]),
        alora_mean=np.concatenate(out["alora_mean"]),
        alora_max=np.concatenate(out["alora_max"]),
        alora_topk=np.concatenate(out["alora_topk"]),
        rank_score=np.concatenate(out["rank_score"]),
        feature_error=np.concatenate(out["feature_error"]),
        residuals=np.concatenate(out["residuals"]),
        predictions=np.concatenate(out["predictions"]),
        targets=np.concatenate(out["targets"]),
        y_event=np.concatenate(out["y_event"]).astype(int),
        y_var=np.concatenate(out["y_var"]).astype(int),
        meter_ids=np.concatenate(out["meter_ids"]).astype(int),
        quantiles=np.concatenate(out["quantiles"]) if out["quantiles"] else None,
        quantiles_full=np.concatenate(out["quantiles_full"]) if out["quantiles_full"] else None,
        layer_rank_mean=None if layer_rank_sums is None else layer_rank_sums / diagnostic_count,
        layer_geman_mean=None if layer_geman_sums is None else layer_geman_sums / diagnostic_count,
    )


# =============================================================================
# 8) Threshold e métricas
# =============================================================================

def choose_threshold_from_validation(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Escolhe o threshold que maximiza F1 usando somente a validação."""
    quantiles = np.linspace(0.50, 0.999, 300)
    thresholds = np.unique(np.quantile(scores, quantiles))

    best_t = float(thresholds[0])
    best_f1 = -1.0
    for t in thresholds:
        pred = (scores > t).astype(int)
        f = f1_score(labels, pred, zero_division=0)
        if f > best_f1:
            best_f1 = float(f)
            best_t = float(t)
    return best_t, best_f1



def binary_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    """Métricas binárias com threshold fixado anteriormente na validação."""
    pred = (scores > threshold).astype(int)
    result = {
        "accuracy": float(accuracy_score(labels, pred)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
    }
    if len(np.unique(labels)) == 2:
        result["roc_auc"] = float(roc_auc_score(labels, scores))
        result["pr_auc"] = float(average_precision_score(labels, scores))
    else:
        result["roc_auc"] = float("nan")
        result["pr_auc"] = float("nan")
    return result



def _ndcg_binary(scores: np.ndarray, gt: np.ndarray, k: int) -> float:
    order = np.argsort(scores)[::-1][:k]
    rel = gt[order].astype(float)
    discounts = 1.0 / np.log2(np.arange(2, 2 + len(rel)))
    dcg = float(np.sum(rel * discounts))
    ideal_rel = np.sort(gt.astype(float))[::-1][:k]
    idcg = float(np.sum(ideal_rel * discounts[: len(ideal_rel)]))
    return dcg / idcg if idcg > 0 else np.nan



def localization_metrics(feature_error: np.ndarray, y_var: np.ndarray) -> Dict[str, float]:
    """
    Localiza a variável atacada pelo ranking do erro de previsão por grandeza.
    """
    idx = np.where(y_var.sum(axis=1) > 0)[0]
    if len(idx) == 0:
        return {
            "top1_hit": float("nan"),
            "recall_at_true_k": float("nan"),
            "ndcg_at_true_k": float("nan"),
        }

    top1, recalls, ndcgs = [], [], []
    for i in idx:
        gt = y_var[i]
        k = int(gt.sum())
        order = np.argsort(feature_error[i])[::-1]
        top1.append(float(gt[order[0]] == 1))
        recalls.append(float(gt[order[:k]].sum() / max(k, 1)))
        ndcgs.append(_ndcg_binary(feature_error[i], gt, k))

    return {
        "top1_hit": float(np.nanmean(top1)),
        "recall_at_true_k": float(np.nanmean(recalls)),
        "ndcg_at_true_k": float(np.nanmean(ndcgs)),
    }
