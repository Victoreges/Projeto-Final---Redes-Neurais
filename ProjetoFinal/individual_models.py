"""Classificação conjunta, especialistas e aprendizagem multitarefa da V6.8F."""

from dataclasses import dataclass
import warnings

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from classifiers import MASKS, encode
from individual_features import specialist_features
from pipeline import classification_counts


# =============================================================================
# 1. Classificação supervisionada de oito estados (F1)
# =============================================================================


@dataclass
class Classifier:
    scaler: StandardScaler
    model: object
    classes: np.ndarray
    n_classes: int
    convergence_warning: bool = False
    iterations: int = 0

    def predict(self, x):
        z = self.scaler.transform(x)
        p = np.zeros((len(z), self.n_classes), dtype=float)
        if self.model is None:
            p[:, self.classes[0]] = 1.0
        else:
            p[:, self.classes] = self.model.predict_proba(z)
        if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1):
            raise RuntimeError("Probabilidades de classificação inválidas.")
        return p


def fit_classifier(x, y, kind, n_classes, seed, iterations, sample_weight=None):
    """Ajusta scaler e modelo somente nas amostras do bloco supervisionado."""
    x, y = np.asarray(x, float), np.asarray(y, int)
    if x.ndim != 2 or y.shape != (len(x),) or not len(y):
        raise ValueError("Dimensões de treinamento inválidas.")
    if not np.isfinite(x).all() or not np.isin(y, np.arange(n_classes)).all():
        raise ValueError("Dados de treinamento inválidos.")
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, float)
        if (sample_weight.shape != y.shape or not np.isfinite(sample_weight).all()
                or (sample_weight <= 0).any()):
            raise ValueError("Pesos de treinamento inválidos.")
    scaler = StandardScaler().fit(x)
    classes = np.unique(y)
    if len(classes) == 1:
        return Classifier(scaler, None, classes, n_classes)

    if kind == "logistic":
        model = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    elif kind == "mlp":
        model = MLPClassifier(
            hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
            alpha=1e-4, batch_size=min(256, len(x)), learning_rate_init=1e-3,
            max_iter=iterations, early_stopping=False, random_state=seed,
        )
    else:
        raise ValueError(kind)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        if sample_weight is None:
            model.fit(scaler.transform(x), y)
        else:
            model.fit(scaler.transform(x), y, sample_weight=sample_weight)
    warning = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return Classifier(scaler, model, model.classes_.astype(int), n_classes,
                      warning, int(np.max(model.n_iter_)))


def fit_joint(x, labels, kind, seed, iterations):
    """Inclui normais (classe zero) e os sete conjuntos de ataque."""
    return fit_classifier(x, encode(labels), kind, 8, seed, iterations)


def joint_outputs(probabilities):
    """Evento, marginais não condicionadas e melhor conjunto não vazio.

    A identidade do evento é P(FDIA)=1-P(normal). A localização marginal
    soma todos os estados que contêm o canal, sem usar rótulos de teste.
    """
    p = np.asarray(probabilities, float)
    if p.ndim != 2 or p.shape[1] != 8 or not np.isfinite(p).all():
        raise ValueError("Esperadas oito probabilidades por amostra.")
    if (p < 0).any() or not np.allclose(p.sum(1), 1):
        raise ValueError("Distribuição conjunta inválida.")
    return 1.0 - p[:, 0], p @ MASKS.astype(float), MASKS[p[:, 1:].argmax(1) + 1]


# =============================================================================
# 2. Especialistas por grandeza (F2)
# =============================================================================


@dataclass
class Specialists:
    models: list
    context: bool

    def predict(self, x):
        return np.column_stack([
            model.predict(specialist_features(x, j, self.context))[:, 1]
            for j, model in enumerate(self.models)
        ])


def fit_specialists(x, labels, kind, context, seed, iterations):
    encode(labels)  # Validação dos rótulos binários.
    models = [
        fit_classifier(specialist_features(x, j, context), labels[:, j],
                       kind, 2, seed, iterations)
        for j in range(3)
    ]
    return Specialists(models, context)


# =============================================================================
# 3. Aprendizagem multitarefa (F3)
# =============================================================================


class MultiTaskNetwork(nn.Module):
    """Tronco compartilhado, cabeça explícita de evento e três cabeças binárias."""

    def __init__(self, input_dim):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(),
                                    nn.Linear(32, 16), nn.ReLU())
        self.event = nn.Linear(16, 1)
        self.channels = nn.ModuleList(nn.Linear(16, 1) for _ in range(3))

    def forward(self, x):
        hidden = self.shared(x)
        return torch.cat([self.event(hidden), *[h(hidden) for h in self.channels]], 1)


def multitask_loss(logits, truth, alpha):
    """BCE do evento + alpha × média das três BCEs individuais."""
    target_event = truth.amax(dim=1, keepdim=True)
    loss_event = nn.functional.binary_cross_entropy_with_logits(logits[:, :1], target_event)
    loss_variables = nn.functional.binary_cross_entropy_with_logits(logits[:, 1:], truth)
    return loss_event + alpha * loss_variables


@dataclass
class MultiTaskModel:
    scaler: StandardScaler
    network: MultiTaskNetwork
    iterations: int
    final_loss: float

    def predict(self, x):
        z = torch.as_tensor(self.scaler.transform(x), dtype=torch.float32)
        self.network.eval()
        with torch.no_grad():
            p = self.network(z).sigmoid().numpy().astype(float)
        if not np.isfinite(p).all():
            raise RuntimeError("Saída multitarefa não finita.")
        return p[:, 0], p[:, 1:]


def fit_multitask(x, labels, seed, iterations, alpha=1.0):
    """Treinamento CPU determinístico; calibração externa não entra na perda."""
    x, labels = np.asarray(x, float), np.asarray(labels, float)
    encode(labels)
    if x.ndim != 2 or len(x) != len(labels) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Entrada multitarefa inválida.")
    if iterations < 1 or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Hiperparâmetros multitarefa inválidos.")
    scaler = StandardScaler().fit(x)
    data = TensorDataset(torch.tensor(scaler.transform(x), dtype=torch.float32),
                         torch.tensor(labels, dtype=torch.float32))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(data, batch_size=min(256, len(data)), shuffle=True,
                        generator=generator)
    # Não altera a RNG usada pelo preditor ou por outros candidatos.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        network = MultiTaskNetwork(x.shape[1])
        optimizer = torch.optim.Adam(network.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(iterations):
            total = 0.0
            for batch, truth in loader:
                optimizer.zero_grad()
                loss = multitask_loss(network(batch), truth, alpha)
                if not torch.isfinite(loss):
                    raise RuntimeError("Perda multitarefa não finita.")
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
    return MultiTaskModel(scaler, network, iterations, total / len(data))


# =============================================================================
# 4. Calibração individual, considerando também os ataques não detectados
# =============================================================================


def fit_gated_threshold(values, labels, gate):
    """Maximiza F1 operacional, com decisão >= e desempate conservador.

    O denominador inclui TODOS os positivos, inclusive os que não passaram
    pelo detector. Só os exemplos com alarme podem receber uma atribuição.
    """
    p = np.asarray(values, float)
    y, a = np.asarray(labels, bool), np.asarray(gate, bool)
    if p.ndim != 1 or y.shape != p.shape or a.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Calibração individual inválida.")
    ids = np.flatnonzero(a)
    if not len(ids) or not (y & a).any():
        return np.inf, 0.0
    ids = ids[np.argsort(-p[ids], kind="stable")]
    end = np.flatnonzero(np.r_[p[ids][1:] != p[ids][:-1], True])
    tp = np.cumsum(y[ids])[end]
    f1 = 2 * tp / (end + 1 + y.sum())
    best = int(np.argmax(f1))  # primeiro empate: maior limiar.
    threshold = float(p[ids[end[best]]])
    return threshold, classification_counts(y, a & (p >= threshold))["f1"]


def fit_individual_thresholds(values, labels, gate):
    pairs = [fit_gated_threshold(values[:, j], labels[:, j], gate) for j in range(3)]
    return np.asarray(pairs, float).T
