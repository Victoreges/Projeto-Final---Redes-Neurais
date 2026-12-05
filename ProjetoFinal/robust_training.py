"""Aumento de dados exclusivamente nos históricos de treino do preditor."""

import numpy as np
import torch
from torch.utils.data import Dataset


class RobustHistoryDataset(Dataset):
    """Seleciona uma fração exata (arredondada) de janelas de treino.

    Em cada janela escolhida, perturba um trecho causal final de 1 a 4
    medições, em 1 a 3 canais. O alvo e os dados originais ficam intactos.
    Planos são fixos, aninhados entre taxas e independentes da RNG do modelo.
    A perturbação relativa usa escala de referência em unidades originais.
    """

    def __init__(self, base, rate, scaler, ref_scale, magnitudes, seed, episode_len=4):
        if not 0 <= rate <= 1 or episode_len < 1:
            raise ValueError("Taxa ou duração inválida.")

        self.base = base
        self.rate = float(rate)
        self.starts = base.starts
        self.mean = np.asarray(scaler.mean_, float)
        self.scale = np.asarray(scaler.scale_, float)
        self.ref = np.asarray(ref_scale, float)

        # Gerador independente: não altera a inicialização do Transformer.
        rng = np.random.default_rng(seed)
        n, d = len(base), base.data.shape[1]
        self.selected = np.zeros(n, bool)
        order = rng.permutation(n)
        self.selected[order[:int(round(rate * n))]] = True
        self.lengths = rng.integers(1, min(episode_len, base.context_len) + 1, size=n)
        self.magnitudes = rng.choice(magnitudes, size=n)
        self.cardinality = rng.integers(1, d + 1, size=n)
        self.signs = rng.choice([-1., 1.], size=(n, d))
        ranks = np.argsort(rng.random((n, d)), axis=1)
        self.channels = np.argsort(ranks, axis=1) < self.cardinality[:, None]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        hist, target, event, variable, meter = self.base[index]
        if not self.selected[index]:
            return hist, target, event, variable, meter

        # Clonar apenas o histórico: o alvo e a série original não mudam.
        hist = hist.clone()
        length = self.lengths[index]
        z = hist[-length:].numpy().astype(float)
        raw = z * self.scale + self.mean
        delta = (self.magnitudes[index] * np.maximum(np.abs(raw), self.ref)
                 * self.signs[index] * self.channels[index])
        hist[-length:] = torch.as_tensor(z + delta / self.scale, dtype=hist.dtype)
        return hist, target, event, variable, meter
