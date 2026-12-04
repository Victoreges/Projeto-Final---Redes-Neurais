"""Auditoria da ablação de lambda e dos diagnósticos espectrais."""
import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from alora_core import ALoRaFiveQuantilePredictor, prediction_objective, score_loader, tnn_geman_low_rank_loss
from main_alora_fdi_v68x import parser

class TestLowrankAblation(unittest.TestCase):
    def test_default_lambdas(self):
        args = parser().parse_args([])
        self.assertEqual(args.lambda_regs, "0.025")
        self.assertEqual(args.window_sizes, "16")
        self.assertEqual(args.history_corruption_rates, "0.30")

    def test_zero_lambda_gradient(self):
        torch.manual_seed(7)
        model = ALoRaFiveQuantilePredictor(7, 3, 8, 2, 2, 0.)
        x, target = torch.randn(4, 7, 3), torch.randn(4, 3)
        pred, attention = model(x)
        loss = prediction_objective(pred, target, "quantile")
        reg = tnn_geman_low_rank_loss(attention)
        params = list(model.parameters())
        a = torch.autograd.grad(loss, params, retain_graph=True)
        b = torch.autograd.grad(loss + 0. * reg, params, retain_graph=True)
        c = torch.autograd.grad(loss + reg, params)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        self.assertTrue(any(not torch.equal(x, z) for x, z in zip(a, c)))

    def test_diagnostics_preserve_scores(self):
        torch.manual_seed(8)
        model = ALoRaFiveQuantilePredictor(7, 3, 8, 2, 2, 0.)
        x, target = torch.randn(5, 7, 3), torch.randn(5, 3)
        ds = TensorDataset(x, target, torch.zeros(5), torch.zeros(5, 3), torch.zeros(5))
        loader = DataLoader(ds, batch_size=3)
        a = score_loader(model, loader, torch.device("cpu"), .01)
        b = score_loader(model, loader, torch.device("cpu"), .01, collect_layer_diagnostics=True)
        for name in ("quantiles_full", "rank_score", "pred_max", "alora_max", "residuals"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        self.assertEqual(b.layer_rank_mean.shape, (2,))
        self.assertEqual(b.layer_geman_mean.shape, (2,))
        np.testing.assert_allclose(b.layer_rank_mean[-1], b.rank_score.mean())
        with torch.no_grad():
            _, attention = model(x)
            expected = tnn_geman_low_rank_loss(attention).item()
        np.testing.assert_allclose(b.layer_geman_mean.mean(), expected, rtol=1e-5, atol=1e-7)

if __name__ == "__main__":
    unittest.main()
