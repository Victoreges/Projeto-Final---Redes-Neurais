"""Testes das novas políticas de classificação e identificação da V6.8F."""

import unittest

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from types import SimpleNamespace

from classifiers import MASKS
from individual_features import FULL_DIM, LOCAL_DIM, feature_blocks, specialist_features
from individual_models import (
    fit_classifier, fit_gated_threshold, fit_joint, fit_multitask,
    fit_specialists, joint_outputs, multitask_loss,
)
from features import fit_quantile_reference, fit_five_reference
from pipeline import classification_counts, fit_empirical_tail_model
from training_timing import format_duration, export_timing


class IndividualTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.x = rng.normal(size=(128, FULL_DIM))
        self.y = MASKS[np.tile(np.arange(8), 16)]

    def test_joint_probability(self):
        p = np.array([[.25, .15, .10, .15, .05, .10, .05, .15]])
        event, marginal, hard = joint_outputs(p)
        np.testing.assert_allclose(event, [.75])
        np.testing.assert_allclose(marginal, [[.55, .45, .35]])
        np.testing.assert_array_equal(hard, MASKS[[1]])
        for kind in ("logistic", "mlp"):
            model = fit_joint(self.x, self.y, kind, 42, 3)
            p = model.predict(self.x)
            np.testing.assert_allclose(p.sum(1), 1)
            np.testing.assert_allclose(model.predict(self.x[:8]), p[:8])

    def test_missing_classes(self):
        model = fit_joint(self.x, np.tile(MASKS[0], (128, 1)), "mlp", 42, 3)
        event, marginal, _ = joint_outputs(model.predict(self.x))
        np.testing.assert_array_equal(event, np.zeros(128))
        np.testing.assert_array_equal(marginal, np.zeros((128, 3)))
        model = fit_classifier(self.x, np.ones(128, int), "logistic", 2, 42, 3)
        np.testing.assert_array_equal(model.predict(self.x)[:, 1], 1.)

    def test_specialist_local_and_context(self):
        x = self.x.copy()
        x[:, LOCAL_DIM:] += 500
        np.testing.assert_array_equal(specialist_features(x, 0, False),
                                      specialist_features(self.x, 0, False))
        self.assertFalse(np.array_equal(specialist_features(x, 0, True),
                                        specialist_features(self.x, 0, True)))
        for kind in ("logistic", "mlp"):
            for context in (True, False):
                model = fit_specialists(self.x, self.y, kind, context, 42, 3)
                p = model.predict(self.x)
                self.assertEqual(p.shape, (128, 3))
                np.testing.assert_allclose(model.predict(self.x[:9]), p[:9])

    def test_relative_features_no_future_or_label_dependence(self):
        rng = np.random.default_rng(42)
        target = rng.normal(size=(16, 3))
        forecast = rng.normal(size=(16, 3))
        q5 = forecast[..., None] + np.array([-2., -1., 0., 1., 2.])
        q3 = q5[..., [0, 2, 4]]
        residual = target - forecast
        scaler = StandardScaler().fit(rng.normal(size=(64, 3)))
        qref = fit_quantile_reference(q3, target)
        fref = fit_five_reference(q5, target)
        empirical = fit_empirical_tail_model(residual)
        time = np.arange(16) * 900_000_000_000
        def build(n):
            scores = SimpleNamespace(quantiles=q3[:n], quantiles_full=q5[:n],
                predictions=forecast[:n], targets=target[:n], residuals=residual[:n])
            return feature_blocks(scores, time[:n], empirical, qref, fref,
                                  scaler, np.ones(3))
        a, b = build(16), build(8)
        self.assertEqual(a["relative"].shape, (16, FULL_DIM))
        for key in a:
            np.testing.assert_allclose(a[key][:8], b[key])
        np.testing.assert_allclose(a["relative"].reshape(16, 3, LOCAL_DIM)[..., 16],
            (scaler.inverse_transform(target) - scaler.inverse_transform(forecast)) / np.maximum(np.abs(scaler.inverse_transform(forecast)), 1))

    def test_multitask_loss_and_repeatability(self):
        logits = torch.zeros(8, 4, requires_grad=True)
        y = torch.tensor(MASKS, dtype=torch.float32)
        loss = multitask_loss(logits, y, 1.)
        self.assertAlmostEqual(loss.item(), 2 * np.log(2), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)
        rng = torch.random.get_rng_state().clone()
        a = fit_multitask(self.x, self.y, 42, 3)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        b = fit_multitask(self.x, self.y, 42, 3)
        for p, q in zip(a.predict(self.x), b.predict(self.x)):
            np.testing.assert_array_equal(p, q)
        for p, q in zip(a.predict(self.x), a.predict(self.x[:8])):
            np.testing.assert_allclose(p[:8], q, atol=1e-7)

    def test_gated_threshold_matches_exhaustive(self):
        rng = np.random.default_rng(9)
        p = rng.integers(0, 8, size=100) / 7
        y, gate = rng.random(100) > .6, rng.random(100) > .5
        threshold, score = fit_gated_threshold(p, y, gate)
        all_scores = [classification_counts(y, gate & (p >= t))["f1"]
                      for t in [np.inf, *np.unique(p)]]
        self.assertAlmostEqual(score, max(all_scores))
        self.assertAlmostEqual(score, classification_counts(y, gate & (p >= threshold))["f1"])
        self.assertEqual(fit_gated_threshold(p, y, np.zeros(100, bool)), (np.inf, 0.))

    def test_time_format(self):
        for seconds, text in [(35, "35 seg"), (755, "12 min : 35 seg"),
                              (8143, "2 h : 15 min : 43 seg"),
                              (3599.6, "1 h : 00 min : 00 seg")]:
            self.assertEqual(format_duration(seconds), text)


if __name__ == "__main__":
    unittest.main()
