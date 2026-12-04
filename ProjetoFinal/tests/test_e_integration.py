"""Regressão da E4 e controle da decisão marginal no mesmo modelo."""

import unittest
from types import SimpleNamespace

import numpy as np
from sklearn.preprocessing import StandardScaler

from classifiers import MASKS, fit_fusion, fusion_features
from decision_stage import fit_candidates
from features import (fit_five_reference, fit_quantile_reference,
                      quantile_features, augment_temporal, augment_five)
from improvements import fit_joint, hard_weights, relative_floor, relative_features
from individual_features import feature_blocks
from pipeline import fit_empirical_tail_model, inject_mixed_validation_fdi, empirical_tail_score


# Referência congelada da E para o teste de regressão de atributos.
def original_feature_blocks(scores, timestamps, empirical, qref, fref, scaler=None, floor=None):
    matrices = quantile_features(scores.quantiles, scores.targets, qref)
    matrices['empirical_global'] = empirical_tail_score(scores.residuals, empirical, True)
    base = fusion_features(scores.residuals, scores.quantiles, matrices)
    blocks = {'base':base, 'signed':augment_temporal(base, scores.residuals, timestamps, 'signed'),
            'temporal':augment_temporal(base, scores.residuals, timestamps, 'temporal'),
            'q5':augment_five(base, scores.quantiles_full, scores.targets, fref)}
    if scaler is not None:
        extra = relative_features(scores, scaler, floor)
        blocks.update({name + '_relative': np.column_stack((x, extra)) for name, x in list(blocks.items())})
    return blocks, matrices


class DirectTimer:
    def measure(self, stage, name, fn, *args, **kwargs):
        return fn(*args, **kwargs)


class IntegrationTests(unittest.TestCase):
    def test_original_feature_blocks_exact(self):
        rng = np.random.default_rng(62)
        raw = rng.normal(size=(128, 3))
        target = rng.normal(size=(48, 3))
        forecast = rng.normal(size=(48, 3))
        q = forecast[..., None] + np.array([-2., -1., 0., 1., 2.])
        scores = SimpleNamespace(quantiles=q[..., [0, 2, 4]], quantiles_full=q,
                                 predictions=forecast, targets=target,
                                 residuals=target - forecast)
        scaler = StandardScaler().fit(raw)
        floor = relative_floor(raw)
        empirical = fit_empirical_tail_model(scores.residuals)
        qref = fit_quantile_reference(scores.quantiles, target)
        fref = fit_five_reference(q, target)
        ts = np.arange(len(target)) * 900_000_000_000
        args = (scores, ts, empirical, qref, fref, scaler, floor)
        original, _ = original_feature_blocks(*args)
        revised = feature_blocks(*args)
        for key in original:
            np.testing.assert_array_equal(original[key], revised[key])
        np.testing.assert_array_equal(np.sort(revised['relative'], axis=1),
                                      np.sort(original['q5_relative'], axis=1))

    def test_magnitudes_and_hard_weights(self):
        raw = np.ones((500, 3))
        a = inject_mixed_validation_fdi(raw, [.02, .05, .1, .2], .1, 4,
                                        np.ones(3), 'relative', 62, 15)
        self.assertTrue(np.all(a.magnitude[a.event_labels == 0] == 0))
        self.assertTrue(np.isin(a.magnitude[a.event_labels == 1], [.02, .05, .1, .2]).all())
        for episode in np.unique(a.episode_id[a.event_labels == 1]):
            self.assertEqual(len(np.unique(a.magnitude[a.episode_id == episode])), 1)
        scores = np.linspace(0, 1, len(raw))
        w, details = hard_weights(a.variable_labels, a.magnitude, scores)
        self.assertAlmostEqual(w.mean(), 1.)
        self.assertEqual(details['hard_low_count'], ((a.magnitude > 0) & (a.magnitude <= .05)).sum())
        self.assertTrue(np.all(w > 0))

    def test_weighted_models_both_families(self):
        rng = np.random.default_rng(3)
        y = MASKS[np.tile(np.arange(8), 16)].astype(int)
        x = rng.normal(size=(len(y), 30))
        weights = np.where(y.any(1), 2., 1.)
        cols = np.r_[np.arange(6), np.arange(18, 30)]
        for kind in ('logistic', 'mlp'):
            m = fit_fusion(x, y, f'supervised_{kind}_traditional', 62, 3,
                           full_feature_count=30, sample_weight=weights, columns_override=cols)
            np.testing.assert_array_equal(m.columns, cols)
            self.assertEqual(m.predict(x).shape, (len(y), 3))
            joint = fit_joint(x[:, cols], y, kind, 62, 3, sample_weight=weights)
            np.testing.assert_allclose(joint.predict(x[:, cols]).sum(axis=1), 1.)

    def test_e4_same_detector_and_marginals(self):
        rng = np.random.default_rng(8)
        n = 256
        y = MASKS[np.tile(np.arange(8), n // 8)].astype(int)
        ycal = y.copy()
        mags = np.where(y.any(1), .02, 0.)
        sizes = dict(base=18, signed=21, temporal=43, q5=42)
        def blocks():
            b = {key: rng.normal(size=(n, count)) for key, count in sizes.items()}
            extra = rng.normal(size=(n, 12))
            b.update({key + '_relative': np.column_stack((x, extra))
                      for key, x in list(b.items())})
            b['relative'] = b['q5_relative'].copy()
            return b
        fit, cal = blocks(), blocks()
        args = SimpleNamespace(classifier_mlp_iterations=3, x_mlp_iterations=3,
                               x_rejection_penalty=.25, multitask_alpha=1.)
        candidates, selected = fit_candidates(args, DirectTimer(), fit, cal, y, ycal, 62, mags)
        self.assertEqual(len(candidates), 19)
        a, b = candidates['E4'], candidates['F1_E4_individual']
        self.assertIs(a.inference, b.inference)
        self.assertEqual(a.threshold, b.threshold)
        for p, q in zip(a.predict(cal)[:3], b.predict(cal)[:3]):
            np.testing.assert_array_equal(p, q)
        self.assertTrue(np.isnan(a.variable_thresholds).all())
        self.assertFalse(np.isnan(b.variable_thresholds).any())
        self.assertGreaterEqual(b.validation_macro_f1 + 1e-12, 0.)
        self.assertIn(selected['f_validation_selected_detection'], candidates)


if __name__ == '__main__':
    unittest.main()
