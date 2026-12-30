"""Label isolation and orientation checks for the unsupervised H-CDE readout."""
import unittest

import numpy as np
import pandas as pd

from experiments.probe.evaluate_hcde_pc1 import FEATURES, orient_pc1, pc1_scores


class HCDEPC1Tests(unittest.TestCase):
    def test_fit_isolated_from_validation_labels_and_test_features(self):
        keys = [(split, unit, cycle) for split, unit in [('dev', 1), ('dev', 2), ('dev', 6), ('test', 10)]
                for cycle in range(1, 5)]
        frame = pd.DataFrame(keys, columns=['split', 'unit', 'cycle'])
        frame[FEATURES] = np.array([3, 1, 0, 0, 0]) * frame.cycle.to_numpy()[:, None]
        frame['hi_gt'] = 0.5
        frame['rul'] = 100
        dev, test, fitted = pc1_scores(frame)
        changed = frame.assign(hi_gt=-10, rul=0)
        changed.loc[changed.split.eq('test'), FEATURES[0]] += 100
        same_dev, different_test, same_fit = pc1_scores(changed)
        self.assertEqual(fitted, same_fit)
        pd.testing.assert_frame_equal(dev, same_dev)
        self.assertFalse(test.hi.equals(different_test.hi))
        self.assertLess(different_test.hi.min(), 0)
        np.testing.assert_allclose(test.hi, [1, 2/3, 1/3, 0], atol=1e-14)
        altered_val = frame.copy()
        altered_val.loc[altered_val.unit.eq(6), FEATURES[0]] += 100
        _, _, new_scale = pc1_scores(altered_val)
        for key in ('center', 'loading', 'fit_mean_spearman', 'explained_variance_ratio'):
            self.assertEqual(fitted[key], new_scale[key])
        self.assertNotEqual(fitted['scaling'], new_scale['scaling'])

    def test_orientation_is_invariant_to_pca_sign_including_tie(self):
        keys = pd.DataFrame({'unit': [1, 1, 1, 2, 2, 2], 'cycle': [1, 2, 3]*2})
        loading = np.array([-1.0, 0.0])
        for values, unclear in [([0, 1, 2, 1, 1, 1], False), ([0, 1, 2, 2, 1, 0], True)]:
            features = np.column_stack([values, np.zeros(6)])
            first, info = orient_pc1(features, loading, keys)
            second, flipped = orient_pc1(features, -loading, keys)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(info['fit_unit_spearman'], flipped['fit_unit_spearman'])
            self.assertEqual(info['direction_unclear'], unclear)
            self.assertEqual(info['fit_mean_spearman'], 0 if unclear else 0.5)

    def test_constant_fit_is_unavailable(self):
        frame = pd.DataFrame({'split': ['dev']*3 + ['test'], 'unit': [1, 1, 6, 10], 'cycle': [1, 2, 1, 1]})
        frame[FEATURES] = 0.1
        dev, test, metadata = pc1_scores(frame)
        self.assertIsNone(dev)
        self.assertIsNone(test)
        self.assertEqual(metadata['unavailable'], 'zero fit variance')
