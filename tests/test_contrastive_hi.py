"""Independent numerical checks of temporal mining and OC-SVM health scoring."""
import unittest

import numpy as np
from sklearn.svm import OneClassSVM
import torch

from dataset import resample_flights
from models.contrastive_hi import ContrastiveHI, temporal_triplet_loss


class ContrastiveHIModel(unittest.TestCase):
    def test_mining_matches_explicit_distances_and_backpropagates(self):
        cycles = [1, 1, 2, 5, 6, 6]
        z = torch.tensor([[0., 1.], [0., 3.], [0., 5.], [4., 0.], [2., 3.], [2., 5.]],
                         dtype=torch.float64, requires_grad=True)
        positive = torch.tensor([[i != j and abs(a - b) <= 1 for j, b in enumerate(cycles)]
                                 for i, a in enumerate(cycles)])
        losses = []
        fallback_count = 0
        outside_count = 0
        points = z.detach().numpy()
        for i, anchor in enumerate(points):
            pos = [np.linalg.norm(anchor - other) for j, other in enumerate(points)
                   if i != j and abs(cycles[i] - cycles[j]) <= 1]
            neg = [np.linalg.norm(anchor - other) for j, other in enumerate(points)
                   if abs(cycles[i] - cycles[j]) > 1]
            outside = [distance for distance in neg if distance > max(pos)]
            fallback_count += not outside
            outside_count += bool(outside)
            losses.append(max(0, np.mean(pos) - (min(outside) if outside else max(neg)) + 3))
        self.assertGreater(fallback_count, 0)
        self.assertGreater(outside_count, 0)
        loss = temporal_triplet_loss(z, positive, 3)
        self.assertAlmostEqual(loss.item(), np.mean(losses), places=14)
        loss.backward()
        self.assertTrue(z.grad.isfinite().all())
        self.assertGreater(z.grad.norm().item(), 0)

    def test_mask_geometric_distance_and_saved_reference(self):
        torch.manual_seed(19)
        config = dict(resample_length=16, embedding_dim=4, in_features=2)
        model = ContrastiveHI(config).eval()
        x = torch.randn(7, 12, 2)
        mask = torch.ones(7, 12, dtype=torch.bool)
        mask[::2, :4] = False
        mask[1::2, [0, 2, 5]] = False
        poisoned = x.masked_fill(~mask[..., None], torch.nan)
        with torch.no_grad():
            features = model.encoder(resample_flights(x, mask, 16)).double()
            model.fit_reference(features[:4], nu=0.1)
            sklearn_svm = OneClassSVM(kernel='linear', nu=0.1).fit(features[:4].numpy())
            expected = sklearn_svm.decision_function(features.numpy()) / np.linalg.norm(sklearn_svm.coef_)
            score = model.health_score(poisoned, mask)
            np.testing.assert_allclose(score.numpy(), expected, atol=1e-14)
            self.assertTrue(torch.equal(model.health_score(x, mask), score))
            restored = ContrastiveHI(config).eval()
            restored.load_state_dict(model.state_dict())
            self.assertTrue(torch.equal(restored.health_score(poisoned, mask), score))
