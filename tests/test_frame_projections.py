import math
import unittest

import torch
import torch.nn.functional as F

from models.frame_projections import (FrameProjections, frame_views, gabor_spectrum,
                                      instance_contrast, resample_flights)


class FrameProjectionMath(unittest.TestCase):
    def test_projection_matches_direct_discrete_sums(self):
        signal = torch.tensor([[[1., -3., 2., 4., -1.]]], dtype=torch.float64)
        n = signal.shape[-1]
        scales = torch.tensor([1., 2.5, 8.], dtype=torch.float64)
        fourier, gabor = frame_views(signal, gabor_spectrum(n, scales))
        samples = signal.flatten().tolist()
        dft = [sum(value * complex(math.cos(phase), math.sin(phase))
                   for t, value in enumerate(samples) for phase in [-2 * math.pi * k * t / n])
               / math.sqrt(n) for k in range(n // 2 + 1)]
        cwt = [[abs(sum(value * math.exp(-lag**2) / math.sqrt(math.pi * scale)
                        * complex(math.cos(2 * math.pi * lag), math.sin(2 * math.pi * lag))
                        for t, value in enumerate(samples) for lag in [(b - t) / scale]))
                for b in range(n)] for scale in scales.tolist()]
        torch.testing.assert_close(fourier.flatten(), torch.tensor(dft, dtype=torch.complex128),
                                   rtol=0, atol=2e-14)
        torch.testing.assert_close(gabor[0, 0], torch.tensor(cwt, dtype=torch.float64),
                                   rtol=0, atol=2e-14)

    def test_mask_mapping_and_gradients(self):
        signal = torch.tensor([[[float('nan')], [2.], [12.], [4.], [8.]],
                               [[1.], [3.], [6.], [1.], [2.]]])
        mask = torch.tensor([[False, True, False, True, True], [False, False, True, False, False]])
        torch.testing.assert_close(resample_flights(signal, mask, 5),
                                   torch.tensor([[[2., 3., 4., 6., 8.]], [[6.] * 5]]))
        with self.assertRaisesRegex(ValueError, 'at least one valid'):
            resample_flights(signal, torch.zeros_like(mask), 5)

        torch.set_num_threads(2)
        model = FrameProjections(dict(in_features=1, resample_length=16, temperature=0.15, encoder_width=4,
                                      embedding_dim=8, gabor_min_scale=1, gabor_max_scale=8, gabor_scales=4))
        a, b = model.pretraining_losses(signal, mask)
        (a + b).backward()
        self.assertTrue(torch.isfinite(a + b))
        for name, parameter in model.named_parameters():
            if name.startswith(('fourier_mapper.', 'gabor_mapper.')):
                self.assertIsNone(parameter.grad)
            else:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        model.eval()
        torch.testing.assert_close(model.representation(signal, mask),
                                   model.representation(signal.masked_fill(~mask.unsqueeze(-1), 999), mask))
        self.assertEqual(model.representation(signal, mask).shape, (2, 24))

    def test_contrast_matches_symmetric_positive_and_negatives(self):
        left = F.normalize(torch.tensor([[1., 0.], [0.1, 0.9], [-0.5, 0.3]], dtype=torch.float64), dim=-1)
        right = F.normalize(torch.tensor([[0.8, 0.2], [0.2, 0.8], [-1., 0.]], dtype=torch.float64), dim=-1)
        packed = [*left, *right]
        terms = []
        for i, a in enumerate(packed):
            weights = [math.exp(float(a @ b) / 0.15) if i != j else 0. for j, b in enumerate(packed)]
            terms.append(-math.log(weights[(i + len(left)) % len(packed)] / sum(weights)))
        self.assertAlmostEqual(instance_contrast(left, right, 0.15).item(), sum(terms) / len(terms), places=14)
