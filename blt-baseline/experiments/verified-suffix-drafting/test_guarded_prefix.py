"""Boundary checks at the seam between reused padded scores and new scores."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "incremental-cache"))
from guarded_prefix import GuardedPrefixEntropy


class GuardSeamTest(unittest.TestCase):
    def uncertain(self, values, start, *, monotonic=False, jump=None, cutoff=1.0):
        cfg = SimpleNamespace(monotonicity=monotonic, threshold_add=jump)
        state = SimpleNamespace(native=cfg, boundary_margin_nats=0.002)
        return GuardedPrefixEntropy._suffix_uncertain(state, torch.tensor([values]), start, cutoff)

    def test_old_absolute_hit_and_new_tail(self):
        self.assertFalse(self.uncertain([0., 1., 4.], 2))
        self.assertTrue(self.uncertain([0., 3., 1.001], 2))
        self.assertFalse(self.uncertain([0., 1.], 2))

    def test_jump_spanning_seam(self):
        for monotonic, jump in ((True, None), (False, 1.0)):
            self.assertTrue(self.uncertain([0., 4., 5.001], 2, monotonic=monotonic, jump=jump))
            self.assertFalse(self.uncertain([0., 4., 6.], 2, monotonic=monotonic, jump=jump))

    def test_native_excludes_first_jump(self):
        self.assertFalse(self.uncertain([2., 3.], 1, monotonic=True))
        self.assertFalse(self.uncertain([2., 3.], 1, jump=1.0))


if __name__ == "__main__":
    unittest.main()
