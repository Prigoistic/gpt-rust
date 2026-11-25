import unittest

import torch
from repair import ReferenceSelection


class ReferenceSelectionTest(unittest.TestCase):
    def test_checks_only_close_positions_on_their_own_prefix(self):
        prefixes = []

        class Target:
            def next_logits(self, prefix):
                prefixes.append(prefix.tolist()[0])
                return torch.tensor([[0.0, 2.0]]), None

        choose = ReferenceSelection(Target(), 0.0625)
        scores = torch.tensor([[4, 4], [9, 1], [1.0625, 1]], dtype=torch.float16)
        output = choose(scores, torch.tensor([[8, 9, 10, 11, 12, 13]]), 2)
        self.assertEqual(output, [1, 0, 1])
        self.assertEqual(prefixes, [[8, 9, 10], [8, 9, 10, 11, 12]])
        self.assertEqual((choose.checked, choose.changed), (2, 2))


if __name__ == "__main__":
    unittest.main()
