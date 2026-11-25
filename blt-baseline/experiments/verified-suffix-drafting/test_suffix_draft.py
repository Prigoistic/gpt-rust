import unittest
from suffix_draft import SuffixDraft


def ids(data):
    return [b + 4 for b in data]


class SuffixDraftTest(unittest.TestCase):
    def setUp(self):
        self.policy = SuffixDraft()

    def test_copy_with_all_byte_values(self):
        data = bytes((0, 254, 1, 255))
        self.policy.commit(ids(data + b"next" + data))
        self.assertEqual(self.policy.propose(4), ids(b"next"))

    def test_overlapping_copy(self):
        self.policy.commit(ids(b"abababa"))
        self.assertEqual(self.policy.propose(4), ids(b"baba"))

    def test_no_match_and_reset_at_each_special(self):
        for special in range(4):
            self.policy.commit(ids(b"uniqueABCDnext") + [special] + ids(b"ABCD"))
            self.assertIsNone(self.policy.propose(4))

    def test_recent_tie_and_rollback(self):
        self.policy.commit(ids(b"ABCD1111ABCD2222ABCD"))
        self.assertEqual(self.policy.propose(4), ids(b"2222"))
        self.assertEqual(self.policy.propose(2), ids(b"22"))
        self.assertTrue(self.policy.history.endswith(b"ABCD"))
        self.policy.commit(ids(b"3333ABCD"))
        self.assertEqual(self.policy.propose(4), ids(b"3333"))

    def test_window_and_minimum_match(self):
        self.policy.commit(ids(b"ABCDxyz" + b"-" * 2048 + b"ABCD"))
        self.assertEqual(len(self.policy.history), 2048)
        self.assertIsNone(self.policy.propose(4))
        self.policy.commit([1] + ids(b"abcXabc"))
        self.assertIsNone(self.policy.propose(4))


if __name__ == "__main__":
    unittest.main()
