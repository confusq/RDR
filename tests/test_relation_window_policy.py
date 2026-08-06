import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "maskrcnn_benchmark"
    / "modeling"
    / "detector"
    / "relation_window_policy.py"
)
SPEC = importlib.util.spec_from_file_location("relation_window_policy_under_test", MODULE_PATH)
POLICY_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POLICY_MODULE)
select_relation_window_indices = POLICY_MODULE.select_relation_window_indices


class RelationWindowPolicyTest(unittest.TestCase):
    def setUp(self):
        self.cover = np.asarray(
            [
                [1, 1, 0, 0],
                [1, 1, 1, 0],
                [0, 0, 1, 1],
                [0, 0, 0, 1],
            ],
            dtype=np.bool_,
        )
        self.valid = [0, 1, 2, 3]

    def test_greedy_updates_uncovered_edges(self):
        picked = select_relation_window_indices(
            self.cover,
            self.valid,
            budget=2,
        )
        self.assertEqual(picked, [0, 3])

    def test_invalid_candidate_index_fails_fast(self):
        with self.assertRaises(ValueError):
            select_relation_window_indices(
                self.cover,
                [0, 4],
                budget=2,
            )


if __name__ == "__main__":
    unittest.main()
