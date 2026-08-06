import unittest

import torch

from maskrcnn_benchmark.modeling.roi_heads.relation_head.relation_pair_alignment import (
    align_labels_to_filtered_relation_pairs,
)


class RelationPairAlignmentTest(unittest.TestCase):
    def test_reorders_and_subsets_labels_by_directed_pair(self):
        source_pairs = torch.tensor([[0, 1], [0, 2], [2, 1], [1, 0]])
        source_labels = torch.tensor([11, 12, 21, 10])
        filtered_pairs = torch.tensor([[2, 1], [0, 1], [1, 0]])

        labels = align_labels_to_filtered_relation_pairs(
            source_pairs,
            source_labels,
            filtered_pairs,
            num_objects=3,
        )

        self.assertEqual(labels.tolist(), [21, 11, 10])

    def test_rejects_unknown_filtered_pair(self):
        with self.assertRaisesRegex(ValueError, "not a subset"):
            align_labels_to_filtered_relation_pairs(
                torch.tensor([[0, 1]]),
                torch.tensor([4]),
                torch.tensor([[1, 0]]),
                num_objects=2,
            )

    def test_rejects_duplicate_source_pairs(self):
        with self.assertRaisesRegex(ValueError, "must be unique"):
            align_labels_to_filtered_relation_pairs(
                torch.tensor([[0, 1], [0, 1]]),
                torch.tensor([4, 5]),
                torch.tensor([[0, 1]]),
                num_objects=2,
            )

    def test_rejects_nonempty_filter_when_source_is_empty(self):
        with self.assertRaisesRegex(ValueError, "empty source"):
            align_labels_to_filtered_relation_pairs(
                torch.empty((0, 2), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
                torch.tensor([[0, 1]]),
                num_objects=2,
            )


if __name__ == "__main__":
    unittest.main()
