import torch


def align_labels_to_filtered_relation_pairs(
    source_pairs,
    source_labels,
    filtered_pairs,
    num_objects,
):
    """Reindex pair-aligned labels after an eval-time relation-pair filter."""
    if source_pairs is None or source_labels is None or filtered_pairs is None:
        raise ValueError("source pairs, source labels, and filtered pairs are required")
    if source_pairs.ndim != 2 or source_pairs.size(1) != 2:
        raise ValueError("source_pairs must have shape [N, 2]")
    if filtered_pairs.ndim != 2 or filtered_pairs.size(1) != 2:
        raise ValueError("filtered_pairs must have shape [M, 2]")
    if source_labels.size(0) != source_pairs.size(0):
        raise ValueError(
            "source label count does not match source pair count: "
            f"labels={source_labels.size(0)} pairs={source_pairs.size(0)}"
        )
    if num_objects <= 0 and filtered_pairs.numel() > 0:
        raise ValueError("num_objects must be positive for non-empty relation pairs")
    if filtered_pairs.numel() == 0:
        return source_labels[:0]
    if source_pairs.numel() == 0:
        raise ValueError("filtered relation pairs are not a subset of an empty source pair list")

    source_pairs = source_pairs.to(dtype=torch.long)
    filtered_pairs = filtered_pairs.to(device=source_pairs.device, dtype=torch.long)
    if torch.any(source_pairs < 0) or torch.any(source_pairs >= num_objects):
        raise ValueError("source relation pair contains an out-of-range object index")
    if torch.any(filtered_pairs < 0) or torch.any(filtered_pairs >= num_objects):
        raise ValueError("filtered relation pair contains an out-of-range object index")

    source_keys = source_pairs[:, 0] * int(num_objects) + source_pairs[:, 1]
    filtered_keys = filtered_pairs[:, 0] * int(num_objects) + filtered_pairs[:, 1]
    if torch.unique(source_keys).numel() != source_keys.numel():
        raise ValueError("source relation pairs must be unique for deterministic label alignment")

    source_row_by_key = torch.full(
        (int(num_objects) * int(num_objects),),
        -1,
        dtype=torch.long,
        device=source_pairs.device,
    )
    source_row_by_key[source_keys] = torch.arange(
        source_keys.numel(),
        dtype=torch.long,
        device=source_pairs.device,
    )
    source_indices = source_row_by_key[filtered_keys]
    missing_mask = source_indices < 0
    if bool(torch.any(missing_mask).item()):
        missing = int(missing_mask.sum().item())
        raise ValueError(
            f"filtered relation pairs are not a subset of the source pairs: missing={missing}"
        )

    return source_labels.index_select(0, source_indices.to(source_labels.device))


def align_precomputed_relation_labels(
    source_pair_lists,
    source_label_lists,
    filtered_pair_lists,
    num_objects_per_image,
):
    if not (
        len(source_pair_lists)
        == len(source_label_lists)
        == len(filtered_pair_lists)
        == len(num_objects_per_image)
    ):
        raise ValueError("pair, label, filtered-pair, and object-count lists must have equal length")

    return [
        align_labels_to_filtered_relation_pairs(source_pairs, source_labels, filtered_pairs, num_objects)
        for source_pairs, source_labels, filtered_pairs, num_objects in zip(
            source_pair_lists,
            source_label_lists,
            filtered_pair_lists,
            num_objects_per_image,
        )
    ]
