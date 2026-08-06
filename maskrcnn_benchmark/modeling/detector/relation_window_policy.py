import numpy as np


def select_relation_window_indices(
    cover,
    valid_indices,
    budget,
    min_gain=1,
    score_vec=None,
):
    """Greedily select windows by marginal uncovered-pair gain."""
    cover = np.asarray(cover, dtype=np.bool_)
    valid = [int(index) for index in valid_indices]
    limit = min(max(0, int(budget)), len(valid))

    if cover.ndim != 2:
        raise ValueError("cover must be a two-dimensional edge-by-window matrix")
    if any(index < 0 or index >= cover.shape[1] for index in valid):
        raise ValueError("valid_indices contains an out-of-range candidate index")
    if limit == 0:
        return []

    weights = None if score_vec is None else np.asarray(score_vec, dtype=np.float32)
    if weights is not None and weights.shape != (cover.shape[0],):
        raise ValueError("score_vec must contain one value per candidate edge")

    picked = []
    uncovered = np.ones((cover.shape[0],), dtype=np.bool_)
    remaining = set(valid)
    threshold = max(1, int(min_gain))

    while len(picked) < limit and remaining:
        best_gain = -1.0
        best_index = None
        for index in sorted(remaining):
            newly_covered = np.logical_and(uncovered, cover[:, index])
            if weights is None:
                gain = float(np.count_nonzero(newly_covered))
            else:
                gain = float(weights[newly_covered].sum())
            if gain > best_gain:
                best_gain = gain
                best_index = index

        if best_index is None:
            break
        if weights is None and best_gain < threshold:
            break
        if weights is not None and best_gain <= 1e-6 and picked:
            break

        picked.append(int(best_index))
        uncovered[np.logical_and(uncovered, cover[:, best_index])] = False
        remaining.remove(best_index)

    return picked
