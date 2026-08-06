import ast
import copy
from pathlib import Path

import numpy as np


SOURCE_PATH = (
    Path(__file__).resolve().parents[1]
    / "maskrcnn_benchmark"
    / "modeling"
    / "detector"
    / "two_stage_RS_multi_12.py"
)


def _load_merge_function():
    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_merge_windows_by_coverage_np"
    )
    function = copy.deepcopy(function)
    function.decorator_list = []
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(SOURCE_PATH), "exec"), namespace)
    return namespace[function.name]


def test_release_window_merge_executes_holes_first_path():
    merge = _load_merge_function()
    base = np.asarray([[0, 0, 5, 5]], dtype=np.int32)
    relation = np.asarray([[0, 0, 10, 10]], dtype=np.int32)
    boxes = np.asarray([[1, 1, 2, 2], [8, 8, 9, 9]], dtype=np.float32)
    edges = np.asarray([[0, 1]], dtype=np.int32)

    merged = merge(
        object(),
        base,
        relation,
        np.asarray([[1, 1, 9, 9]], dtype=np.float32),
        boxes_hbb_xyxy=boxes,
        rel_edges_fg=edges,
        max_add=4,
        post_selection_mode="preserve_selected",
    )

    np.testing.assert_array_equal(merged, np.concatenate([base, relation]))
