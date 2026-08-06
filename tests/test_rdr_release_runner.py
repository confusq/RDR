from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "Scripts" / "run_rdr.sh"


def _runner_text():
    return RUNNER.read_text(encoding="utf-8")


def test_runner_enables_complete_rdr_method():
    text = _runner_text()

    required = (
        "PATCHING.RELATION_PATCH.ENABLE True",
        "PATCHING.GLOBAL_MEMORY.ENABLE True",
        "MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.ENABLE True",
        "PATCHING.USE_FALLBACK_TRAIN True",
        "PATCHING.USE_FALLBACK_EVAL True",
    )
    for setting in required:
        assert setting in text


def test_runner_uses_rwa_k4_policy():
    text = _runner_text()

    expected = (
        "PATCHING.RELATION_PATCH.METHOD greedy",
        "PATCHING.RELATION_PATCH.MAX_EXTRA_WINDOWS 4",
        "PATCHING.RELATION_PATCH.MAX_ADD_REL_WINDOWS 4",
        "PATCHING.RELATION_PATCH.POST_SELECTION_MERGE_MODE preserve_selected",
    )
    for setting in expected:
        assert setting in text


def test_runner_uses_oic_object_anchor_contract():
    text = _runner_text()

    expected = (
        "MODEL.ROI_RELATION_HEAD.RPCM_DISABLE_OBJ_SIDE_GM False",
        "MODEL.ROI_RELATION_HEAD.RPCM_DISABLE_REL_SIDE_GM True",
        "MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.DISABLE_ON_PATCH False",
        "MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.DISABLE_ON_FALLBACK True",
    )
    for setting in expected:
        assert setting in text


def test_runner_preserves_three_sgg_mode_contracts():
    text = _runner_text()

    assert "predcls)" in text
    assert "sgcls)" in text
    assert "sgdet)" in text
    assert "USE_GT_BOX=True" in text
    assert "USE_GT_BOX=False" in text
    assert "USE_GT_OBJECT_LABEL=True" in text
    assert "USE_GT_OBJECT_LABEL=False" in text
    assert "STAR_obb_predcls_sgcls.py" in text
    assert "STAR_obb_sgdet.py" in text


def test_runner_uses_cgr_residual_routing():
    text = _runner_text()

    expected = (
        "PATCHING.FALLBACK.PREDCLS_USE_ALL_PAIRS_UNIVERSE True",
        "PATCHING.FALLBACK.SGDET_USE_ALL_PAIRS_UNIVERSE True",
        "PATCHING.FALLBACK.TOPK_PER_SUBJECT 4",
        "PATCHING.FALLBACK.TOPK_GLOBAL_CAP 1024",
        "PATCHING.FALLBACK.TOPK_TRAIN_KEEP_POSITIVE True",
        "MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.DISABLE_ON_FALLBACK True",
    )
    for setting in expected:
        assert setting in text


def test_runner_records_task_specific_schedules():
    text = _runner_text()

    assert "DEFAULT_MAX_ITER=10000" in text
    assert 'DEFAULT_SOLVER_STEPS="(6500,8000)"' in text
    assert "DEFAULT_MAX_ITER=5000" in text
    assert 'DEFAULT_SOLVER_STEPS="(3000,4000)"' in text
    assert 'MAX_ITER="${MAX_ITER:-${DEFAULT_MAX_ITER}}"' in text


def test_launchers_are_task_specific():
    wrappers = {
        "predcls.sh": "predcls",
        "sgcls.sh": "sgcls",
        "sgdet.sh": "sgdet",
    }
    for filename, task in wrappers.items():
        text = (ROOT / "Scripts" / filename).read_text(encoding="utf-8")
        assert f'run_rdr.sh" {task} "$@"' in text


def test_runner_forces_imports_from_selected_repo_root():
    text = _runner_text()

    assert 'REPO_ROOT="$(cd "${REPO_ROOT}" && pwd)"' in text
    assert 'export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/mmrote_RS' in text
    assert 'MASKRCNN_SOURCE="$("${PYTHON_BIN}" -c' in text
    assert 'if [[ "${MASKRCNN_SOURCE}" != "${REPO_ROOT}" ]]' in text
    assert '[RDR] maskrcnn_source=${MASKRCNN_SOURCE}' in text


def test_train_mode_does_not_consume_config_overrides_as_a_checkpoint():
    text = _runner_text()

    assert 'CKPT_PATH="${CKPT_PATH:-}"' in text
    assert 'case "${MODE}" in' in text
    assert "if (( $# >= 2 )); then" in text
    assert "if [[ -z \"${CKPT_PATH}\" && $# -gt 0 && \"$1\" == *.pth ]]" in text


def test_training_can_skip_post_train_evaluation():
    text = _runner_text()

    assert 'if [[ "${SKIP_TEST:-0}" == "1" ]]' in text
    assert "TRAIN_FLAGS+=(--skip-test)" in text
    assert '"${TRAIN_FLAGS[@]}" \\' in text
