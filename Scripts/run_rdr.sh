#!/usr/bin/env bash
set -Eeuo pipefail

TASK="${1:-predcls}"
MODE="${2:-train}"
if (( $# >= 2 )); then
  shift 2
else
  shift "$#"
fi

CKPT_PATH="${CKPT_PATH:-}"
case "${MODE}" in
  test)
    if [[ -z "${CKPT_PATH}" && $# -gt 0 ]]; then
      CKPT_PATH="$1"
      shift
    fi
    ;;
  train_test)
    if [[ -z "${CKPT_PATH}" && $# -gt 0 && "$1" == *.pth ]]; then
      CKPT_PATH="$1"
      shift
    fi
    ;;
esac
EXTRA_ARGS=("$@")
TRAIN_FLAGS=()
if [[ "${SKIP_TEST:-0}" == "1" ]]; then
  TRAIN_FLAGS+=(--skip-test)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
REPO_ROOT="$(cd "${REPO_ROOT}" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_ENTRY="${REPO_ROOT}/tools/relation_train_net.py"
CFG_FILE="${CFG_FILE:-${REPO_ROOT}/configs/e2e_relation_X_101_32_8_FPN_1x_trans_base.yaml}"
DET_INIT_WEIGHT="${DET_INIT_WEIGHT:-}"
GLOVE_DIR="${GLOVE_DIR:-}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/mmrote_RS${PYTHONPATH:+:${PYTHONPATH}}"
NUM_GPU="${NUM_GPU:-1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs}"

MASKRCNN_SOURCE="$("${PYTHON_BIN}" -c 'import os, maskrcnn_benchmark; print(os.path.realpath(os.path.join(os.path.dirname(maskrcnn_benchmark.__file__), "..")))')"
if [[ "${MASKRCNN_SOURCE}" != "${REPO_ROOT}" ]]; then
  echo "maskrcnn_benchmark resolved outside REPO_ROOT: ${MASKRCNN_SOURCE}" >&2
  exit 2
fi

case "${TASK}" in
  predcls)
    MM_CFG_DEFAULT="${REPO_ROOT}/configs/RSOBB/STAR_obb_predcls_sgcls.py"
    USE_GT_BOX=True
    USE_GT_OBJECT_LABEL=True
    DEFAULT_MAX_ITER=10000
    DEFAULT_SOLVER_STEPS="(6500,8000)"
    DEFAULT_WARMUP_ITERS=500
    DEFAULT_VAL_PERIOD=1000
    DEFAULT_CHECKPOINT_PERIOD=5000
    ;;
  sgcls)
    MM_CFG_DEFAULT="${REPO_ROOT}/configs/RSOBB/STAR_obb_predcls_sgcls.py"
    USE_GT_BOX=True
    USE_GT_OBJECT_LABEL=False
    DEFAULT_MAX_ITER=5000
    DEFAULT_SOLVER_STEPS="(3000,4000)"
    DEFAULT_WARMUP_ITERS=300
    DEFAULT_VAL_PERIOD=3000
    DEFAULT_CHECKPOINT_PERIOD=800
    ;;
  sgdet)
    MM_CFG_DEFAULT="${REPO_ROOT}/configs/RSOBB/STAR_obb_sgdet.py"
    USE_GT_BOX=False
    USE_GT_OBJECT_LABEL=False
    DEFAULT_MAX_ITER=5000
    DEFAULT_SOLVER_STEPS="(3000,4000)"
    DEFAULT_WARMUP_ITERS=300
    DEFAULT_VAL_PERIOD=3000
    DEFAULT_CHECKPOINT_PERIOD=800
    ;;
  *)
    echo "Unsupported task: ${TASK}. Expected predcls, sgcls, or sgdet." >&2
    exit 2
    ;;
esac

MM_CFG="${MM_CFG:-${MM_CFG_DEFAULT}}"
MAX_ITER="${MAX_ITER:-${DEFAULT_MAX_ITER}}"
SOLVER_STEPS="${SOLVER_STEPS:-${DEFAULT_SOLVER_STEPS}}"
WARMUP_ITERS="${WARMUP_ITERS:-${DEFAULT_WARMUP_ITERS}}"
VAL_PERIOD="${VAL_PERIOD:-${DEFAULT_VAL_PERIOD}}"
CHECKPOINT_PERIOD="${CHECKPOINT_PERIOD:-${DEFAULT_CHECKPOINT_PERIOD}}"
IMS_PER_BATCH="${IMS_PER_BATCH:-2}"
TEST_IMS_PER_BATCH="${TEST_IMS_PER_BATCH:-${NUM_GPU}}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ID="${TIMESTAMP}_g${NUM_GPU}_RDR_${TASK}_OBB"
RUN_ROOT="${OUTPUT_ROOT}/${TASK}/${RUN_ID}"
RUN_DIR="${RUN_ROOT}/runs"
VAL_DIR="${RUN_ROOT}/val"
TEST_DIR="${RUN_ROOT}/test"
LOG_FILE="${RUN_ROOT}/console.log"

require_file() {
  local label="$1"
  local path="$2"
  if [[ -z "${path}" || ! -f "${path}" ]]; then
    echo "${label} is missing or not a file: ${path:-<unset>}" >&2
    exit 2
  fi
}

require_dir() {
  local label="$1"
  local path="$2"
  if [[ -z "${path}" || ! -d "${path}" ]]; then
    echo "${label} is missing or not a directory: ${path:-<unset>}" >&2
    exit 2
  fi
}

COMMON_ARGS=(
  --config-file "${CFG_FILE}"
  --mm_config "${MM_CFG}"
  MODEL.ROI_RELATION_HEAD.USE_GT_BOX "${USE_GT_BOX}"
  MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL "${USE_GT_OBJECT_LABEL}"
  MODEL.ROI_RELATION_HEAD.PREDICT_USE_BIAS False
  MODEL.ROI_RELATION_HEAD.PREDICTOR RPCM
  PATCHING.KEEP_IMAGES_ON_CPU True
  PATCHING.RELATION_PATCH.ENABLE True
  PATCHING.RELATION_PATCH.METHOD greedy
  PATCHING.RELATION_PATCH.MAX_EXTRA_WINDOWS 4
  PATCHING.RELATION_PATCH.MAX_ADD_REL_WINDOWS 4
  PATCHING.RELATION_PATCH.POST_SELECTION_MERGE_MODE preserve_selected
  PATCHING.PATCH_STRATEGY_LEVEL1.PHYSICAL_SIZE 1024
  PATCHING.PATCH_STRATEGY_LEVEL2.PHYSICAL_SIZE 2048
  PATCHING.PATCH_STRATEGY_LEVEL3.PHYSICAL_SIZE 4096
  PATCHING.PATCH_STRATEGY_LEVEL1.OVERLAP_RATIO 0.15
  PATCHING.PATCH_STRATEGY_LEVEL2.OVERLAP_RATIO 0.15
  PATCHING.PATCH_STRATEGY_LEVEL3.OVERLAP_RATIO 0.20
  PATCHING.VALID_COVERAGE.ENABLE False
  PATCHING.GLOBAL_MEMORY.ENABLE True
  PATCHING.GLOBAL_MEMORY.ENABLE_GTBOX True
  PATCHING.GLOBAL_MEMORY.ENABLE_SGDET True
  MODEL.ROI_RELATION_HEAD.DISABLE_GLOBAL_MEMORY False
  MODEL.ROI_RELATION_HEAD.DISABLE_GLOBAL_POSITION False
  MODEL.ROI_RELATION_HEAD.RPCM_DISABLE_OBJ_SIDE_GM False
  MODEL.ROI_RELATION_HEAD.RPCM_DISABLE_REL_SIDE_GM True
  MODEL.ROI_RELATION_HEAD.MULTI_VIEW.ENABLE True
  MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.ENABLE True
  MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.AUTO_HEAD_ROUTING True
  MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.FUSION_MODE add
  MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.ADD_ALPHA_MODE pair_scalar
  MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.APPLY_ALPHA_TO_PREDICTOR_SIDE True
  MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.DISABLE_ON_PATCH False
  MODEL.ROI_RELATION_HEAD.MULTI_VIEW.CORRIDOR.DISABLE_ON_FALLBACK True
  PATCHING.USE_FALLBACK_TRAIN True
  PATCHING.USE_FALLBACK_EVAL True
  PATCHING.FALLBACK.PREDCLS_USE_ALL_PAIRS_UNIVERSE True
  PATCHING.FALLBACK.SGDET_USE_ALL_PAIRS_UNIVERSE True
  PATCHING.FALLBACK.TOPK_PER_SUBJECT 4
  PATCHING.FALLBACK.TOPK_GLOBAL_CAP 1024
  PATCHING.FALLBACK.TOPK_TRAIN_KEEP_POSITIVE True
  PATCHING.FALLBACK.USE_ACTUAL_PATCH_PAIR_COVERAGE_EVAL False
  SOLVER.WARMUP_ITERS "${WARMUP_ITERS}"
  SOLVER.IMS_PER_BATCH "${IMS_PER_BATCH}"
  TEST.IMS_PER_BATCH "${TEST_IMS_PER_BATCH}"
  SOLVER.MAX_ITER "${MAX_ITER}"
  SOLVER.BASE_LR 1e-3
  SOLVER.SCHEDULE.TYPE WarmupMultiStepLR
  SOLVER.STEPS "${SOLVER_STEPS}"
  SOLVER.VAL_PERIOD "${VAL_PERIOD}"
  SOLVER.CHECKPOINT_PERIOD "${CHECKPOINT_PERIOD}"
  SOLVER.PRE_VAL False
  SOLVER.GRAD_NORM_CLIP 5.0
  MODEL.ROI_RELATION_HEAD.BATCH_SIZE_PER_IMAGE 512
  MODEL.ROI_RELATION_HEAD.USE_FOCAL_LOSS False
  DTYPE float32
  GLOVE_DIR "${GLOVE_DIR}"
  feat_update_step 3
  Type Large_RS_OBB
  filter_method PPG
  Sema_F False
  TEST.RELATION.PREDCLS_SGCLS_GT_MODE legacy_hbb
  TEST.ALLOW_LOAD_FROM_CACHE False
  OUTPUT_DIR "${RUN_DIR}"
  outpath "${RUN_DIR}"
  val_outpath "${VAL_DIR}"
  test_outpath "${TEST_DIR}"
)

print_audit() {
  cat <<EOF
[RDR] task=${TASK} mode=${MODE}
[RDR] gt_box=${USE_GT_BOX} gt_object_label=${USE_GT_OBJECT_LABEL}
[RDR] modules=RWA:on,OIC:on,CGR:on
[RDR] rwa=greedy,k=4,post_merge=preserve_selected
[RDR] oic=object_anchor:on,corridor:on,relation_prior:off
[RDR] fallback=residual_topk,k=4,cap=1024,keep_positive=true
[RDR] patch_context=gm:on,corridor:on fallback_context=gm:off,corridor:off
[RDR] schedule=${MAX_ITER}/${SOLVER_STEPS} warmup=${WARMUP_ITERS}
[RDR] skip_post_train_test=${SKIP_TEST:-0}
[RDR] repo_root=${REPO_ROOT}
[RDR] maskrcnn_source=${MASKRCNN_SOURCE}
[RDR] star_data_root=${STAR_DATA_ROOT:-<unset>}
[RDR] glove_dir=${GLOVE_DIR:-<unset>}
[RDR] output=${RUN_ROOT}
EOF
}

print_command() {
  local weight="$1"
  printf '[RDR-CMD] '
  printf '%q ' "${PYTHON_BIN}" -u "${TRAIN_ENTRY}" "${TRAIN_FLAGS[@]}" --mm_weight "${weight}"
  printf '%q ' "${COMMON_ARGS[@]}" "${EXTRA_ARGS[@]}"
  printf '\n'
}

run_python() {
  local weight="$1"
  shift
  mkdir -p "${RUN_DIR}" "${VAL_DIR}" "${TEST_DIR}"
  "${PYTHON_BIN}" -u "${TRAIN_ENTRY}" \
    "${TRAIN_FLAGS[@]}" \
    --mm_weight "${weight}" \
    "${COMMON_ARGS[@]}" \
    "$@" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
}

find_latest_ckpt() {
  find "${RUN_DIR}" -maxdepth 1 -type f -name '*.pth' -print \
    | sort -V | tail -n 1
}

print_audit

case "${MODE}" in
  dry_run)
    print_command "${CKPT_PATH:-${DET_INIT_WEIGHT:-<weight>}}"
    ;;
  train)
    require_file DET_INIT_WEIGHT "${DET_INIT_WEIGHT}"
    require_dir GLOVE_DIR "${GLOVE_DIR}"
    run_python "${DET_INIT_WEIGHT}"
    ;;
  test)
    require_file CKPT_PATH "${CKPT_PATH}"
    require_dir GLOVE_DIR "${GLOVE_DIR}"
    run_python "${CKPT_PATH}" Only_test True
    ;;
  train_test)
    require_file DET_INIT_WEIGHT "${DET_INIT_WEIGHT}"
    require_dir GLOVE_DIR "${GLOVE_DIR}"
    run_python "${DET_INIT_WEIGHT}"
    TEST_WEIGHT="${CKPT_PATH:-$(find_latest_ckpt)}"
    require_file TEST_WEIGHT "${TEST_WEIGHT}"
    run_python "${TEST_WEIGHT}" Only_test True
    ;;
  *)
    echo "Usage: $0 {predcls|sgcls|sgdet} {train|test|train_test|dry_run} [checkpoint] [opts...]" >&2
    exit 2
    ;;
esac
