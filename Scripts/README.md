# RDR Launchers

The launchers run the complete RDR configuration with RWA, OIC, and CGR
enabled:

- RWA uses greedy uncovered-pair updates, a window budget of four, and
  `preserve_selected` post-selection merge;
- OIC enables the object anchor and interaction corridor on local windows;
- CGR uses residual top-k routing with four pairs per subject and a global cap
  of 1024;
- global memory and the interaction corridor are disabled on the CGR branch.

## Required Inputs

```bash
export STAR_DATA_ROOT=/path/to/STAR_SGG
export GLOVE_DIR=/path/to/glove
export DET_INIT_WEIGHT=/path/to/OBB_swin_L_OBD.pth
```

## Training

```bash
bash Scripts/predcls.sh train
bash Scripts/sgcls.sh train
bash Scripts/sgdet.sh train
```

Set `SKIP_TEST=1` to stop after training without running the subsequent test.

## Evaluation

```bash
bash Scripts/predcls.sh test /path/to/predcls_checkpoint.pth
bash Scripts/sgcls.sh test /path/to/sgcls_checkpoint.pth
bash Scripts/sgdet.sh test /path/to/sgdet_checkpoint.pth
```

## Configuration Check

```bash
bash Scripts/predcls.sh dry_run
bash Scripts/sgcls.sh dry_run
bash Scripts/sgdet.sh dry_run
```

The dry run prints the task flags, RDR configuration, schedule, paths, and
resolved Python command without starting an experiment.

## Optional Environment Variables

- `CUDA_VISIBLE_DEVICES`, default `0`
- `NUM_GPU`, default `1`
- `PYTHON_BIN`, default `python3`
- `OUTPUT_ROOT`, default `<repo>/outputs`
- `MAX_ITER`, `SOLVER_STEPS`, `WARMUP_ITERS`
- `VAL_PERIOD`, `CHECKPOINT_PERIOD`
- `IMS_PER_BATCH`, `TEST_IMS_PER_BATCH`
- `SKIP_TEST`, default `0`

PredCls defaults to `10000/(6500,8000)`. SGCls and SGDet default to
`5000/(3000,4000)`. Additional configuration overrides can be appended to a
launcher command:

```bash
bash Scripts/predcls.sh test /path/to/model.pth \
  TEST.RELATION.RECALL_AT_K "(20,50,100)"
```
