# RDR Launchers

The launchers run the complete RDR configuration with RWA, OIC, and CGR
enabled:

- RWA uses greedy uncovered-pair updates, a window budget of four, and
  `preserve_selected` post-selection merge;
- OIC enables the object anchor and interaction corridor on local windows;
- CGR uses residual top-k routing with four pairs per subject and a global cap
  of 1024;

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
