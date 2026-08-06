# RDR

Implementation of Relational Decomposition and Reconciliation (RDR) for
remote sensing scene graph generation, based on
[SGG-ToolKit](https://github.com/Zhuzi24/SGG-ToolKit).

## Introduction

RDR decomposes a large-format remote sensing image into relation-oriented
local reasoning views and reconciles their predictions into a unified
image-level scene graph.

- **Relation-Guided Window Augmentation (RWA)** supplements the base sliding
  windows with a compact set of relation-guided windows, improving the joint
  observability of relation-relevant objects under a limited window budget.
- **Object-Interaction Consistency (OIC)** reconciles repeated observations of
  the same image-level relation by combining localized interaction evidence
  with identity-aligned global object anchors.
- **Coverage-Guided Global Relation Reasoning (CGR)** identifies locally
  uncovered residual relations and selectively routes a budget-controlled
  subset to image-level reasoning.

Local and residual predictions are consolidated according to their shared
image-level object identities, avoiding exhaustive inference over the complete
candidate graph. The repository provides PredCls, SGCls, and SGDet
configurations for STAR.

<p align="center">
  <img src="docs/assets/rdr_framework.png" width="100%" alt="RDR framework">
</p>

## Installation

Check [INSTALL.md](INSTALL.md) for environment setup and compilation
instructions.

## Dataset

Check [DATASET.md](DATASET.md) for STAR dataset preparation and directory
structure.

## Pretrained Models


Pretrained checkpoints for PredCls, SGCls, and SGDet on STAR are available at
[confusq/RDR](https://huggingface.co/confusq/RDR).

## Required Files and Paths

Before training or evaluation, prepare:

- STAR images and annotations following [DATASET.md](DATASET.md);
- GloVe word vectors;
- the OBB detector initialization checkpoint, such as
  `OBB_swin_L_OBD.pth`;
- a trained checkpoint when running evaluation.

Set the paths through environment variables:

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

The three scripts use the same model and select the corresponding SGG task
setting.

## Evaluation

```bash
bash Scripts/predcls.sh test /path/to/predcls_checkpoint.pth
bash Scripts/sgcls.sh test /path/to/sgcls_checkpoint.pth
bash Scripts/sgdet.sh test /path/to/sgdet_checkpoint.pth
```

To inspect the resolved configuration without starting an experiment:

```bash
bash Scripts/predcls.sh dry_run
bash Scripts/sgcls.sh dry_run
bash Scripts/sgdet.sh dry_run
```

## Configuration Notes

- `CUDA_VISIBLE_DEVICES` selects the GPU used by a launcher.
- `OUTPUT_ROOT` sets the output directory.
- `MAX_ITER`, `SOLVER_STEPS`, and `IMS_PER_BATCH` override the default
  training schedule and batch size.
- Additional configuration options can be appended to a launcher command.

The default configuration uses greedy RWA selection with a window budget of
four. OIC and CGR are enabled for all three SGG tasks. See
[Scripts/README.md](Scripts/README.md) for the complete launcher interface.

## Acknowledgments

This code is developed on top of
[SGG-ToolKit](https://github.com/Zhuzi24/SGG-ToolKit). We thank the authors for
making their code available.

## Citation

Citation information will be added after publication.
