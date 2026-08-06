# STAR Dataset

Download the STAR images and annotations from the
[STAR dataset repository](https://huggingface.co/datasets/Zhuzi24/STAR).
Merge the train, validation, and test images into one `STAR_img` directory.

Use the following layout:

```text
STAR_SGG/
|-- STAR_img/                         # All STAR images
|-- STAR-SGG-with-attri.h5
|-- STAR-SGG-dicts-with-attri.json
`-- STAR_image_data_v1.json
```

Set the dataset root before launching training or evaluation:

```bash
export STAR_DATA_ROOT=/absolute/path/to/STAR_SGG
```

`maskrcnn_benchmark/config/paths_catalog.py` reads `STAR_DATA_ROOT`; no source
edit is required. The launcher also accepts `GLOVE_DIR` and `DET_INIT_WEIGHT`
for the GloVe directory and detector initialization checkpoint.

The dataset and generated cache files are intentionally excluded from Git.
