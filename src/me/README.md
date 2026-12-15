# Hecktor preprocessing and inference

This package contains scripts for Hecktor 2022 resampling, tumor-centered cropping, and model inference. Medical data is not included; point the scripts at local NIfTI data and review their path configuration before running them.

## Environment

Create an isolated Python environment and install `requirements.txt`. Install matching PyTorch and torchvision builds separately, especially when using CUDA:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r src/me/requirements.txt
```

## Scripts

- `preprocess_resample_2022_fromorganizers.py` resamples organizer-format images and labels. Its Click arguments allow input and output folders to be supplied explicitly; run it with `--help` to see the options.
- `preprocess_hecktor2022.py` prepares cropped patient volumes. Review the configured paths and preprocessing assumptions before use.
- `infer_hecktor2022.py` runs inference. Review checkpoint, data, and output paths in its arguments/configuration before starting a long run.

The resampling script defaults to `_data/hecktor2022/imagesTr` and `labelsTr`, with outputs in `_data/hecktor2022/data_resampled`. Set `HECKTOR_DATA_DIR` to use another source folder. The cropping script reads that same resampled folder by default; set `HECKTOR_RESAMPLED_DIR` to override it.

The scripts are research utilities and may need dataset-specific path/configuration changes. Use a small sample first when validating a new data source.
