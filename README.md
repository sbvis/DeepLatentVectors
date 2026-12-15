# DeepLatentVectors

Research code for learning and using latent representations of 3D medical images. The repository contains several related but independently developed projects; each project has its own runtime and dependencies.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/me/` | Hecktor 2022 preprocessing, inference, and DAE/SimMIM models |
| `src/ModelRun/` | DAE pretraining and model utilities |
| `src/PETReconstruction/` | PET reconstruction and segmentation experiments |
| `src/DataProcessing/` | Earlier data conversion, cropping, and analysis scripts |
| `src/Visualization/` | Browser-based latent-space and volume visualization |
| `_data/` | Local dataset area; some legacy/preprocessed data is already tracked, while new local data is ignored |

`arc/`, `Backup/`, and notebook files contain historical experiments. The `Visualization/lib/` and `Visualization/nifti/` directories contain third party libraries and should be treated as vendored code.

## Choosing a project

Each project should be installed in its own environment. The model projects use different MONAI and timm versions, so combining their requirements into one environment can cause dependency conflicts.

- **DAE pretraining:** see [src/ModelRun/README.md](src/ModelRun/README.md) and install [src/ModelRun/requirements.txt](src/ModelRun/requirements.txt).
- **PET reconstruction:** see [src/PETReconstruction/README.md](src/PETReconstruction/README.md) and install [src/PETReconstruction/requirements.txt](src/PETReconstruction/requirements.txt).
- **Hecktor preprocessing/inference:** see [src/me/README.md](src/me/README.md) and install [src/me/requirements.txt](src/me/requirements.txt).
- **Data processing utilities:** see [src/DataProcessing/README.md](src/DataProcessing/README.md).
- **Visualization:** open [src/Visualization/index.html](src/Visualization/index.html) in a browser. See [src/Visualization/README.md](src/Visualization/README.md) for notes.

## Data and checkpoints

Medical images and trained checkpoints are not generally distributed with the source. A few legacy data files and ONNX exports are already tracked; `.gitignore` prevents adding new local data, checkpoints, and experiment output by accident. Configure input/output paths for your machine and follow dataset access terms. Do not rely on Windows drive paths or shortcut (`.lnk`) files from another machine.

## Known setup limits

- `src/ModelRun/main_runner.py` imports a `data` package that is not present in this checkout. Supply the project's dataset loader before starting a training run.
- Some scripts in `src/DataProcessing/` and `src/me/` still contain machine-specific paths or interactive debugging statements. Review the selected script and its inputs before processing a dataset.
- The codebase contains archived experiments and vendored third-party assets. These are retained for reference and are not part of a single unified application.

## Maintenance

- Install the pinned lint tool with `pip install -r requirements-dev.txt`, then run `ruff format src` and `ruff check src` from the repository root.
- `.editorconfig` defines spaces, line endings, and final newlines for Python, JavaScript, shell, and documentation files.
- Keep dependencies scoped to the project that uses them.
- Put reusable code in importable modules and keep scripts focused on command line setup.
- Preserve the research archives and vendored libraries unless intentionally migrating them.
- Add comments to explain domain assumptions and non-obvious algorithms, rather than restating each line.
