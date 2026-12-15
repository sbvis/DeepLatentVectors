# Autoencoder for PET Reconstruction

Research code for PET volume reconstruction and segmentation using MONAI/PyTorch models. The scripts use Hecktor data and write checkpoints, logs, and experiment outputs to local directories.

# Installation
1. Create a Conda environment
    - ```
      conda create -n pet-reconstruction python=3.9
      conda activate pet-reconstruction
      cd DeepLatentVectors/src/PETReconstruction
      ```
2. Install torch 
    - For v1.12.1
        - `conda install pytorch==1.12.1 torchvision==0.13.1 cudatoolkit=11.6 -c pytorch -c conda-forge`
    - For v2.2.1
        - `conda install pytorch==2.2.1 torchvision==0.17.1 pytorch-cuda=12.1 -c pytorch -c nvidia`
3. Install dependencies
    - `pip install -r requirements.txt`

# To run
1. Place preprocessed PET volumes and matching labels in the paths configured near the bottom of `src/trainer2.py`. The repository does not include `dataloader.py`; `trainer2.py` builds its dataset loader from those folders.
2. Run the reconstruction training script from this directory:
    - ```
      python src/trainer2.py
      ```

For segmentation, inspect the configuration in `src/trainerSegmentation.py` and run `python src/trainerSegmentation.py`. Both scripts use hard-coded experiment settings and data paths; edit those for the local dataset before starting a run.

Results:
https://wandb.ai/deeplatentvectors/DeepLatentVectors?workspace=user-bsoumyadeep
