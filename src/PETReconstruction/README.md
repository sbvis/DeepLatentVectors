# AutoEncoder for PET Reconstruction
_TBD for project description_

# Installation
1. Make conda environment
    - ```
      conda create -n pet-reconstruction python=3.9
      conda activate pet-reconstruction
      git clone git@github.com:sbvis/DeepLatentVectors.git
      cd DeepLatentVectors
      git checkout main
      conda develop . # adds the current directory to the conda environment path
      conda develop src/PETReconstruction # adds the PETReconstruction directory to the conda environment path
      conda deactivate pet-reconstruction
      conda activate pet-reconstruction # to enforce the conda develop command
      ```
2. Install torch 
    - For v1.12.1
        - `conda install pytorch==1.12.1 torchvision==0.13.1 cudatoolkit=11.6 -c pytorch -c conda-forge`
    - For v2.2.1
        - `conda install pytorch==2.2.1 torchvision==0.17.1 pytorch-cuda=12.1 -c pytorch -c nvidia`
3. Install other dependencies
    - `pip install monai==1.3.0 nibabel wandb matplotlib tqdm torchsummary onnx`
    - For perceptiual loss: `pip install lpips`

# To run
1. Run the following command for dataloader
    - Download the data from [here](https://google.com) and place it in the `_data/hecktor2022/` directory
    - ```
      cd src/PETReconstruction
      python src/dataloader.py
      ```
2. Run the following command to train the model
    - ```
      cd src/PETReconstruction
      python src/trainer2.py
      ```

Results:
https://wandb.ai/deeplatentvectors/DeepLatentVectors?workspace=user-bsoumyadeep
