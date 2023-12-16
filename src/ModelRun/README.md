
# Installation

1. Make conda env
    ```
    conda create --name hecktor2022 python=3.9
    conda activate hecktor2022
    ```

2. Install pytorch
    ```
    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    pip install nvitop
    pip install einops

    print(' - cuda', torch.cuda.current_device(), torch.cuda.device_count(), torch.cuda.get_device_name(0))
    python -c "import torch; print (' - sum:', torch.rand((100,100,100)).cuda().sum())"
    ```

3.1 Install other libs
    ```
    pip install monai==1.2.0 tqdm matplotlib scikit-learn pandas SimpleITK tqdm
    pip install timm==0.4.12
    ```

3.2 Install apex (_for mixed precision training_)
    - alternatively, you could comment it out
    ```
    git clone https://github.com/NVIDIA/apex
    cd apex
    python setup.py install
    ```

3.3 Dunno
    ```
    conda install cryptacular
    pip install tensorboardX
    ```

4. Test this [notebook](https://github.com/Project-MONAI/tutorials/blob/c7eb750419a9a68ad412e5a047d84655ff90ab9d/2d_classification/mednist_tutorial.ipynb)
    ```
    conda install -n hecktor2022 ipykernel --update-deps --force-reinstall
    ```

# Notes
1. To get latent vectors for your 3D medical scan
    - `python models/simmim_me.py` (_NOTE: SimMIM stands for Simple Framework for Masked Image Modeling_)
        - SimMIM masks input tokens, while this work (i.e. [_Disruptive AutoEncoders (DAE)_](https://github.com/Project-MONAI/research-contributions/tree/2449b45dabd859afa21a4dbba8f8f583f40c7920/DAE/Pretrain_full_contrast)) masks activation maps in the middle of the network
            - that essentially means some kind of dropout.
        - Set the `pretrained_weights_path=Path('../ckpt_best.pth')` from the above DAE link
        - Params
            <details>
            
                For the weights above, the params are:
                    - model_type=swin_skip
                    - img_size=96
                    - embed_dim=48
                    - feature_size=48
                
                That gives us
                    - encoder = SwinTransformerSkipForSimMIM
                    - decoder = SimMIMSkip
                
                We then get a output feature size of 20736
            
            </details>


# Hecktor Dataset
    - This dataset has 437 patients with 3D CT and PET scans

## Sample Image
<img src='./assets/sample-hecktor-with-pet-poisoning.jpeg'></a>

    - Red=GTVp, Blue=GTVn
    - 1st column=CT, 2ns column=PET, 3rd column=Poisoned CT, 4th column=difference in 3rd and 1st column

## Reconstruction Quality
<img src='./assets/sample-hecktor-with-reconstruction.jpeg'></a>

    - Row 1: CT and reconstruction
    - Row 2: Poisoned CT and reconstruction