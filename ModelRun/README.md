>conda create --name hecktor2022 python=3.9
conda activate hecktor2022

pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install nvitop


print(' - cuda', torch.cuda.current_device(), torch.cuda.device_count(), torch.cuda.get_device_name(0))
python -c "import torch; print (' - sum:', torch.rand((100,100,100)).cuda().sum())"

pip install monai==1.2.0 tqdm matplotlib scikit-learn
pip install timm==0.4.12
conda install cryptacular
git clone https://github.com/NVIDIA/apex
cd apex
python setup.py install
pip install einops
pip install tensorboardX
conda install -n hecktor2022 ipykernel --update-deps --force-reinstall

Download and test tis [notebook](https://github.com/Project-MONAI/tutorials/blob/c7eb750419a9a68ad412e5a047d84655ff90ab9d/2d_classification/mednist_tutorial.ipynb)