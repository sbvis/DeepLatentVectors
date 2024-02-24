# Import private libs
import src.utils as utils

# Import public libs
import torch
import numpy as np
import nibabel as nib
from pathlib import Path

class HecktorPETDataset(torch.utils.data.Dataset):

    def __init__(self, data_paths):

        self.data_paths = data_paths
        
    def __len__(self):

        return len(self.data_paths) 

    def __getitem__(self, index):
        
        # Step 1 - Load the data
        pt_path = self.data_paths[index]
        pt_image = nib.load(pt_path).get_fdata()  # [h,w,depth]
        self.patient_name = Path(pt_path).parts[-1]
        pt_image[pt_image<0.1]=0.0
        # Normalize images
        pt_image = utils.get_minmax_normalized_image(pt_image) #

        # Convert to tensor
        # pt_image = torch.tensor(pt_image, dtype=torch.float32).unsqueeze(-1) # [h,w,depth,1] [TODO]
        pt_image = torch.tensor(pt_image, dtype=torch.float32).unsqueeze(0) # [1, h,w,depth]

        return pt_image

if __name__ == "__main__":

    DIR_THIS = Path(__file__).resolve().parent.absolute()
    DIR_MAIN = DIR_THIS.parent  
    DIR_DATA = DIR_MAIN.parent.parent / "_data/hecktor2022/processed-croppedv3-1_5/pet"
    
    data_paths = []
    if 1:
        data_paths = [f for f in list(DIR_DATA.glob("*.nii.gz")) ]
        
    if len(data_paths) == 0:
        print ("No data found in the directory: ", DIR_DATA)
        exit(0) 

    dataset = HecktorPETDataset(data_paths=data_paths)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True
                                             , num_workers=4, prefetch_factor=2, pin_memory=True, persistent_workers=True
                                            )
    
    for i, batch in enumerate(dataloader):
        print (i, batch.shape)
        if i > 10:
            break