# Import private libs
import src.configPETRecon as config
import src.utilsPETRecon as utils

# Import public libs
import pdb
import torch
import traceback
from pathlib import Path

import monai

class HecktorPETDataset(torch.utils.data.Dataset):

    def __init__(self, data_paths):

        self.data_paths = data_paths
        
    def __len__(self):

        return len(self.data_paths) 

    def __getitem__(self, index):
        
        # Step 1 - Load the data
        ptPath  = self.data_paths[index]
        patientName = Path(ptPath).parts[-1].replace(config.EXT_NII_GZ, "")
        
        # Step 2 - Load and preprocess data
        ptImage = utils.loadAndPreprocessPET(ptPath)

        # Step 3 - Convert to tensor
        ptImage = torch.tensor(ptImage, dtype=torch.float32).unsqueeze(0) # [1, h,w,depth]

        return ptImage, patientName


class HecktorPET_LabelDataset(torch.utils.data.Dataset):

    def __init__(self, data_paths, label_paths):

        self.data_paths = data_paths
        self.label_paths = label_paths
        
    def __len__(self):

        return len(self.data_paths) 

    def __getitem__(self, index):
        
        # Step 1 - Load the data
        try:
            ptPath  = self.data_paths[index]
            labelPath = self.label_paths[index]
            patientName = Path(ptPath).parts[-1].replace(config.EXT_NII_GZ, "")
            
            # Step 2 - Load and preprocess data
            ptImage = utils.loadAndPreprocessPET(ptPath)
            #print("ptImage.shape",ptImage.shape)
            #print("ptImage.max(), ptImage.min()",ptImage.max(), ptImage.min())
            labelImage = utils.loadAndPreprocessLabels(labelPath)
            

            # Step 3 - Convert to tensor
            ptImage = torch.tensor(ptImage, dtype=torch.float32).unsqueeze(0) # [1, h,w,depth]
            labelImage = torch.tensor(labelImage, dtype=torch.float32).unsqueeze(0) # [1, h,w,depth]
        
        except:
            traceback.print_exc()
            pdb.set_trace()


        return ptImage, patientName , labelImage


if __name__ == "__main__":

    DIR_THIS = Path(__file__).resolve().parent.absolute() # ../PETReconstruction/src/
    DIR_MAIN = DIR_THIS.parent  
    DIR_DATA = DIR_MAIN.parent.parent.joinpath('_data', 'hecktor2022', 'processed-croppedv3-1_5', 'pet')
    DIR_LABEL= DIR_MAIN.parent.parent.joinpath('_data', 'hecktor2022', 'processed-croppedv3-1_5', 'labels')

    DATASET_PET_BOOL = False
    DATASET_PET_LABEL_BOOL = False
    
    data_paths = []
    label_paths = []
    if 1:
        data_paths = [f for f in list(DIR_DATA.glob("*.nii.gz")) ]
        
    if len(data_paths) == 0:
        print ("No data found in the directory: ", DIR_DATA)
        exit(0) 

    if 0:
        dataset = HecktorPETDataset(data_paths=data_paths)
    elif 1:
        if 1:
            label_paths = [f for f in list(DIR_LABEL.glob("*.nii.gz")) ]
        
        if len(label_paths) == 0:
            print ("No data found in the directory: ", DIR_LABEL)
            exit(0)

        dataset = HecktorPET_LabelDataset(data_paths=data_paths ,label_paths=label_paths)
        pdb.set_trace()
        

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True
                                             , num_workers=4, prefetch_factor=2, pin_memory=True, persistent_workers=True
                                            )
    
    for i, batch in enumerate(dataloader):
        print (i, batch.shape)
        if i > 10:
            break