# Import private libs
import src.configPETRecon as config
import src.utilsPETRecon as utils

# Import public libs
import pdb
import torch
import traceback
from pathlib import Path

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


class HecktorPETLabelDataset(torch.utils.data.Dataset):

    def __init__(self, data_paths, label_paths):

        self.data_paths = data_paths
        self.label_paths = label_paths
        
    def __len__(self):

        return len(self.data_paths)

    def __getitem__(self, index):
        
        # Step 1 - Load the data
        ptPath      = self.data_paths[index]
        labelPath   = self.label_paths[index]
        patientName = Path(ptPath).parts[-1].replace(config.EXT_NII_GZ, "")
        
        # Step 2 - Load and preprocess data
        ptArray    = utils.loadAndPreprocessPET(ptPath)
        labelArray = utils.loadAndPreprocessLabel(labelPath)
        #pdb.set_trace() 

        # Step 3 - Convert to tensor
        ptTensor    = torch.tensor(ptArray, dtype=torch.float32).unsqueeze(0) # [1, h,w,depth]
        labelTensor = torch.tensor(labelArray, dtype=torch.float32).unsqueeze(0) # [1, h,w,depth]

        return ptTensor, patientName, labelTensor


if __name__ == "__main__":

    try:
        # Step 0 - Init
        # Step 0.1 - Set the directory paths
        DIR_THIS = Path(__file__).resolve().parent.absolute() # ../PETReconstruction/src/
        DIR_MAIN = DIR_THIS.parent  
        DIR_SCANS  = DIR_MAIN.parent.parent.joinpath('_data', 'hecktor2022', 'processed-croppedv3-1_5', 'pet')
        DIR_LABELS = DIR_MAIN.parent.parent.joinpath('_data', 'hecktor2022', 'processed-croppedv3-1_5','labels')

        # Step 0.2 - Get data paths
        pathScans, pathLabels = utils.getPaths(dirScans=DIR_SCANS, dirLabels=DIR_LABELS) 

        # Step 1 - Make PET only dataloader
        if 0:
            dataset = HecktorPETDataset(data_paths=pathScans)
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True
                                                        , num_workers=4, prefetch_factor=2, pin_memory=True, persistent_workers=True
                                                    )

            # Step 1.2 - Iterate over the dataloader
            for i, batch in enumerate(dataloader):
                # print (i, batch.shape)
                if i > 10:
                    break
        
        # Step 2 - Make PET and Label dataloader
        if 1:
            dataset = HecktorPETLabelDataset(data_paths=pathScans, label_paths=pathLabels)
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True
                                                        , num_workers=4, prefetch_factor=2, pin_memory=True, persistent_workers=True
                                                    )

            # Step 2.2 - Iterate over the dataloader
            for i, batch in enumerate(dataloader):
                # print (i, batch.shape)
                if i > 10:
                    break
    
    except:
        traceback.print_exc()
        pdb.set_trace()