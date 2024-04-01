# Import private libaries
import src.configPETRecon as config

# Import public libraries
import pdb
import wandb
import torch
import monai
import traceback
import numpy as np
import torchsummary
from pathlib import Path

#################################################
#               MODEL FUNCTIONS                 #
#################################################

def saveModel(epoch, model, epochPath):

    try:
        
        # Step 0 - Create the directory
        Path(epochPath).mkdir(parents=True, exist_ok=True)
        
        # Step 1 - Save model weights
        pathModelWeights = epochPath / config.KEY_EPOCH_MODEL_STR.format(epoch)
        torch.save(model.state_dict(), pathModelWeights)

    except:
        traceback.print_exc()
        pdb.set_trace()

def getModel(modelName):

    model = None

    try:

        # Step 1 - Get neural arch
        if modelName == config.KEY_UNET_V1:
            model = monai.networks.nets.UNet(in_channels=1, out_channels=1, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2]) # params = 2M
        
        # Step 2 - Move to device
        model = model.to(config.DEVICE)
        
        # Step 99 - Print model summary
        if 0:
            print (torchsummary.summary(model, (1, 96, 96, 96)))
            pdb.set_trace()

    except:
        traceback.print_exc()
        pdb.set_trace()
    
    return model

#################################################
#                LOSS FUNCTIONS                 #
#################################################

def getLosses(lossDict):

    criteriaDict = {}
    try:

        lossFunc = None
        for lossStr in lossDict:
            if lossStr == config.KEY_LOSS_SSIM:
                lossFunc = monai.losses.SSIMLoss(spatial_dims=3, win_size=48)
                
            elif lossStr == config.KEY_LOSS_PERCEPTUAL:
                lossFunc = monai.losses.PerceptualLoss()

            elif lossStr == config.KEY_LOSS_MSE:
                lossFunc = torch.nn.MSELoss()

            else:
                print (f"Loss function not found: {lossStr}")
                pdb.set_trace()
                continue
            
            criteriaDict[lossStr] = {}
            criteriaDict[lossStr][config.KEY_FUNCTION] = lossFunc
            if config.KEY_WEIGHT in lossDict[lossStr]:
                criteriaDict[lossStr][config.KEY_WEIGHT] = lossDict[lossStr][config.KEY_WEIGHT]

    except:
        traceback.print_exc()
        pdb.set_trace()
    
    return criteriaDict

#################################################
#              LOGGER FUNCTIONS                 #
#################################################

def wandbInit(wandbBool, wandbProjectName, expName):

    try:

        if wandbBool:
            expNameWandb = f"{config.TIMESTAMP}__{expName}"
            wandb.init(project=wandbProjectName, name=expNameWandb)
    except:
        traceback.print_exc()
        pdb.set_trace()

def wandbLog(key, value, epoch):

    try:

        if wandb.run is not None:
            wandb.log({key: value}, step=epoch)

    except:
        traceback.print_exc()
        pdb.set_trace()

#################################################
#               OTHER FUNCTIONS                 #
#################################################

def save_model(model, model_path):
    torch.save(model.state_dict(), model_path)

def get_minmax_normalized_image(image):
    # Normalize images

    image_min = np.min(image)
    image_max = np.max(image)
    image = (image - image_min) / (image_max - image_min)
    return image

# Function to append values to the dictionary of dictionaries
def append_to_dict_of_dict(main_dict, key1, key2, value):
    if key1 not in main_dict:
        main_dict[key1] = {}  
    main_dict[key1][key2] = value  