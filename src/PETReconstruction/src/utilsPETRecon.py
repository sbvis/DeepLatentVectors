# Import private libaries
import src.configPETRecon as config
import src.MonaiCodes.myUNet
import src.MonaiCodes.unet as AutoEncoder
import src.MonaiLossFunctions.perceptual as perceptualloss

#import MonaiLossFunctions as monaiLoss
# Import public libraries
import pdb
import wandb
import torch
import monai
import traceback
import numpy as np
import torchsummary
import monai.losses
import monai.networks
import nibabel as nib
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
        if modelName == config.KEY_AUTOENCODER_V1:
            model = AutoEncoder.UnetModified_AutoEncoder(in_channels=1, out_channels=1, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2])
                
        elif modelName == config.KEY_UNET_V1:
            model = monai.networks.nets.UNet(in_channels=1, out_channels=1, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2]) # params = 2M
        
        elif modelName == config.KEY_MYAUTOENCODER_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(inChannel=1, outChannel=1, channels=channels, useSkipConnections=False, returnLatent=False, verbose=False)

        elif modelName == config.KEY_UNET_SEG_V1:
            model = monai.networks.nets.UNet(in_channels=1, out_channels=3, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2])

        elif modelName == config.KEY_MYUNET_SEG_V1:
            channels = [16, 32, 64, 128, 256]
            model    = src.MonaiCodes.myUNet.UNetAutoEncoder(inChannel=1, outChannel=3, channels=channels, useSkipConnections=True, returnLatent=False, verbose=False)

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

def loadModel(modelName, modelPath):
    
    model = None

    try:
        model = getModel(modelName)
        model.load_state_dict(torch.load(modelPath))
        model = model.to(config.DEVICE)

    except:
        traceback.print_exc()
        pdb.set_trace()
    
    return model

#################################################
#                LOSS FUNCTIONS                 #
#################################################

def getLossFunctions(lossDict):

    criteriaDict = {}

    try:

        lossFunc = None
        for lossStr in lossDict:

            try:
                if lossStr == config.KEY_LOSS_SSIM_3D:
                    windowSize = lossDict[lossStr].get(config.KEY_SSIM_WINDOW, 48)
                    lossFunc = monai.losses.SSIMLoss(spatial_dims=3, win_size=windowSize)
                    
                elif lossStr == config.KEY_LOSS_PERCEPTUAL_TRUE3D:
                    # lossFunc = monai.losses.PerceptualLoss(spatial_dims=3, is_fake_3d=False, network_type=monai.losses.perceptual.PercetualNetworkType.medical_resnet50_23datasets)
                    lossFunc = perceptualloss.PerceptualLoss(spatial_dims=3, is_fake_3d=False, network_type=monai.losses.perceptual.PercetualNetworkType.medicalnet_resnet10_23datasets)
                
                elif lossStr == config.KEY_LOSS_PERCEPTUAL_FAKE3D_RESNET50:
                    lossFunc = perceptualloss.PerceptualLoss(spatial_dims=3, is_fake_3d=True, network_type=monai.losses.perceptual.PercetualNetworkType.resnet50)
                
                elif lossStr == config.KEY_LOSS_PERCEPTUAL_FAKE3D_RADNET_RESNET50:
                    lossFunc = perceptualloss.PerceptualLoss(spatial_dims=3, is_fake_3d=True, network_type=monai.losses.perceptual.PercetualNetworkType.radimagenet_resnet50)

                elif lossStr == config.KEY_LOSS_MSE:
                    lossFunc = torch.nn.MSELoss()

                elif lossStr == config.KEY_LOSS_DICE:
                    lossFunc = monai.losses.DiceLoss(to_onehot_y=True, softmax=True)
                
                elif lossStr == config.KEY_LOSS_DICECE:
                    lossFunc = monai.losses.DiceCELoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)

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

    except:
        traceback.print_exc()
        pdb.set_trace()
    
    return criteriaDict

def getLossValues(lossDict, yGT, yPred):

    lossObj = {}
    lossTotal = 0.0
    try:
        
        for lossStr in lossDict:

            lossFunc   = lossDict[lossStr][config.KEY_FUNCTION]
            lossWeight = lossDict[lossStr].get(config.KEY_WEIGHT, 1.0)

            try:
                if config.KEY_STR_PERCEPTUAL in lossStr:
                    yPredCPU = yPred.cpu()
                    yGTCPU   = yGT.cpu()
                    lossValue         = lossFunc(yPredCPU, yGTCPU)
                else:
                    lossValue         = lossFunc(yPred, yGT)
            except:
                traceback.print_exc()
                pdb.set_trace()
                lossValue = -1
            lossValueWeighted = lossValue * lossWeight

            lossObj[lossStr] = lossValue.item()
            lossTotal        += lossValueWeighted

    except:
        traceback.print_exc()
        pdb.set_trace()
    
    return lossObj, lossTotal

#################################################
#              LOGGER FUNCTIONS                 #
#################################################

def wandbInit(wandbBool, wandbProjectName, expName):

    try:

        if wandbBool:
            print ('')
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
#               IMAGE FUNCTIONS                 #
#################################################

def loadAndPreprocessPET(ptPath):

    ptArray = None

    try:
        
        ptImage = nib.load(ptPath).get_fdata()  # [h,w,depth]
        ptImage[ptImage<0.1]=0.0
        ptArray = getMinMaxNormalizedImage(ptImage) #

    except:
        traceback.print_exc()
        pdb.set_trace()

    return ptArray

def loadAndPreprocessLabel(labelPath):

    labelImage = None

    try:
        
        labelImage = nib.load(labelPath).get_fdata()  # [h,w,depth]

    except:
        traceback.print_exc()
        pdb.set_trace()

    return labelImage

def getMinMaxNormalizedImage(image):
    # Normalize images

    image_min = np.min(image)
    image_max = np.max(image)
    image = (image - image_min) / (image_max - image_min)
    return image

#################################################
#               OTHER FUNCTIONS                 #
#################################################

def save_model(model, model_path):
    torch.save(model.state_dict(), model_path)

# Function to append values to the dictionary of dictionaries
def append_to_dict_of_dict(main_dict, key1, key2, value):
    if key1 not in main_dict:
        main_dict[key1] = {}  
    main_dict[key1][key2] = value  