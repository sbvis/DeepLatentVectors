# Import private libaries
import src.configPETRecon as config
import src.MonaiCodes.myUNet
import src.MonaiCodes.myZSKIPAENet
import src.MonaiCodes.unet as AutoEncoder
import src.MonaiLossFunctions.perceptual as perceptualloss

# import MonaiLossFunctions as monaiLoss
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
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import ast
import matplotlib.pyplot as plt
import json
import tqdm
from sklearn.cluster import KMeans
from matplotlib.colors import ListedColormap


#################################################
#               MODEL FUNCTIONS                 #
#################################################


def saveModel(epoch, epochPath, model, optimizer=None, lr=None):

    try:
        # Step 0 - Create the directory
        Path(epochPath).mkdir(parents=True, exist_ok=True)
        pathModelWeights = epochPath / config.KEY_EPOCH_MODEL_STR.format(epoch)

        # Step 2 - Create a save dict
        torchSaveDict = {config.KEY_MODEL_STATE_DICT: model.state_dict(), config.KEY_EPOCH: epoch}
        if optimizer is not None:
            torchSaveDict[config.KEY_OPTIMIZER_STATE_DICT] = optimizer.state_dict()
        if lr is not None:
            torchSaveDict[config.KEY_LR] = lr

        # Step 3 - Save the model
        torch.save(torchSaveDict, pathModelWeights)  # torch.save(model.state_dict(), pathModelWeights)

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


def getModel(modelName):

    model = None

    try:
        # Step 1 - Get neural arch

        ###################### RECONSTRUCTION MODELS ######################
        if modelName == config.KEY_AUTOENCODER_V1:
            model = AutoEncoder.UnetModified_AutoEncoder(
                in_channels=1, out_channels=1, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2]
            )

        elif modelName == config.KEY_UNET_V1:
            model = monai.networks.nets.UNet(
                in_channels=1, out_channels=1, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2]
            )  # params = 2M

        elif modelName == config.KEY_MYAUTOENCODER_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(
                inChannel=1,
                outChannel=1,
                channels=channels,
                useSkipConnections=False,
                returnLatent=False,
                verbose=False,
            )

        elif modelName == config.KEY_MYAUTOENCODER_V2:
            channels = [4, 8, 16, 32, 64]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(
                inChannel=1,
                outChannel=1,
                channels=channels,
                useSkipConnections=False,
                returnLatent=False,
                verbose=False,
            )

        elif modelName == config.KEY_MYVARAUTOENCODER_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(
                inChannel=1,
                outChannel=1,
                channels=channels,
                useSkipConnections=False,
                returnLatent=False,
                variationalLatent=True,
                verbose=False,
            )

        elif modelName == config.KEY_MYVARAUTOENCODER_V2:
            channels = [4, 8, 16, 32, 64]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(
                inChannel=1,
                outChannel=1,
                channels=channels,
                useSkipConnections=False,
                returnLatent=False,
                variationalLatent=True,
                verbose=False,
            )

        # skip-VAE (single-channel input)
        elif modelName == config.KEY_MYZVARAUTOENCODER_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myZSKIPAENet.MyAutoEncoder(
                inChannel=1,
                outChannel=1,
                channels=channels,
                useSkipConnections=False,
                returnLatent=False,
                variationalLatent=True,
                useZSkip=True,
                verbose=False,
            )

        # skip-VAE (2-channel input)
        elif modelName == config.KEY_MYZVARAUTOENCODER_V2:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myZSKIPAENet.MyAutoEncoder(
                inChannel=2,
                outChannel=1,
                channels=channels,
                useSkipConnections=False,
                returnLatent=False,
                variationalLatent=True,
                useZSkip=True,
                verbose=False,
            )

        ###################### SEGMENTATION MODELS ######################
        elif modelName == config.KEY_UNET_SEG_V1:
            model = monai.networks.nets.UNet(
                in_channels=1, out_channels=3, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2]
            )

        elif modelName == config.KEY_MYUNET_SEG_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(
                inChannel=1, outChannel=3, channels=channels, useSkipConnections=True, returnLatent=False, verbose=False
            )

        elif modelName == config.KEY_MYAUTOENCODER_SEG_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(
                inChannel=1,
                outChannel=3,
                channels=channels,
                useSkipConnections=False,
                returnLatent=False,
                verbose=False,
            )

        elif modelName == config.KEY_MYVARAUTOENCODER_SEG_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(
                inChannel=1,
                outChannel=3,
                channels=channels,
                useSkipConnections=False,
                returnLatent=False,
                variationalLatent=True,
                verbose=False,
            )

        elif modelName == config.KEY_MYZVARAUTOENCODER_SEG_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myZSKIPAENet.MyAutoEncoder(
                inChannel=1,
                outChannel=3,
                channels=channels,
                useSkipConnections=False,
                returnLatent=False,
                variationalLatent=False,
                verbose=False,
                useZSkip=False,
            )

        # Step 2 - Move to device
        model = model.to(config.DEVICE)

        # Step 99 - Print model summary
        if 0:
            print(torchsummary.summary(model, (1, 96, 96, 96)))
            pdb.set_trace()

    except Exception:
        traceback.print_exc()
        pdb.set_trace()

    return model


def loadModel(modelPath, modelName=None, model=None, optimizer=None):

    loadedModel = None

    try:
        # Step 1 - Get model
        if model is None and modelName is not None:
            model = getModel(modelName)

        # Step 2 - Load the model
        checkpoint = None
        if model is not None:
            # Step 2.1 - Get checkpoint
            checkpoint = torch.load(modelPath)

            if config.KEY_MODEL_STATE_DICT in checkpoint:
                model.load_state_dict(checkpoint[config.KEY_MODEL_STATE_DICT])
            else:
                model.load_state_dict(checkpoint)

            # Step 2.2 - Move to device
            loadedModel = model.to(config.DEVICE)

        if optimizer is not None and checkpoint is not None and config.KEY_OPTIMIZER_STATE_DICT in checkpoint:
            optimizer.load_state_dict(torch.load(modelPath)[config.KEY_OPTIMIZER_STATE_DICT])

    except Exception:
        traceback.print_exc()
        pdb.set_trace()

    if optimizer is not None:
        return loadedModel, optimizer
    else:
        return loadedModel


def saveModelAsOnnx(model, modelPath, inputTensor, verbose=False):
    """
    NOTE: Untested function
    """

    try:
        # Step 1 - Set model to eval
        model.eval()

        # Step 2 - Set input tensor
        inputTensor = inputTensor.to(config.DEVICE)
        if verbose:
            print(f" - [utils->saveModelAsOnnx()] inputTensor.shape: {inputTensor.shape}")

        # Step 3 - Export the model
        import onnx

        torch.onnx.export(model, inputTensor, modelPath, verbose=verbose)
        onnx.save(onnx.shape_inference.infer_shapes(onnx.load("myUnet.onnx")), "myUnet.onnx")

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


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
                    lossFunc = perceptualloss.PerceptualLoss(
                        spatial_dims=3,
                        is_fake_3d=False,
                        network_type=monai.losses.perceptual.PercetualNetworkType.medicalnet_resnet10_23datasets,
                    )

                elif lossStr == config.KEY_LOSS_PERCEPTUAL_FAKE3D_RESNET50:
                    lossFunc = perceptualloss.PerceptualLoss(
                        spatial_dims=3,
                        is_fake_3d=True,
                        network_type=monai.losses.perceptual.PercetualNetworkType.resnet50,
                    )

                elif lossStr == config.KEY_LOSS_PERCEPTUAL_FAKE3D_RADNET_RESNET50:
                    lossFunc = perceptualloss.PerceptualLoss(
                        spatial_dims=3,
                        is_fake_3d=True,
                        network_type=monai.losses.perceptual.PercetualNetworkType.radimagenet_resnet50,
                    )

                elif lossStr == config.KEY_LOSS_MSE:
                    lossFunc = torch.nn.MSELoss()

                elif lossStr == config.KEY_LOSS_DICE:
                    lossFunc = monai.losses.DiceLoss(to_onehot_y=True, softmax=True)

                elif lossStr == config.KEY_LOSS_DICECE:
                    # lossFunc = monai.losses.DiceCELoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)
                    print(" - [utils->getLossFunctions()] Using DiceCELoss with include_background=False")
                    lossFunc = monai.losses.DiceCELoss(
                        include_background=False, to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0
                    )

                elif lossStr == config.KEY_LOSS_KLDIV:
                    lossFunc = getKLDivergenceForVarAE

                else:
                    print(f"Loss function not found: {lossStr}")
                    pdb.set_trace()
                    continue

                criteriaDict[lossStr] = {}
                criteriaDict[lossStr][config.KEY_FUNCTION] = lossFunc
                if config.KEY_WEIGHT in lossDict[lossStr]:
                    criteriaDict[lossStr][config.KEY_WEIGHT] = lossDict[lossStr][config.KEY_WEIGHT]

            except Exception:
                traceback.print_exc()
                pdb.set_trace()

    except Exception:
        traceback.print_exc()
        pdb.set_trace()

    return criteriaDict


def getLossValues(lossDict, yGT, yPred, latentMean=None, latentLogVar=None):

    lossObj = {}
    lossTotal = 0.0
    try:
        for lossStr in lossDict:
            lossFunc = lossDict[lossStr][config.KEY_FUNCTION]
            lossWeight = lossDict[lossStr].get(config.KEY_WEIGHT, 1.0)

            try:
                if config.KEY_STR_PERCEPTUAL in lossStr:
                    yPredCPU = yPred.cpu()
                    yGTCPU = yGT.cpu()
                    lossValue = lossFunc(yPredCPU, yGTCPU)
                elif lossStr == config.KEY_LOSS_KLDIV:
                    lossValue = lossFunc(latentMean, latentLogVar)
                elif lossStr == config.KEY_LOSS_DICE:
                    pdb.set_trace()
                    if yGT.shape[1] == 1 and yPred.shape[1] == 1:  # shape = [B,1,H,W,D] --> [B,3,H,W,D]
                        yGTOneHot = torch.nn.functional.one_hot(yGT.long(), num_classes=3).permute(0, 4, 1, 2, 3)
                        yPredOneHot = torch.nn.functional.one_hot(yPred.long(), num_classes=3).permute(
                            0, 4, 1, 2, 3
                        )  # yPred < 0.5 = 0, 0.5 < yPred < 1.5 = 1, yPred > 1.5 = 2
                        lossValue = lossFunc(yPredOneHot, yGTOneHot)
                    else:
                        lossValue = lossFunc(yPred, yGT)
                else:
                    lossValue = lossFunc(yPred, yGT)
            except Exception:
                traceback.print_exc()
                pdb.set_trace()
                lossValue = -1

            lossValueWeighted = lossValue * lossWeight
            lossTotal += lossValueWeighted
            lossObj[lossStr] = lossValue.item()

    except Exception:
        traceback.print_exc()
        pdb.set_trace()

    return lossObj, lossTotal


def getKLDivergenceForVarAE(mu, logvar):
    """
    Compute the KL Divergence for a Variational AutoEncoder
    - Ref1: https://chrisorm.github.io/VAE-pyt.html
    """

    try:
        # Step 1 - Compute the KLDivergence
        if 1:
            KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())  # torch.Tensor([89]).exp() = inf
        elif 0:
            KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())  # torch.Tensor([89]).exp() = inf
            KLD /= 252  # datasetLen/batchSize = 504/2 = 252
        return KLD

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


#################################################
#              LOGGER FUNCTIONS                 #
#################################################


def wandbInit(wandbBool, wandbProjectName, expName):

    try:
        if wandbBool:
            print("")
            expNameWandb = f"{config.TIMESTAMP}__{expName}"
            wandb.init(project=wandbProjectName, name=expNameWandb)
    except Exception:
        traceback.print_exc()
        pdb.set_trace()


def wandbLog(key, value, epoch):

    try:
        if wandb.run is not None:
            wandb.log({key: value}, step=epoch)

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


#################################################
#               IMAGE FUNCTIONS                 #
#################################################


def get_image(imageType, ptLabel, ptImage, config):
    if len(imageType) == 0:
        pdb.set_trace()
        return None
    else:
        image = None
        if len(imageType) == 1:
            if imageType[0] == config.TYPE_LABEL:
                image = ptLabel
            elif imageType[0] == config.TYPE_PET:
                image = ptImage
            else:
                pdb.set_trace()
                return None
        elif len(imageType) == 2:
            if (imageType[0] == config.TYPE_PET or imageType[0] == config.TYPE_LABEL) and (
                imageType[1] == config.TYPE_PET or imageType[1] == config.TYPE_LABEL
            ):
                image = torch.cat((ptImage, ptLabel), dim=1)
            else:
                pdb.set_trace()
                return None

        if image is None:
            print("Error: image in get_image is None")
            return None
        else:
            return image


def loadAndPreprocessPET(ptPath):

    ptArray = None

    try:
        ptImage = nib.load(ptPath).get_fdata()  # [h,w,depth]
        ptImage[ptImage < 0.1] = 0.0
        ptArray = getMinMaxNormalizedImage(ptImage)  #

    except Exception:
        traceback.print_exc()
        pdb.set_trace()

    return ptArray


def loadAndPreprocessLabel(labelPath):

    labelImage = None

    try:
        labelImage = nib.load(labelPath).get_fdata()  # [h,w,depth]

    except Exception:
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
#            DATALOADER FUNCTIONS               #
#################################################


def getPaths(dirScans=None, dirLabels=None):

    pathsScans, pathLabels = [], []

    try:
        if dirScans is not None:
            pathsScans = list(Path(dirScans).rglob(f"*{config.EXT_NII_GZ}"))
            pathsScans.sort()

        if dirLabels is not None:
            pathLabels = list(Path(dirLabels).rglob(f"*{config.EXT_NII_GZ}"))
            pathLabels.sort()

        if dirScans is not None and dirLabels is not None:
            return pathsScans, pathLabels
        elif dirScans is not None and dirLabels is None:
            return pathsScans
        elif dirScans is None and dirLabels is not None:
            return pathLabels

    except Exception:
        traceback.print_exc()


#################################################
#               OTHER FUNCTIONS                 #
#################################################


def saveSegOutputToDisk(patientNames, ptTensor, labelTensorGT, labelTensorPred, savePath, metricsFuncs):
    """
    Params
    ------
    patientName : str, Patient name(s)
    ptTensor : tensor, PET image tensor, [B,C=1,H,W,D]
    labelTensorGT : tensor, Ground truth label tensor, [B,C=1,H,W,D], contains 1s and 0s
    labelTensorPred : tensor, Predicted label tensor, [B,C=3,H,W,D], contains logits
    epoch : int, Epoch number
    savePath : str, Path to save the images
    metaObj : dict, Contains the metadata information
    """
    try:
        # Step 1 - Create the directory
        Path(savePath).mkdir(parents=True, exist_ok=True)

        # Step 2 - Get the numpy arrays
        ptArray = ptTensor.cpu().detach().numpy()[:, 0]  # [B,1,H,W,D] --> [B,H,W,D]
        labelArrayGT = labelTensorGT.cpu().detach().numpy()[:, 0]  # [B,1,H,W,D] --> [B,H,W,D]
        labelArrayPredLogits = labelTensorPred
        labelArrayPredSoftmax = torch.nn.Softmax(dim=1)(labelArrayPredLogits)
        labelArrayPred = (
            torch.argmax(labelArrayPredSoftmax, dim=1, keepdim=True).cpu().detach().numpy()[:, 0]
        )  # [B,H,W,D]

        # Step 3 - Save the images
        for idx in range(ptArray.shape[0]):
            # Step 3.0 - Get patient metrics
            labelArrayPredLogitsTmp = torch.unsqueeze(labelArrayPredLogits[idx], 0).cuda()
            labelArrayGTTmp = torch.Tensor(np.expand_dims(np.expand_dims(labelArrayGT[idx], 0), 0)).cuda()
            metricsVals, _ = getLossValues(metricsFuncs, labelArrayGTTmp, labelArrayPredLogitsTmp)
            print(f" - [saveSegOutputToDisk()] Patient: {patientNames[idx]} - Metrics: {metricsVals}")

            # Step 3.2 - Start saving the images
            patientName = patientNames[idx]
            ptImage = ptArray[idx]
            labelGT = labelArrayGT[idx]
            labelPred = labelArrayPred[idx]

            # Step 3.2.1 - Save the PET image
            nib.save(nib.Nifti1Image(ptImage, np.eye(4)), savePath / f"{patientName}_PET.nii.gz")

            # Step 3.2.2 - Save the Ground truth label
            nib.save(nib.Nifti1Image(labelGT, np.eye(4)), savePath / f"{patientName}_LabelGT.nii.gz")

            # Step 3.2.3 - Save the Predicted label
            nib.save(
                nib.Nifti1Image(labelPred.astype(np.int32), np.eye(4)), savePath / f"{patientName}_LabelPred.nii.gz"
            )

            pdb.set_trace()

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


def save_model(model, model_path):
    torch.save(model.state_dict(), model_path)


# Function to append values to the dictionary of dictionaries
def append_to_dict_of_dict(main_dict, key1, key2, value):
    if key1 not in main_dict:
        main_dict[key1] = {}
    main_dict[key1][key2] = value


#################################################
#                    TSNE                       #
#################################################


def performDimReduction(
    expName,
    epoch,
    pathAnalyticsCSV,
    clusteringFilePath,
    inputFilePath,
    outputFilePath,
    tsnePerplexity=20,
    tsneIterations=1000,
    tsneLearningRate=200,
    tsneAngle=0.5,
    tsneEarlyExaggeration=12.0,
    TSNEDimensions=2,
    NumberOFClusters=2,
    PCADimensions=2,
    visualizationFilePath=None,
):
    """
    Params
    -------
    [NOTE: TBD]
    """

    try:
        # Step 0 - Init
        if not pathAnalyticsCSV.exists():
            print(f" - [trainer2.performTSNE()] Path {pathAnalyticsCSV} does not exist.")
            pdb.set_trace()

        if not inputFilePath.exists():
            print(f" - [trainer2.performTSNE()] Path {inputFilePath} does not exist.")
            pdb.set_trace()

        if not outputFilePath.exists():
            print(f" - [trainer2.performTSNE()] Path {outputFilePath} does not exist.")
            pdb.set_trace()

        if not clusteringFilePath.exists():
            print(f" - [trainer2.performTSNE()] Path {clusteringFilePath} does not exist.")
            pdb.set_trace()

        if visualizationFilePath is None:
            visualizationFilePath = outputFilePath / config.FILENAME_LATENT_RECON_CSV
        else:
            visualizationFilePath = Path(visualizationFilePath)

        # Step 1 - Read data
        npzData = np.load(inputFilePath)
        npzDataKeys = list(npzData.keys())
        if len(npzDataKeys):
            # Step 1.1 - Get data
            listPatientIDs = np.array([npzData[config.KEY_COLUMN_PATIENTID]]).T  # [len(patients), 1]
            listPaths = []
            tempPaths = np.array([npzData[config.KEY_COLUMN_PATH]]).T
            for path in tempPaths:
                start_index = path[0].find(r"\_data\hecktor2022")
                if start_index != -1:
                    listPaths.append(path[0][start_index:])

            listPaths = np.array(listPaths)
            listLatents = np.array(npzData[config.KEY_COLUMN_LATENT])  # [len(patients), dim=?]
            print("##########Parameters##########")
            print("TSNE:Perplexity", tsnePerplexity)
            print("TSNE:Iterations", tsneIterations)
            print("TSNE:LearningRate", tsneLearningRate)
            print("TSNE:Angle", tsneAngle)
            print("TSNE:EarlyExaggeration", tsneEarlyExaggeration)
            print("TSNE:Dimensions", TSNEDimensions)
            print("KMeans:NumberOFClusters", NumberOFClusters)
            print("PCA:Dimensions", PCADimensions)
            print("##############################")

            # Step 2.1 - tSNE KMEANS,DBSCAN and PCA
            tsneData = TSNE(
                n_components=TSNEDimensions,
                perplexity=tsnePerplexity,
                n_iter=tsneIterations,
                learning_rate=tsneLearningRate,
                angle=tsneAngle,
                early_exaggeration=tsneEarlyExaggeration,
            ).fit_transform(listLatents)  # [len(patients), 2]
            kmeans = KMeans(n_clusters=NumberOFClusters, n_init=10, random_state=0).fit(listLatents)
            clusterData = kmeans.labels_
            pcaData = PCA(n_components=PCADimensions).fit_transform(listLatents)
            # Increase eps to consider larger neighborhoods for clustering
            # Decrease min_samples to require fewer points in a neighborhood to form a cluster

            # Apply DBSCAN on the normalized data
            # Increase eps to consider larger neighborhoods for clustering
            # Decrease min_samples to require fewer points in a neighborhood to form a cluster
            # dbScanData = DBSCAN(eps=1.0, min_samples=3).fit(listLatents_scaled)

            # Step 2.2 - Make tSNE dataframe (for join later)
            listPaths = listPaths.reshape(-1, 1)
            dfTSNEData = np.concatenate((listPatientIDs, tsneData, listPaths), axis=1)  # [len(patients), 4]
            dfTSNE = pd.DataFrame(
                dfTSNEData,
                columns=[config.KEY_COLUMN_PATIENT, config.KEY_COLUMN_X, config.KEY_COLUMN_Y, config.KEY_COLUMN_PATH],
            )
            dfTSNE[config.KEY_COLUMN_X] = dfTSNE[config.KEY_COLUMN_X].astype(float)
            dfTSNE[config.KEY_COLUMN_Y] = dfTSNE[config.KEY_COLUMN_Y].astype(float)
            dfTSNE["KMEANS"] = clusterData

            # Create a dictionary mapping original labels to new labels
            label_mapping = {i: f"Cluster{i + 1}" for i in range(NumberOFClusters)}

            # Apply the mapping to the 'clusters' column
            dfTSNE["KMEANS"] = dfTSNE["KMEANS"].map(label_mapping)

            # Add 'DBSCAN' column to dfTSNE
            # dfTSNE['DBSCAN'] = dbScanData.labels_
            # mapping to the DBSCAN labels
            # label_mapping = {i: f"Cluster{i+1}" for i in range(NumberOFClusters)}
            # dfTSNE['DBSCAN'] = dfTSNE['DBSCAN'].map(label_mapping)
            # Add 'PCA1' and 'PCA2' columns to dfTSNE
            for i in range(PCADimensions):
                dfTSNE[f"PCA_{i + 1}"] = pcaData[:, i]
            # dfTSNE['PCA_X'] = pcaData[:,0]
            # dfTSNE['PCA_Y'] = pcaData[:,1]

            if Path(pathAnalyticsCSV).exists():
                dfAnalytics = pd.read_csv(pathAnalyticsCSV)
                dfFinal = pd.merge(dfAnalytics, dfTSNE, on=config.KEY_COLUMN_PATIENT, how="inner")
                # before merging convert the column values of the column Labels to json format
                # from {0: 878376, 2: 5244, 1: 1116, 2.1: [4965, 279]} to {"0": 878376, "2": 5244, "1": 1116, "2.1": [4965, 279]}
                dfFinal[config.KEY_COLUMN_LABELS] = dfFinal[config.KEY_COLUMN_LABELS].apply(
                    lambda x: json.dumps(ast.literal_eval(x))
                )
                dfFinal["Mean SUV"] = dfFinal["Mean SUV"].apply(lambda x: json.dumps(ast.literal_eval(x)))
                # change name of CT_Shape to Image_Shape change CT_Spacing to Image_Spacing Change Name of Labels to Tumor Volumes
                dfFinal.rename(
                    columns={"CT_Shape": "Image_Shape", "CT_Spacing": "Image_Spacing", "Labels": "Tumor_Volumes"},
                    inplace=True,
                )
                # change column names Brain Threshold (SUV) to Brain_Threshold_(SUV) and Mean SUV to Mean_SUV
                dfFinal.rename(
                    columns={"Brain Threshold (SUV)": "Brain_Threshold_(SUV)", "Mean SUV": "Mean_SUV"}, inplace=True
                )
                # remove column unnamed:0 if exists
                if "Unnamed: 0" in dfFinal.columns:
                    dfFinal.drop("Unnamed: 0", axis=1, inplace=True)
                # remove the last empty line if present before saving csv
                if dfFinal.iloc[-1].isnull().all() or all(dfFinal.iloc[-1] == ""):
                    dfFinal = dfFinal[:-1]

                # create a original clustering map
                original_cluster_map = {}
                dfOriginalClusteringData = pd.read_csv(clusteringFilePath)
                for index, row in dfOriginalClusteringData.iterrows():
                    original_cluster_map[row["Patient"]] = row["dBScan"]

                # add a column to the final dataframe with the original clustering
                dfFinal["Original_Clustering"] = dfFinal["Patient"].map(original_cluster_map)

                visualizationFileLoc = Path(visualizationFilePath)
                dfFinal.to_csv(visualizationFileLoc / (expName + "latentVect.csv"), index=False)
                dfFinal.to_csv(visualizationFileLoc / ("latentVect.csv"), index=False)
                dfFinal.to_csv(outputFilePath / config.FILENAME_LATENT_RECON_CSV, index=False)

            if 1:
                # Step 2.3 - Plot
                gtvVolumes = [eval(each) for each in dfFinal[config.KEY_COLUMN_TUMOR_VOLUMES].tolist()]
                gtvpVolumes = np.array([int(volumeObj.get(config.KEY_LABEL_GTVP, 1)) for volumeObj in gtvVolumes])
                gtvpEdgeColors = ["red" if volume == 1 else "blue" for volume in gtvpVolumes]
                print(
                    f" - [trainer2.performTSNE()] gtvpVolumes==1: {np.argwhere(gtvpVolumes == 1).shape[0]} / {np.argwhere(gtvpVolumes).shape[0]}"
                )
                gtvnVolumes = np.array([np.sum(volumeObj.get(config.KEY_LABEL_GTVN, [])) for volumeObj in gtvVolumes])
                gtvnVolumes[gtvnVolumes == 0.0] = 1
                gtvnEdgeColors = ["red" if volume == 1 else "blue" for volume in gtvnVolumes]
                print(
                    f" - [trainer2.performTSNE()] gtvnVolumes==1: {np.argwhere(gtvnVolumes == 1).shape[0]} / {np.argwhere(gtvnVolumes).shape[0]}"
                )
                gtvTotalVolumes = gtvpVolumes + gtvnVolumes

                # pdb.set_trace()
                tsneX = dfFinal[config.KEY_COLUMN_X].tolist()
                tsneY = dfFinal[config.KEY_COLUMN_Y].tolist()
                pcaX = dfFinal[config.KEY_COLUMN_PCA_1].tolist()
                pcaY = dfFinal[config.KEY_COLUMN_PCA_2].tolist()
                originalClustering = dfFinal[config.KEY_COLUMN_ORIGINAL_CLUSTERING].tolist()

                idxsNoGTVp = np.argwhere(gtvpVolumes == 1).flatten()
                idxsNoGTVn = np.argwhere(gtvnVolumes == 1).flatten()
                tsneXNoGTVp = [tsneX[idx] for idx in idxsNoGTVp]
                tsneYNoGTVp = [tsneY[idx] for idx in idxsNoGTVp]
                tsneXNoGTVn = [tsneX[idx] for idx in idxsNoGTVn]
                tsneYNoGTVn = [tsneY[idx] for idx in idxsNoGTVn]
                pcaXNoGTVp = [pcaX[idx] for idx in idxsNoGTVp]
                pcaYNoGTVp = [pcaY[idx] for idx in idxsNoGTVp]
                pcaXNoGTVn = [pcaX[idx] for idx in idxsNoGTVn]
                pcaYNoGTVn = [pcaY[idx] for idx in idxsNoGTVn]

                colors = plt.cm.tab20(np.linspace(0, 1, 20))
                cmap = ListedColormap(colors)
                cluster_names = list(set(originalClustering))  # Get unique cluster names
                cluster_ids = [cluster_names.index(name) for name in originalClustering]  # Convert names to IDs

                f, axarr = plt.subplots(2, 4, figsize=(20, 10))
                axarr[0, 0].set_ylabel("TSNE")
                # axarr[0,0].scatter(dfFinal[config.KEY_COLUMN_X].tolist(), dfFinal[config.KEY_COLUMN_Y].tolist())
                axarr[0, 0].scatter(
                    dfFinal[config.KEY_COLUMN_X].tolist(),
                    dfFinal[config.KEY_COLUMN_Y].tolist(),
                    c=cluster_ids,
                    cmap=cmap,
                )
                axarr[0, 0].set_title("Just plain TSNE")

                axarr[0, 1].scatter(
                    dfFinal[config.KEY_COLUMN_X].tolist(),
                    dfFinal[config.KEY_COLUMN_Y].tolist(),
                    s=gtvpVolumes / np.max(gtvpVolumes) * 100,
                    alpha=0.5,
                    edgecolors=gtvpEdgeColors,
                )
                axarr[0, 1].set_title("s=GTVP Volumes")
                axarr[0, 1].scatter(tsneXNoGTVp, tsneYNoGTVp, c="red", s=10)

                axarr[0, 2].scatter(
                    dfFinal[config.KEY_COLUMN_X].tolist(),
                    dfFinal[config.KEY_COLUMN_Y].tolist(),
                    s=gtvnVolumes / np.max(gtvnVolumes) * 100,
                    alpha=0.5,
                    edgecolors=gtvnEdgeColors,
                )
                axarr[0, 2].set_title("s=GTVN Volumes")
                axarr[0, 2].scatter(tsneXNoGTVn, tsneYNoGTVn, c="red", s=10)

                axarr[0, 3].scatter(
                    dfFinal[config.KEY_COLUMN_X].tolist(),
                    dfFinal[config.KEY_COLUMN_Y].tolist(),
                    s=gtvTotalVolumes / np.max(gtvTotalVolumes) * 100,
                    alpha=0.5,
                )
                axarr[0, 3].set_title("s=GTV Total Volumes")

                axarr[1, 0].set_ylabel("PCA")
                # axarr[1,0].scatter(dfFinal[config.KEY_COLUMN_PCA_1].tolist(), dfFinal[config.KEY_COLUMN_PCA_2].tolist())
                axarr[1, 0].scatter(
                    dfFinal[config.KEY_COLUMN_PCA_1].tolist(),
                    dfFinal[config.KEY_COLUMN_PCA_2].tolist(),
                    c=cluster_ids,
                    cmap=cmap,
                )
                axarr[1, 0].set_title("Just plain PCA")

                axarr[1, 1].scatter(
                    dfFinal[config.KEY_COLUMN_PCA_1].tolist(),
                    dfFinal[config.KEY_COLUMN_PCA_2].tolist(),
                    s=gtvpVolumes / np.max(gtvpVolumes) * 100,
                    alpha=0.5,
                    edgecolors=gtvpEdgeColors,
                )
                axarr[1, 1].set_title("s=GTVP Volumes")
                axarr[1, 1].scatter(pcaXNoGTVp, pcaYNoGTVp, c="red", s=10)

                axarr[1, 2].scatter(
                    dfFinal[config.KEY_COLUMN_PCA_1].tolist(),
                    dfFinal[config.KEY_COLUMN_PCA_2].tolist(),
                    s=gtvnVolumes / np.max(gtvnVolumes) * 100,
                    alpha=0.5,
                    edgecolors=gtvnEdgeColors,
                )
                axarr[1, 2].set_title("s=GTVN Volumes")
                axarr[1, 2].scatter(pcaXNoGTVn, pcaYNoGTVn, c="red", s=10)

                axarr[1, 3].scatter(
                    dfFinal[config.KEY_COLUMN_PCA_1].tolist(),
                    dfFinal[config.KEY_COLUMN_PCA_2].tolist(),
                    s=gtvTotalVolumes / np.max(gtvTotalVolumes) * 100,
                    alpha=0.5,
                )
                axarr[1, 3].set_title("s=GTV Total Volumes")

                plt.suptitle(f"TSNE and PCA for {expName} at epoch {epoch}")

                plt.savefig(outputFilePath / config.FILENAME_LATENT_RECON_PNG)
                plt.show(block=False)
                pdb.set_trace()

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


#################################################
#          Patient Names  and Labels            #
#################################################


def getPatientNames(dirData, random=None):

    try:
        # Step 0 - Init
        assert Path(dirData).exists(), f" - [Trainer._setDataloader()] dir_data not found: {dirData}"

        # Step 1 - Get all patient names
        dataPaths = [f for f in list(Path(dirData).glob("*.nii.gz"))]
        patientNames = [str(f).split("\\")[-1].split(".")[0] for f in dataPaths]

        if random is not None and isinstance(random, int):
            patientNames = np.random.choice(patientNames, random, replace=False)

        return patientNames

    except Exception:
        traceback.print_exc()
        pdb.set_trace()
        return None


def getPatientNamesAndLabels(dirData, dirLabelData, random=None):

    try:
        # Step 0 - Init
        assert Path(dirData).exists(), f" - [Trainer._setDataloader()] dir_data not found: {dirData}"
        assert Path(dirLabelData).exists(), f" - [Trainer._setDataloader()] dir_data not found: {dirLabelData}"

        # Step 1 - Get all patient names
        dataPaths = [f for f in list(Path(dirData).glob("*.nii.gz"))]
        labelPaths = [f for f in list(Path(dirLabelData).glob("*.nii.gz"))]
        patientData = [str(f).split("\\")[-1].split(".")[0] for f in dataPaths]
        patientLabels = [str(f).split("\\")[-1].split(".")[0] for f in labelPaths]

        if random is not None and isinstance(random, int):
            patientLabels = np.random.choice(patientLabels, random, replace=False)
            patientData = np.random.choice(patientData, random, replace=False)

        return patientData, patientLabels

    except Exception:
        traceback.print_exc()
        pdb.set_trace()
        return None


##########################################################
#                         VAL
##########################################################


def validationReconstruction(
    expName,
    modelName,
    epoch,
    patientNames,
    metricsObj,
    saveLatent=True,
    saveImage=True,
    saveMetrics=True,
    DIR_DATA=None,
    DIR_MODELS=None,
    DIR_LABELS=None,
    outputType=None,
    verbose=False,
):
    """
    Params
    ------
    expName      : str, Experiment name
    modelName    : str, Model name
    epoch        : int, Epoch number
    patientNames : list, List of patient names
    metricsObj   : dict, Metrics object
    saveLatent   : bool, Save latent space
    saveImage    : bool, Save image
    saveMetrics  : bool, Save metrics
    verbose      : bool, Verbose
    DIR_DATA     : str, Data directory
    DIR_MODELS   : str, Models directory
    DIR_LABELS   : str, Labels directory
    """
    try:
        # Step 0 - Init
        print("\n ------------------- [utils.validationReconstruction()] ------------------- ")
        print(f" - expName   : {expName}")
        print(f" - modelName : {modelName}")
        print(f" - epoch     : {epoch}")
        print(f" - metricsObj: {metricsObj}")
        print(" ----------------- ")
        print(f" - saveLatent : {saveLatent}")
        print(f" - saveImage  : {saveImage}")
        print(f" - saveMetrics: {saveMetrics}")
        print(" ----------------- ")

        # Step 0.1 - Init Paths
        epochPath = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch))
        modelPath = Path(epochPath).joinpath(config.KEY_EPOCH_MODEL_STR.format(epoch))

        if outputType is None:
            print(" - [utils.validationReconstruction()] outputType is None.")
            pdb.set_trace()
            return

        if not Path(modelPath).exists():
            print(f" - [utils.validationReconstruction()] Model Path {modelPath} does not exist.")
            pdb.set_trace()
            return

        # Step 0.2 - Load model
        model = loadModel(modelPath, modelName)  # NOTE: fixed by Mody
        if saveLatent:
            model.returnLatent = True

        # Step 0.3 - Set outputPath
        if saveMetrics or saveImage:
            outputPath = Path(epochPath).joinpath(config.KEY_FOLDERNAME_IMAGES_VAL)
            Path(outputPath).mkdir(parents=True, exist_ok=True)

        # Step 0.4 - Set metrics
        metricsFuncs = getLossFunctions(metricsObj)

        # Step 0.5 - For latent embeddings
        listPatientIDs, listPatientNames, listPaths, listLatents = [], [], [], []

        # Step 1 - Loop over patients
        with tqdm.tqdm(total=len(patientNames)) as valPbar:
            for index, patientName in enumerate(patientNames):
                # Step 1.1 - Get patientId, paths and metrics
                if 1:
                    patientId = patientName.split("__")[0]
                    # print (f'            - [Trainer.val()] patientName: {patientName}') # e.g. patientName: HMR-020__PT__v3
                    # print (f'            - [Trainer.val()] patientId : {patientId}') # e.g. patientId : HMR-020
                    labelFileName = patientId + "__v3"

                    # Step 0.1 - Init Paths
                    patientPETPath = Path(DIR_DATA).joinpath(patientName + config.EXT_NII_GZ)
                    patientLabelPath = Path(DIR_LABELS).joinpath(labelFileName + config.EXT_NII_GZ)
                    if not Path(patientPETPath).exists():
                        print(f" - [trainer2.val()] Patient PET Path {patientPETPath} does not exist.")
                        pdb.set_trace()
                        return
                    if not Path(patientLabelPath).exists():
                        print(f" - [trainer2.val()] Patient Label Path {patientLabelPath} does not exist.")
                        pdb.set_trace()
                        return

                # Step 1.2 - Load image and do inference
                if 1:
                    # Step 1.2.1 - Load image
                    petImageGT = loadAndPreprocessPET(patientPETPath)
                    petImageGT = (
                        torch.tensor(petImageGT, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)
                    )  # [1,1,H,W,D]
                    labelImageGT = loadAndPreprocessPET(patientLabelPath)
                    labelImageGT = (
                        torch.tensor(labelImageGT, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)
                    )  # [1,1,H,W,D]

                    # Step 1.2.2 - Perform inference (and save)
                    with torch.no_grad():
                        model.eval()
                        # if(len(outputType)==0):
                        #     pdb.set_trace()
                        #     return
                        # else:
                        #     if(len(outputType)==1):
                        #         if(outputType[0] == config.TYPE_LABEL):
                        #             outputImageGT = labelImageGT
                        #         elif(outputType[0] == config.TYPE_PET):
                        #             outputImageGT = petImageGT
                        #         else:
                        #             pdb.set_trace()
                        #             return
                        #     elif(len(outputType)==2):
                        #         if((outputType[0] == config.TYPE_PET or outputType[0] == config.TYPE_LABEL) and (outputType[1] == config.TYPE_PET or outputType[1] == config.TYPE_LABEL)):
                        #             outputImageGT = torch.cat((petImageGT, labelImageGT), dim=1)
                        #         else:
                        #             pdb.set_trace()
                        #             return
                        outputImageGT = get_image(outputType, labelImageGT, petImageGT, config)
                        if outputImageGT is None:
                            pdb.set_trace()
                            return
                        outputs = model(outputImageGT)

                        if isinstance(outputs, tuple):
                            if len(outputs) == 2:
                                latent, outputImagePred = outputs
                            elif len(outputs) == 3:
                                latentMean, latentLogVar, outputImagePred = outputs
                            elif len(outputs) == 4:
                                latentMean, latentLogVar, latent, outputImagePred = outputs
                        else:
                            outputImagePred = outputs

                        metricsVals, _ = getLossValues(metricsFuncs, outputImageGT, outputImagePred)
                        metricsVals = {criteria: "{:.4f}".format(metricsVals[criteria]) for criteria in metricsVals}
                        if verbose:
                            print(f" - [Trainer.val()] metricsVals: {metricsVals}")
                        if saveMetrics:
                            with open(outputPath / f"{patientName}Metrics.json", "w") as fp:
                                json.dump(metricsVals, fp, indent=4)

                        if saveLatent:
                            listPatientIDs.append(patientId)
                            listPatientNames.append(patientName)
                            listPaths.append(str(patientPETPath))
                            listLatents.append(latent.cpu().numpy().flatten().tolist())

                        if saveImage:
                            outputPathPredImg = outputPath / f"{patientName}Pred.nii.gz"
                            imgPred = nib.Nifti1Image(outputImagePred[0, 0].cpu().detach().numpy(), np.eye(4))
                            imgPred.to_filename(outputPathPredImg)

                            outputPathGTImg = outputPath / f"{patientName}GT.nii.gz"
                            imgGT = nib.Nifti1Image(outputImageGT[0, 0].cpu().detach().numpy(), np.eye(4))
                            imgGT.to_filename(outputPathGTImg)
                            pet_val_pred_numpy = (
                                outputImagePred[0].cpu().detach().numpy()
                            )  # [1,H,W,D]  # Assuming batch size is 1
                            pet_shape = pet_val_pred_numpy.shape
                            pet_val_axial_pred = pet_val_pred_numpy[0, :, :, pet_shape[2] // 2]
                            pet_val_sagittal_pred = pet_val_pred_numpy[0, :, pet_shape[1] // 2, :]
                            pet_val_coronal_pred = pet_val_pred_numpy[0, pet_shape[0] // 2, :, :]

                            # Step 4 - Plot into matplotlib
                            pet_val_gt_gt = outputImageGT[0].cpu().detach().numpy()
                            pet_val_axial_gt = pet_val_gt_gt[0, :, :, pet_shape[2] // 2]
                            pet_val_sagittal_gt = pet_val_gt_gt[0, :, pet_shape[1] // 2, :]
                            pet_val_coronal_gt = pet_val_gt_gt[0, pet_shape[0] // 2, :, :]
                            fig, axs = plt.subplots(2, 3, figsize=(15, 10))
                            axs[0, 0].imshow(pet_val_axial_gt, cmap="gray")
                            axs[0, 0].set_title("Axial GT")
                            axs[0, 1].imshow(pet_val_sagittal_gt, cmap="gray")
                            axs[0, 1].set_title("Sagittal GT")
                            axs[0, 2].imshow(pet_val_coronal_gt, cmap="gray")
                            axs[0, 2].set_title("Coronal GT")
                            axs[1, 0].imshow(pet_val_axial_pred, cmap="gray")
                            axs[1, 0].set_title("Axial Pred")
                            axs[1, 1].imshow(pet_val_sagittal_pred, cmap="gray")
                            axs[1, 1].set_title("Sagittal Pred")
                            axs[1, 2].imshow(pet_val_coronal_pred, cmap="gray")
                            axs[1, 2].set_title("Coronal Pred")
                            plt.suptitle(patientName)
                            # plt.show(block=False)

                            # Step 5 - Save into file
                            plt.savefig(outputPath / f"{patientName}.png")

                valPbar.update(1)

        if saveLatent:
            dataDict = {
                config.KEY_COLUMN_PATIENTID: listPatientIDs,
                config.KEY_COLUMN_PATH: listPaths,
                config.KEY_COLUMN_LATENT: listLatents,
            }
            np.savez(epochPath / config.KEY_LATENTSPACE_RECON_NPZ, **dataDict)

        print(" -------------------------------------- \n")

    except Exception:
        traceback.print_exc()
        pdb.set_trace()
        print(" - [Trainer.val()] Exception:")


def validationSegmentation(
    expName,
    modelName,
    epoch,
    patientNames,
    patientLabels,
    metricsObj,
    saveLatent=True,
    saveImage=False,
    saveMetrics=False,
    DIR_DATA=None,
    DIR_MODELS=None,
    DIR_LABEL=None,
    verbose=False,
):

    try:
        # Step 0 - Init
        print("\n ------------------- [utils.validationSegmentation()] ------------------- ")
        print(f" - expName   : {expName}")
        print(f" - modelName : {modelName}")
        print(f" - epoch     : {epoch}")
        print(" ----------------- ")
        print(f" - saveLatent : {saveLatent}")
        print(f" - saveImage  : {saveImage}")
        print(f" - saveMetrics: {saveMetrics}")
        print(" ----------------- ")

        # Step 0.1 - Init Paths
        epochPath = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch))
        modelPath = Path(epochPath).joinpath(config.KEY_EPOCH_MODEL_STR.format(epoch))
        if not Path(modelPath).exists():
            print(f" - [utils.validationSegmentation()] Model Path {modelPath} does not exist.")
            pdb.set_trace()
            return

        # Step 0.2 - Load model
        model = loadModel(modelPath, modelName)  # NOTE: fixed by Mody
        if saveLatent:
            model.returnLatent = True

        # Step 0.3 - Set outputPath
        if saveMetrics or saveImage:
            outputPath = Path(epochPath).joinpath(config.KEY_FOLDERNAME_IMAGES_VAL)
            Path(outputPath).mkdir(parents=True, exist_ok=True)

        # Step 0.4 - Set metrics
        metricsFuncs = getLossFunctions(metricsObj)

        # Step 0.3 - For latent embeddings
        listPatientIDs, listPatientNames, listPaths, listLatents = [], [], [], []

        # Step 1 - Loop over patients
        with tqdm.tqdm(total=len(patientNames)) as valPbar:
            for index, patientName in enumerate(patientNames):
                try:
                    # Step 1.1 - Get patientId, paths and metrics
                    if 1:
                        patientLabel = patientLabels[index]
                        patientId = patientName.split("__")[0]

                        patientPETPath = Path(DIR_DATA).joinpath(patientName + config.EXT_NII_GZ)
                        patientLabelPath = Path(DIR_LABEL).joinpath(patientLabel + config.EXT_NII_GZ)

                        if not Path(patientPETPath).exists():
                            print(f" - [trainer2.val()] Patient PET Path {patientPETPath} does not exist.")
                            pdb.set_trace()
                            return

                        if not Path(patientLabelPath).exists():
                            print(f" - [trainer2.val()] Patient Label Path {patientLabelPath} does not exist.")
                            pdb.set_trace()
                            return

                    # Step 1.2 - Load image(S) and do inference
                    if 1:
                        # Step 1.2.1 - Load image(s)
                        petImageGT = loadAndPreprocessPET(patientPETPath)
                        petImageTensor = (
                            torch.tensor(petImageGT, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)
                        )  # [1,1,H,W,D]
                        petLabel = loadAndPreprocessLabel(patientLabelPath)
                        petLabelTensor = (
                            torch.tensor(petLabel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)
                        )  # [1,C=1,H,W,D]

                        # Step 1.2.2 - Perform inference (and save)
                        with torch.no_grad():
                            model.eval()

                            outputs = model(petImageTensor)
                            if isinstance(outputs, tuple):
                                if len(outputs) == 2:
                                    latent, petLabelPredLogits = outputs
                                elif len(outputs) == 3:
                                    latentMean, latentLogVar, petLabelPredLogits = outputs
                                elif len(outputs) == 4:
                                    latentMean, latentLogVar, latent, petLabelPredLogits = outputs
                            else:
                                petLabelPredLogits = outputs  # [1,C=c,H,W,D]

                            metricsVals, _ = getLossValues(metricsFuncs, petLabelTensor, petLabelPredLogits)
                            metricsVals = {criteria: "{:.4f}".format(metricsVals[criteria]) for criteria in metricsVals}
                            if verbose:
                                print(f" - [Trainer.val()] metricsVals: {metricsVals}")
                            if saveMetrics:
                                with open(outputPath / f"{patientName}Metrics.json", "w") as fp:
                                    json.dump(metricsVals, fp, indent=4)

                            if saveLatent:
                                listPatientIDs.append(patientId)
                                listPatientNames.append(patientName)
                                listPaths.append(str(patientPETPath))
                                listLatents.append(latent.cpu().numpy().flatten().tolist())

                            if saveImage:
                                pass
                                # saveSegOutputToDisk([patientName], petImageTensor, petLabelTensor, petLabelPredLogits, outputPath, metricsFuncs)

                except Exception:
                    traceback.print_exc()
                    pdb.set_trace()
                    print(" - [Trainer.val()] Exception:")

                valPbar.update(1)

        if saveLatent:
            dataDict = {
                config.KEY_COLUMN_PATIENTID: listPatientIDs,
                config.KEY_COLUMN_PATH: listPaths,
                config.KEY_COLUMN_LATENT: listLatents,
            }
            np.savez(epochPath / config.KEY_LATENTSPACE_RECON_NPZ, **dataDict)

        print(" -------------------------------------- \n")

    except Exception:
        traceback.print_exc()
        pdb.set_trace()
        print(" - [Trainer.val()] Exception:")


##########################################################
#                         MAIN
##########################################################

if __name__ == "__main__":
    pass
