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
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import ast
import matplotlib.pyplot as plt
import json
import tqdm
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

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
        torch.save(torchSaveDict, pathModelWeights) # torch.save(model.state_dict(), pathModelWeights)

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
            #channels = [16, 32, 64, 128, 256]
            channels = [4, 8, 16, 32, 64]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(inChannel=1, outChannel=1, channels=channels, useSkipConnections=False, returnLatent=False, verbose=False)
        
        elif modelName == config.KEY_MYAUTOENCODER_SEG_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(inChannel=1, outChannel=3, channels=channels, useSkipConnections=False, returnLatent=False, verbose=False)

        elif modelName == config.KEY_MYVARAUTOENCODER_V1:
            channels = [16, 32, 64, 128, 256]
            model = src.MonaiCodes.myUNet.UNetAutoEncoder(inChannel=1, outChannel=1, channels=channels, useSkipConnections=False, returnLatent=False, variationalLatent=True, verbose=False)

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

    except:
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
        if verbose: print (f" - [utils->saveModelAsOnnx()] inputTensor.shape: {inputTensor.shape}")

        # Step 3 - Export the model
        import onnx
        torch.onnx.export(model, inputTensor, modelPath, verbose=verbose)
        onnx.save(onnx.shape_inference.infer_shapes(onnx.load('myUnet.onnx')), 'myUnet.onnx')

    except:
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
                    # lossFunc = monai.losses.DiceCELoss(to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)
                    print (" - [utils->getLossFunctions()] Using DiceCELoss with include_background=False")
                    lossFunc = monai.losses.DiceCELoss(include_background=False, to_onehot_y=True, softmax=True, lambda_dice=1.0, lambda_ce=1.0)
                
                elif lossStr == config.KEY_LOSS_KLDIV:
                    lossFunc = getKLDivergenceForVarAE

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

def getLossValues(lossDict, yGT, yPred, latentMean=None, latentLogVar=None):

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
                elif lossStr == config.KEY_LOSS_KLDIV:
                    lossValue         = lossFunc(latentMean, latentLogVar)
                else:
                    lossValue         = lossFunc(yPred, yGT)
            except:
                traceback.print_exc()
                pdb.set_trace()
                lossValue = -1
            
            lossValueWeighted = lossValue * lossWeight
            lossTotal        += lossValueWeighted
            lossObj[lossStr] = lossValue.item()

    except:
        traceback.print_exc()
        pdb.set_trace()
    
    return lossObj, lossTotal

def getKLDivergenceForVarAE(mu, logvar):
    """
    Compute the KL Divergence for a Variational AutoEncoder
    """

    try:

        # Step 1 - Compute the KLDivergence
        KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return KLD

    except:
        traceback.print_exc()
        pdb.set_trace()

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
        ptArray               = ptTensor.cpu().detach().numpy()[:,0] # [B,1,H,W,D] --> [B,H,W,D]
        labelArrayGT          = labelTensorGT.cpu().detach().numpy()[:,0] # [B,1,H,W,D] --> [B,H,W,D]
        labelArrayPredLogits  = labelTensorPred
        labelArrayPredSoftmax = torch.nn.Softmax(dim=1)(labelArrayPredLogits)
        labelArrayPred        = torch.argmax(labelArrayPredSoftmax, dim=1, keepdim=True).cpu().detach().numpy()[:,0] # [B,H,W,D]

        # Step 3 - Save the images
        for idx in range(ptArray.shape[0]):
            
            # Step 3.0 - Get patient metrics
            labelArrayPredLogitsTmp = torch.unsqueeze(labelArrayPredLogits[idx], 0).cuda()
            labelArrayGTTmp         = torch.Tensor(np.expand_dims(np.expand_dims(labelArrayGT[idx], 0), 0)).cuda()
            metricsVals, _    = getLossValues(metricsFuncs, labelArrayGTTmp, labelArrayPredLogitsTmp)
            print (f" - [saveSegOutputToDisk()] Patient: {patientNames[idx]} - Metrics: {metricsVals}")

            # Step 3.2 - Start saving the images
            patientName = patientNames[idx]
            ptImage     = ptArray[idx]
            labelGT     = labelArrayGT[idx]
            labelPred   = labelArrayPred[idx]
            
            # Step 3.2.1 - Save the PET image
            nib.save(nib.Nifti1Image(ptImage, np.eye(4)), savePath / f"{patientName}_PET.nii.gz")
            
            # Step 3.2.2 - Save the Ground truth label
            nib.save(nib.Nifti1Image(labelGT, np.eye(4)), savePath / f"{patientName}_LabelGT.nii.gz")
            
            # Step 3.2.3 - Save the Predicted label
            nib.save(nib.Nifti1Image(labelPred.astype(np.int32), np.eye(4)), savePath / f"{patientName}_LabelPred.nii.gz")

            pdb.set_trace()

    except:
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

def performTSNE(expName, epoch, pathAnalyticsCSV, inputFilePath,outputFilePath,tsnePerplexity=20,tsneIterations=1000,tsneLearningRate=200,tsneAngle=0.5,tsneEarlyExaggeration=12.0 ,TSNEDimensions=2, NumberOFClusters=2, PCADimensions=2,visualizationFilePath=None):

    """
    Params
    -------
    [NOTE: TBD]
    """

    try:
        
        # Step 0 - Init
        if not pathAnalyticsCSV.exists():
            print (f" - [trainer2.performTSNE()] Path {pathAnalyticsCSV} does not exist.")
            pdb.set_trace()
        
        if not inputFilePath.exists():
            print (f" - [trainer2.performTSNE()] Path {inputFilePath} does not exist.")
            pdb.set_trace()
        
        if not outputFilePath.exists():
            print (f" - [trainer2.performTSNE()] Path {outputFilePath} does not exist.")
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
            listPatientIDs = np.array([npzData[config.KEY_COLUMN_PATIENTID]]).T # [len(patients), 1]
            listPaths = []
            tempPaths = np.array([npzData[config.KEY_COLUMN_PATH]]).T
            for path in tempPaths:
                start_index = path[0].find(r"\_data\hecktor2022")
                if start_index != -1:
                    listPaths.append(path[0][start_index:])
            
            listPaths = np.array(listPaths)
            #print("listPaths", listPaths) 
            #listPaths      = np.array([npzData[config.KEY_COLUMN_PATH]]).T # [len(patients), 1]
            listLatents    = np.array(npzData[config.KEY_COLUMN_LATENT]) # [len(patients), dim=?]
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
            tsneData = TSNE(n_components=TSNEDimensions, perplexity=tsnePerplexity, n_iter=tsneIterations, learning_rate=tsneLearningRate, angle=tsneAngle, early_exaggeration=tsneEarlyExaggeration).fit_transform(listLatents)  # [len(patients), 2]
            kmeans = KMeans(n_clusters=NumberOFClusters, n_init=10, random_state=0).fit(listLatents)
            clusterData = kmeans.labels_
            pcaData = PCA(n_components=PCADimensions).fit_transform(listLatents)           
            # Increase eps to consider larger neighborhoods for clustering
            # Decrease min_samples to require fewer points in a neighborhood to form a cluster
            
            # Normalize the data
            scaler = StandardScaler()
            listLatents_scaled = scaler.fit_transform(listLatents)
            
            # Apply DBSCAN on the normalized data
            # Increase eps to consider larger neighborhoods for clustering
            # Decrease min_samples to require fewer points in a neighborhood to form a cluster
            #dbScanData = DBSCAN(eps=1.0, min_samples=3).fit(listLatents_scaled)
           



            # Step 2.2 - Make tSNE dataframe (for join later)
            listPaths = listPaths.reshape(-1, 1)
            dfTSNEData = np.concatenate((listPatientIDs, tsneData, listPaths), axis=1) # [len(patients), 4]
            dfTSNE     = pd.DataFrame(dfTSNEData, columns=[config.KEY_COLUMN_PATIENT, config.KEY_COLUMN_X, config.KEY_COLUMN_Y, config.KEY_COLUMN_PATH])
            dfTSNE[config.KEY_COLUMN_X] = dfTSNE[config.KEY_COLUMN_X].astype(float)
            dfTSNE[config.KEY_COLUMN_Y] = dfTSNE[config.KEY_COLUMN_Y].astype(float)
            # Add 'clusters' column to dfTSNE
            dfTSNE['KMEANS'] = clusterData
            
            # Create a dictionary mapping original labels to new labels
            label_mapping = {i: f"Cluster{i+1}" for i in range(NumberOFClusters)}
            
            # Apply the mapping to the 'clusters' column
            dfTSNE['KMEANS'] = dfTSNE['KMEANS'].map(label_mapping)

            # Add 'DBSCAN' column to dfTSNE
            #dfTSNE['DBSCAN'] = dbScanData.labels_
            #mapping to the DBSCAN labels
            #label_mapping = {i: f"Cluster{i+1}" for i in range(NumberOFClusters)}
            #dfTSNE['DBSCAN'] = dfTSNE['DBSCAN'].map(label_mapping)
            # Add 'PCA1' and 'PCA2' columns to dfTSNE
            for i in range(PCADimensions):
                dfTSNE[f'PCA_{i+1}'] = pcaData[:,i]
            #dfTSNE['PCA_X'] = pcaData[:,0]
            #dfTSNE['PCA_Y'] = pcaData[:,1]


            if Path(pathAnalyticsCSV).exists():
                dfAnalytics = pd.read_csv(pathAnalyticsCSV)
                dfFinal     = pd.merge(dfAnalytics, dfTSNE, on=config.KEY_COLUMN_PATIENT, how='inner')
                #before merging convert the column values of the column Labels to json format 
                #from {0: 878376, 2: 5244, 1: 1116, 2.1: [4965, 279]} to {"0": 878376, "2": 5244, "1": 1116, "2.1": [4965, 279]}
                dfFinal[config.KEY_COLUMN_LABELS] = dfFinal[config.KEY_COLUMN_LABELS].apply(lambda x: json.dumps(ast.literal_eval(x)))
                dfFinal['Mean SUV'] = dfFinal['Mean SUV'].apply(lambda x: json.dumps(ast.literal_eval(x)))
                #change name of CT_Shape to Image_Shape change CT_Spacing to Image_Spacing Change Name of Labels to Tumor Volumes
                dfFinal.rename(columns={"CT_Shape": "Image_Shape", "CT_Spacing": "Image_Spacing", "Labels": "Tumor_Volumes"}, inplace=True)
                #change column names Brain Threshold (SUV) to Brain_Threshold_(SUV) and Mean SUV to Mean_SUV
                dfFinal.rename(columns={"Brain Threshold (SUV)": "Brain_Threshold_(SUV)", "Mean SUV": "Mean_SUV"}, inplace=True)
                #remove column unnamed:0 if exists
                if 'Unnamed: 0' in dfFinal.columns:
                    dfFinal.drop('Unnamed: 0', axis=1, inplace=True)
                # remove the last empty line if present before saving csv
                if dfFinal.iloc[-1].isnull().all() or all(dfFinal.iloc[-1] == ''):
                    dfFinal = dfFinal[:-1]
            
                
                visualizationFileLoc = Path(visualizationFilePath)
                dfFinal.to_csv(visualizationFileLoc / (expName+"latentVect.csv"), index=False)
                dfFinal.to_csv(visualizationFileLoc / ("latentVect.csv"), index=False)
                dfFinal.to_csv(outputFilePath / config.FILENAME_LATENT_RECON_CSV, index=False)
                
            if 0:
                # Step 2.3 - Plot
                plt.scatter(dfTSNE[config.KEY_COLUMN_X].tolist(), dfTSNE[config.KEY_COLUMN_Y].tolist())
                plt.savefig(outputFilePath / config.FILENAME_LATENT_RECON_PNG)
                plt.show()

    except:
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
        dataPaths    = [f for f in list(Path(dirData).glob("*.nii.gz")) ]
        patientNames = [str(f).split('\\')[-1].split('.')[0] for f in dataPaths]

        if random is not None and type(random) == int:
            patientNames = np.random.choice(patientNames, random, replace=False)

        return patientNames
    
    except:
        traceback.print_exc()
        pdb.set_trace()
        return None

def getPatientNamesAndLabels(dirData, dirLabelData, random=None):

    try:
        # Step 0 - Init
        assert Path(dirData).exists(), f" - [Trainer._setDataloader()] dir_data not found: {dirData}"
        assert Path(dirLabelData).exists(), f" - [Trainer._setDataloader()] dir_data not found: {dirLabelData}"


        # Step 1 - Get all patient names
        dataPaths    = [f for f in list(Path(dirData).glob("*.nii.gz")) ]
        labelPaths   =  [f for f in list(Path(dirLabelData).glob("*.nii.gz")) ]
        patientData = [str(f).split('\\')[-1].split('.')[0] for f in dataPaths]
        patientLabels = [str(f).split('\\')[-1].split('.')[0] for f in labelPaths]


        if random is not None and type(random) == int:
            patientLabels = np.random.choice(patientLabels, random, replace=False)
            patientData = np.random.choice(patientData, random, replace=False)

        return patientData,patientLabels
    
    except:
        traceback.print_exc()
        pdb.set_trace()
        return None

##########################################################
#                         VAL
##########################################################

def validationReconstruction(expName, modelName, epoch, patientNames, metricsObj, saveLatent=True, saveImage=True, saveMetrics=True, verbose=False, DIR_DATA=None, DIR_MODELS=None):

    try:

        # Step 0 - Init
        print ('\n -------------------------------------- ')
        print (f' - [Trainer.val()] expName   : {expName}')
        print (f' - [Trainer.val()] modelName : {modelName}')
        print (f' - [Trainer.val()] epoch     : {epoch}')
        epochPath = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch))
        modelPath = Path(epochPath).joinpath(config.KEY_EPOCH_MODEL_STR.format(epoch))
        if not Path(modelPath).exists():
            print (f" - [trainer2.val()] Model Path {modelPath} does not exist.")
            pdb.set_trace()
            return
        
        # Step 0.1 - For latent embeddings
        listPatientIDs, listPatientNames, listPaths, listLatents = [], [], [], []

        # Step 1 - Loop over patients
        with tqdm.tqdm(total=len(patientNames)) as valPbar:    
            for index, patientName in enumerate(patientNames):
                
                # Step 1.1 - Get patientId
                if 1:           
                    patientId = patientName.split('__')[0]
                    # print (f'            - [Trainer.val()] patientName: {patientName}') # e.g. patientName: HMR-020__PT__v3
                    # print (f'            - [Trainer.val()] patientId : {patientId}') # e.g. patientId : HMR-020

                    # Step 0.1 - Init Paths         
                    patientPETPath = Path(DIR_DATA).joinpath(patientName + config.EXT_NII_GZ)
                    if not Path(patientPETPath).exists():
                        print (f" - [trainer2.val()] Patient PET Path {patientPETPath} does not exist.")
                        pdb.set_trace()
                        return
                    
                    # Step 0.2 - Set outputPath 
                    outputPath = Path(epochPath).joinpath(config.KEY_FOLDERNAME_IMAGES_VAL)
                    Path(outputPath).mkdir(parents=True, exist_ok=True)

                    # Step 0.3 - Set metrics
                    metricsFuncs = getLossFunctions(metricsObj)

                # Step 1.2 - Load stuff (model and image) and do inference
                if 1:

                    # Step 1.1 - Load model
                    model = loadModel(modelPath, modelName) # NOTE: fixed by Mody
                    if saveLatent:
                        model.returnLatent = True

                    # Step 1.2 - Load image
                    petImageGT = loadAndPreprocessPET(patientPETPath)
                    petImageGT = torch.tensor(petImageGT, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)# [1,1,H,W,D]

                    # Step 1.3 - Perform inference (and save)
                    with torch.no_grad():
                        model.eval()
                        if saveLatent:
                            latent, petImagePred = model(petImageGT)
                        else:
                            petImagePred = model(petImageGT)
                                    
                        metricsVals, _ = getLossValues(metricsFuncs, petImagePred, petImageGT)
                        metricsVals = {criteria:'{:.4f}'.format(metricsVals[criteria]) for criteria in metricsVals}
                        if verbose: print (f' - [Trainer.val()] metricsVals: {metricsVals}')

                        if saveLatent:
                            listPatientIDs.append(patientId)
                            listPatientNames.append(patientName)
                            listPaths.append(str(patientPETPath))
                            listLatents.append(latent.cpu().numpy().flatten().tolist())
                            
                        if saveMetrics:
                            with open(outputPath / f"{patientName}Metrics.json", 'w') as fp:
                                json.dump(metricsVals, fp, indent=4)
                    
                        if saveImage:                                            
                            outputPathPredImg = outputPath / f"{patientName}Pred.nii.gz"
                            imgPred = nib.Nifti1Image(petImagePred[0,0].cpu().detach().numpy(), np.eye(4))
                            imgPred.to_filename(outputPathPredImg)

                            outputPathGTImg = outputPath / f"{patientName}GT.nii.gz"
                            imgGT = nib.Nifti1Image(petImageGT[0,0].cpu().detach().numpy(), np.eye(4))
                            imgGT.to_filename(outputPathGTImg)
                            pet_val_pred_numpy = petImagePred[0].cpu().detach().numpy() # [1,H,W,D]  # Assuming batch size is 1
                            pet_shape = pet_val_pred_numpy.shape
                            pet_val_axial_pred = pet_val_pred_numpy[0, :, :, pet_shape[2]//2]
                            pet_val_sagittal_pred = pet_val_pred_numpy[0, :, pet_shape[1]//2, :]
                            pet_val_coronal_pred = pet_val_pred_numpy[0, pet_shape[0]//2, :, :]


                            # Step 4 - Plot into matplotlib
                            pet_val_gt_gt = petImageGT[0].cpu().detach().numpy()
                            pet_val_axial_gt = pet_val_gt_gt[0, :, :, pet_shape[2]//2]
                            pet_val_sagittal_gt = pet_val_gt_gt[0, :, pet_shape[1]//2, :]
                            pet_val_coronal_gt = pet_val_gt_gt[0, pet_shape[0]//2, :, :]
                            fig, axs = plt.subplots(2, 3, figsize=(15, 10))
                            axs[0, 0].imshow(pet_val_axial_gt, cmap='gray')
                            axs[0, 0].set_title('Axial GT')
                            axs[0, 1].imshow(pet_val_sagittal_gt, cmap='gray')
                            axs[0, 1].set_title('Sagittal GT')
                            axs[0, 2].imshow(pet_val_coronal_gt, cmap='gray')
                            axs[0, 2].set_title('Coronal GT')
                            axs[1, 0].imshow(pet_val_axial_pred, cmap='gray')
                            axs[1, 0].set_title('Axial Pred')
                            axs[1, 1].imshow(pet_val_sagittal_pred, cmap='gray')
                            axs[1, 1].set_title('Sagittal Pred')
                            axs[1, 2].imshow(pet_val_coronal_pred, cmap='gray')
                            axs[1, 2].set_title('Coronal Pred')
                            #plt.show(block=False)
                            
                            # Step 5 - Save into file
                            plt.savefig(outputPath / f"{patientName}.png")

                valPbar.update(1)

        if saveLatent:
            dataDict = {config.KEY_COLUMN_PATIENTID: listPatientIDs, config.KEY_COLUMN_PATH: listPaths, config.KEY_COLUMN_LATENT: listLatents}
            np.savez(outputPath / config.KEY_LATENTSPACE_RECON_NPZ, **dataDict)
            
        print (' -------------------------------------- \n')
    
    except:
        traceback.print_exc()
        pdb.set_trace()
        print (f' - [Trainer.val()] Exception:')

def validationSegmentation(expName, modelName, epoch, patientNames, patientLabels, metricsObj, save=True,DIR_DATA=None,DIR_MODELS=None,DIR_LABEL=None,saveLatent=True,saveImage=False,saveMetrics=False,verbose=False):
            
    # Step 0.1 - For latent embeddings
    listPatientIDs, listPatientNames, listPaths, listLatents = [], [], [], []
    for index, patientName in enumerate(patientNames):
        patientLabel = patientLabels[index]
        patientId = patientName.split('__')[0]

        # Step 0 - Init
        if 1:
            try:
                print ('\n -------------------------------------- ')
                print (f' - [Trainer.val()] expName   : {expName}')
                print (f' - [Trainer.val()] modelName : {modelName}')
                print (f' - [Trainer.val()] epoch     : {epoch}')
                print (f' - [Trainer.val()] patientName: {patientName}')
                print (f' - [Trainer.val()] patientId: {patientId}')
                print (' -------------------------------------- \n')

                # Step 0.1 - Init Paths
                epochPath = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch))
                modelPath = Path(epochPath).joinpath(config.KEY_EPOCH_MODEL_STR.format(epoch))
                patientPETPath   = Path(DIR_DATA).joinpath(patientName + config.EXT_NII_GZ)
                patientLabelPath = Path(DIR_LABEL).joinpath(patientLabel + config.EXT_NII_GZ)

                if not Path(modelPath).exists():
                    print (f" - [trainer2.val()] Model Path {modelPath} does not exist.")
                    pdb.set_trace()
                    return

                if not Path(patientPETPath).exists():
                    print (f" - [trainer2.val()] Patient PET Path {patientPETPath} does not exist.")
                    pdb.set_trace()
                    return

                if not Path(patientLabelPath).exists():
                    print (f" - [trainer2.val()] Patient Label Path {patientLabelPath} does not exist.")
                    pdb.set_trace()
                    return

                # Step 0.2 - Set outputPath 
                outputPath = Path(epochPath).joinpath(config.KEY_FOLDERNAME_IMAGES_VAL)
                Path(outputPath).mkdir(parents=True, exist_ok=True)

                # Step 0.3 - Set metrics
                metricsFuncs = getLossFunctions(metricsObj)
            except:
                traceback.print_exc()
                pdb.set_trace()
                print (f' - [Trainer.val()] Exception:')

                # Step 1 - Load stuff (model and image) and do inference
        if 1:
            try:
                # Step 1.1 - Load model
                model = loadModel(modelPath, modelName)                    
                if saveLatent:
                    model.returnLatent = True

                # Step 1.2 - Load image
                petImageGT = loadAndPreprocessPET(patientPETPath)
                petImageTensor = torch.tensor(petImageGT, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)# [1,1,H,W,D]
                petLabel = loadAndPreprocessLabel(patientLabelPath)
                petLabelTensor = torch.tensor(petLabel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)# [1,C=1,H,W,D]

                # Step 1.3 - Perform inference (and save)
                # Step 1.3 - Perform inference (and save)
                with torch.no_grad():
                    model.eval()
                    if saveLatent:
                        latent, petImagePred = model(petImageTensor)
                        petLabelPredLogits = petImagePred
                    else:
                        petImagePred = model(petImageTensor)
                        petLabelPredLogits = petImagePred

                    if saveLatent:
                        listPatientIDs.append(patientId)
                        listPatientNames.append(patientName)
                        listPaths.append(str(patientPETPath))
                        listLatents.append(latent.cpu().numpy().flatten().tolist())


                    #petLabelPredLogits   = model(petImageTensor) # [1,C=c,H,W,D]
                    metricsVals, _       = getLossValues(metricsFuncs, petLabelTensor, petLabelPredLogits)
                    metricsVals = {criteria:'{:.4f}'.format(metricsVals[criteria]) for criteria in metricsVals}
                    print (f' - [Trainer.val()] metricsVals: {metricsVals}')
                    with open(outputPath / f"{patientName}Metrics.json", 'w') as fp:
                        json.dump(metricsVals, fp, indent=4)

                #if save:    
                    #saveSegOutputToDisk([patientName], petImageTensor, petLabelTensor, petLabelPredLogits, outputPath, metricsFuncs)
            except:
                traceback.print_exc()
                pdb.set_trace()
                print (f' - [Trainer.val()] Exception:')

    if saveLatent:
        dataDict = {config.KEY_COLUMN_PATIENTID: listPatientIDs, config.KEY_COLUMN_PATH: listPaths, config.KEY_COLUMN_LATENT: listLatents}
        np.savez(outputPath / config.KEY_LATENTSPACE_RECON_NPZ, **dataDict)
        print(' -------------------------------------- \n')
        print("output saved to ", outputPath / config.KEY_LATENTSPACE_RECON_NPZ)
        

if __name__ == "__main__":
    pass