# Import private libaries
import src.configPETRecon as config
import src.datasetPETRecon as dataset
import src.utilsPETRecon as utils

# Import public libaries
import pdb
import json
import torch
import tqdm
import traceback
import numpy as np
import nibabel as nib
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import ast

##########################################################
#                         VAL
##########################################################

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

def validation(expName, modelName, epoch, patientNames, metricsObj, saveLatent=True, saveImage=True, saveMetrics=True, verbose=False):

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
                    metricsFuncs = utils.getLossFunctions(metricsObj)

                # Step 1.2 - Load stuff (model and image) and do inference
                if 1:

                    # Step 1.1 - Load model
                    model = utils.loadModel(modelPath, modelName) # NOTE: fixed by Mody
                    if saveLatent:
                        model.returnLatent = True

                    # Step 1.2 - Load image
                    petImageGT = utils.loadAndPreprocessPET(patientPETPath)
                    petImageGT = torch.tensor(petImageGT, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)# [1,1,H,W,D]

                    # Step 1.3 - Perform inference (and save)
                    with torch.no_grad():
                        model.eval()
                        if saveLatent:
                            latent, petImagePred = model(petImageGT)
                        else:
                            petImagePred = model(petImageGT)
                                    
                        metricsVals, _ = utils.getLossValues(metricsFuncs, petImagePred, petImageGT)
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

def performTSNE(expName, epoch, pathAnalyticsCSV, inputFilePath,outputFilePath,tsnePerplexity,tsneIterations,tsneLearningRate,tsneAngle,tsneEarlyExaggeration):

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
               
            # Step 2.1 - tSNE
            tsneData = TSNE(n_components=2, perplexity=tsnePerplexity, n_iter=tsneIterations, learning_rate=tsneLearningRate, angle=tsneAngle, early_exaggeration=tsneEarlyExaggeration).fit_transform(listLatents)  # [len(patients), 2]
            
            # Step 2.2 - Make tSNE dataframe (for join later)
            listPaths = listPaths.reshape(-1, 1)
            dfTSNEData = np.concatenate((listPatientIDs, tsneData, listPaths), axis=1) # [len(patients), 4]
            dfTSNE     = pd.DataFrame(dfTSNEData, columns=[config.KEY_COLUMN_PATIENT, config.KEY_COLUMN_X, config.KEY_COLUMN_Y, config.KEY_COLUMN_PATH])
            dfTSNE[config.KEY_COLUMN_X] = dfTSNE[config.KEY_COLUMN_X].astype(float)
            dfTSNE[config.KEY_COLUMN_Y] = dfTSNE[config.KEY_COLUMN_Y].astype(float)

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
                #remove the last empty line if present before saving csv
                if dfFinal.iloc[-1].isnull().all():
                    dfFinal = dfFinal[:-1]
                
                dfFinal.to_csv(outputFilePath / config.FILENAME_LATENT_RECON_CSV, index=False)
            
            # Step 2.3 - Plot
            plt.scatter(dfTSNE[config.KEY_COLUMN_X].tolist(), dfTSNE[config.KEY_COLUMN_Y].tolist())
            plt.savefig(outputFilePath / config.FILENAME_LATENT_RECON_PNG)
            plt.show()

    except:
        traceback.print_exc()
        pdb.set_trace()

##########################################################
#                         TRAIN
##########################################################
class Trainer:

    
    def __init__(self, trainParams) -> None:
        
        # Step 0 - Init
        self.trainParams = trainParams
        np.random.seed(self.trainParams[config.KEY_RANDOM_SEED])
        self.valImageDict = {} 


        # Step 1 - Setup dataloader and model
        self._paramsPrint()
        self._setDataloader()
        self._setModel()
        #utils.wandbInit(self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_LOG_BOOL], self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_WANDB_PROJECT_NAME], self.trainParams[config.KEY_EXP_NAME])

    def _paramsPrint(self):
        
        print ('')
        print ('Param Dump')
        print ('----------')
        print (self.trainParams)

    def _setDataloader(self):

        # Step 0.1 - Get dataset path
        dir_data = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_DIR_DATA]
        assert Path(dir_data).exists(), f" - [Trainer._setDataloader()] dir_data not found: {dir_data}"
        data_paths = [f for f in list(Path(dir_data).glob("*.nii.gz")) ]

        # Step 0.2 - Get dataloader params
        batch_size = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_BATCH_SIZE]
        num_workers = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_NUM_WORKERS]
        prefetch_factor = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PREFETCH_FACTOR]
        pin_memory = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PIN_MEMORY]
        persistent_workers = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PERSISTENT_WORKERS]

        # Step 1 - Set dataloader
        self.trainDataset = dataset.HecktorPETDataset(data_paths)
        self.trainDataloader = torch.utils.data.DataLoader(self.trainDataset 
                                , batch_size=batch_size, shuffle=True
                                , num_workers=num_workers, prefetch_factor=prefetch_factor
                                , pin_memory=pin_memory, persistent_workers=persistent_workers
                                )

    def _setModel(self):

        # Step 0 - Init
        modelType = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_NEURALNET]
        lr        = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_LR]
        self.modelPath = Path(DIR_MODELS).joinpath(self.trainParams[config.KEY_EXP_NAME])

        # Step 1 - Set Model     
        self.model = utils.getModel(modelType)   
        
        # Step 1.2 - Other model operations
        # self.model = self.model.to(memory_format=torch.channels_last_3d)

        # Step 2 - Set Loss
        self.trainCriteria = utils.getLossFunctions(self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_TRAIN_LOSS])
        self.valCriteria   = utils.getLossFunctions(self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_VAL_LOSS])
        
        # Step 3 - Set Optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def _train_step(self, ptImage, patientName, trainingEpochLosses):
        
        try:
            
            # Step 1 - Forward pass
            ptImage = ptImage.to(config.DEVICE) # [B,C=1,H,W,D]
            outputs = self.model(ptImage)
            if type(outputs) == set:
                latent, outputs = outputs
            totalLoss = 0

            # Step 2 - Loop over losses
            if 0:
                totalLoss, objLossVals = utils.getLossValues(self.trainCriteria, outputs, ptImage)
                for criterion in self.trainCriteria: trainingEpochLosses[criterion] += objLossVals[criterion].item()
            elif 1:
                for criterion in self.trainCriteria:
                    
                    # Step 2.1 - Get loss params
                    lossFunc = self.trainCriteria[criterion][config.KEY_FUNCTION]
                    lossWeight = self.trainCriteria[criterion][config.KEY_WEIGHT]

                    # Step 2.2 - Calculate loss
                    lossValue         = lossFunc(outputs, ptImage)
                    lossValueWeighted = lossWeight * lossValue
                    totalLoss         += lossValueWeighted
                    trainingEpochLosses[criterion] += lossValue.item()    

            # Step 3 - Backward pass and optimization
            self.optimizer.zero_grad()
            totalLoss.backward()
            self.optimizer.step()

        except:
            traceback.print_exc()
            pdb.set_trace()
        
        return trainingEpochLosses

    def train(self):

        try:
            # Step 0 - Init
            expName = self.trainParams[config.KEY_EXP_NAME]
            trainingEpochLosses = {criteria:0 for criteria in self.trainCriteria} 
            batchSize = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_BATCH_SIZE]

            # Step 0.1 - Init val vars
            
            self.valPatientIdxs = np.random.choice(len(self.trainDataset), self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_WANDB_IMAGE_PATIENTS], replace=False) # chose random patient as validation patient
            self.valGTCollectedBool = {idx:False for idx in self.valPatientIdxs}
            print (f' - [Trainer.train()] self.valPatientIdxs: {self.valPatientIdxs}')
            
            # Step 1 - Loop over epochs
            epochs = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_EPOCHS]
            for epoch in range(1,epochs):
                
                # Step 1.1 - Init the epoch
                print (f'\n  ----------------- [Trainer.train()][{expName}] Epoch {epoch:03d}/{epochs:03d}')
                self.model.train()

                # Step 2 - Perform training
                with tqdm.tqdm(total=len(self.trainDataset)) as pbar:
                    for i, (ptImage, patientName) in enumerate(self.trainDataloader):

                        # Step 2.1 - Forward pass
                        trainingEpochLosses = self._train_step(ptImage, patientName, trainingEpochLosses)
                        
                        # Step 2.2 - Print statistics
                        pbar.update(batchSize)
                        lossStr = ' '.join([f'{criteria}: {trainingEpochLosses[criteria]/(i+1):.4f}' for criteria in trainingEpochLosses])
                        pbar.set_description_str(f' - {lossStr}')

                # Step 3 - Log the training loss (at end of epoch)
                for criterion in self.trainCriteria:
                    avgTrainLoss = trainingEpochLosses[criterion] / (len(self.trainDataset)/self.trainDataloader.batch_size)
                    #utils.wandbLog(criterion, avgTrainLoss, epoch)
                    trainingEpochLosses[criterion] = 0 # reset for next epoch
                
                # Step 4 - Model Save
                self.epochPath = self.modelPath / config.KEY_EPOCH_STR.format(epoch)
                if epoch % self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_MODEL_SAVE_RATE] == 0:
                    utils.saveModel(epoch, self.model, self.epochPath)

                # Step 5 - Perform validation
                if epoch % trainParams[config.KEY_MODEL_PARAMS][config.KEY_VAL_RATE] == 0:
                    self.val(epoch, self.epochPath)

        except:
            traceback.print_exc()
            pdb.set_trace()

    def val(self, epoch, epochPath):
        
        try:
            # Step 1 - Init
            self.model.eval()
            valEpochLosses = {criteria:0 for criteria in self.valCriteria} 
            epochImagePaths = Path(epochPath) / config.KEY_FOLDERNAME_IMAGES
            Path(epochImagePaths).mkdir(parents=True, exist_ok=True)
            valSliceId = 48 # i.e., pet_shape[2]//2

            #valLossSlice = monai.losses.SSIMLoss(spatial_dims=2, win_size=48)
            valLossSlice = torch.nn.MSELoss()
            #config.KEY_LOSS = config.KEY_LOSS_MSE
            #valLossSlice = config.KEY_VAL_LOSS[config.KEY_LOSS]
            #print(f" - [Trainer.val()] valLossSlice: {valLossSlice}")
            if epoch ==1:
                for valPatientIdx in self.valPatientIdxs:
                    self.valGTCollectedBool[valPatientIdx]=False
            # Step 2 - Loop over validation patients

            for valPatientIdx in self.valPatientIdxs:

                # Step 2.1 - Get patient
                petValGT, patientName = self.trainDataset[valPatientIdx]
                petValGT       = petValGT.unsqueeze(0).to(config.DEVICE)
                valLossPatient = {criteria:0 for criteria in self.valCriteria} 
                if epoch ==1:
                    self.valImageDict [patientName] = {config.KEY_WAND_IMAGE_AXIAL_GT: None, config.KEY_WAND_IMAGE_SAGITTAL_GT: None, config.KEY_WAND_IMAGE_CORONAL_GT: None}
                # Step 2.2 - Perform inference
                with torch.no_grad():
                    petValPred = self.model(petValGT) # [1,1,H,W,D]
                    
                    for criterion in self.valCriteria:
                        criterionFunc = self.valCriteria[criterion][config.KEY_FUNCTION]
                        criterionLoss = criterionFunc(petValGT, petValPred)
                        valEpochLosses[criterion] += criterionLoss.item()
                        valLossPatient[criterion] += criterionLoss.item()
                    
                    valLossPatient = {criteria:':.3f'.format(valLossPatient[criteria]) for criteria in valLossPatient}
                    print (f'\n   -- [Trainer.train()] Validation Loss {patientName}: {valLossPatient}')
                    
                    # Step 2.3 - Plot into wandb
                    petValPredNumpy = petValPred[0].cpu().detach().numpy() # [1,H,W,D]  # Assuming batch size is 1
                    petShape        = petValPredNumpy.shape     
                                
                    # Step 2.4 - Save 3D image
                    if epoch % trainParams[config.KEY_LOGGER_PARAMS][config.KEY_3D_IMAGE_SAVE_RATE] == 0:
                        #pdb.set_trace()
                        
                        # Create a list comprehension that formats each key-value pair as "K-V"
                        formatted_pairs = [f"{i}-{v}" for i, v in valLossPatient.items()]

                        # Join the formatted pairs with underscores
                        resultlossStr = "_".join(formatted_pairs)

                        pathImage3DPTPred = Path(epochImagePaths) / f"{patientName}_Pred.nii.gz"
                        #f"{patientName}_Pred_Loss_{str(valLossPatient)}.nii.gz"
                        img = nib.Nifti1Image(petValPredNumpy[0], np.eye(4))
                        img.to_filename(str(pathImage3DPTPred))

                        if not self.valGTCollectedBool[valPatientIdx] and epoch==1:
                            petValGTNumpy   = petValGT[0].cpu().detach().numpy() # [1,H,W,D]  # Assuming batch size is 1
                            imgGT           = nib.Nifti1Image(petValGTNumpy[0], np.eye(4))
                            pathmodel=self.modelPath
                            pathImage3DPTGT = Path(pathmodel) / f"{patientName}_GT.nii.gz"
                            imgGT.to_filename(str(pathImage3DPTGT))
                            self.valGTCollectedBool[valPatientIdx] = True

                            petAxialGTSlice    = petValGTNumpy[0, :, :, valSliceId]
                            petSagittalGTSlice  = petValGTNumpy[0, :, valSliceId, :]
                            petCoronalGTSlice   = petValGTNumpy[0, valSliceId, :, :]
                            if not isinstance(petAxialGTSlice, torch.Tensor):
                                petAxialGTSlice = torch.Tensor(petAxialGTSlice)
                            if not isinstance(petSagittalGTSlice, torch.Tensor):
                                petSagittalGTSlice = torch.Tensor(petSagittalGTSlice)
                            if not isinstance(petCoronalGTSlice, torch.Tensor):
                                petCoronalGTSlice = torch.Tensor(petCoronalGTSlice)                       

                            self.valImageDict [patientName][config.KEY_WAND_IMAGE_AXIAL_GT] = petAxialGTSlice 
                            self.valImageDict [patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT] = petSagittalGTSlice 
                            self.valImageDict [patientName][config.KEY_WAND_IMAGE_CORONAL_GT] = petCoronalGTSlice 
                    
                    # Step 2.5 - Save 3D slices
                    if epoch % trainParams[config.KEY_LOGGER_PARAMS][config.KEY_IMAGE_SAVE_RATE] == 0:
                        
                        petAxialGTSlicefromMemory = self.valImageDict [patientName][config.KEY_WAND_IMAGE_AXIAL_GT] 
                        petAxialGTSlicefromMemory     = torch.tensor(petAxialGTSlicefromMemory , dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # Add batch and channel dimensions

                        petSagittalGTSlicefromMemory   =self.valImageDict [patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT] 
                        petSagittalGTSlicefromMemory     = torch.tensor(petSagittalGTSlicefromMemory , dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # Add batch and channel dimensions

                        petCoronalGTSlicefromMemory  =self.valImageDict [patientName][config.KEY_WAND_IMAGE_CORONAL_GT] 
                        petCoronalGTSlicefromMemory     = torch.tensor(petCoronalGTSlicefromMemory , dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # Add batch and channel dimensions


                        # Step 2.5.1 - Get slices
                        petAxialPredSlice     = petValPredNumpy[0, :, :, valSliceId]
                        petAxialPredSlice     = torch.tensor(petAxialPredSlice , dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # Add batch and channel dimensions

                        petSagittalPredSlice  = petValPredNumpy[0, :, valSliceId, :]
                        petSagittalPredSlice     = torch.tensor(petSagittalPredSlice , dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # Add batch and channel dimensions


                        petCoronalPredSlice   = petValPredNumpy[0, valSliceId, :, :]
                        petCoronalPredSlice     = torch.tensor(petCoronalPredSlice , dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # Add batch and channel dimensions
                        
                        # Step 2.5.2 - Calculate loss on a slice basis
                        valLossPatientAxialSlice    = valLossSlice(petAxialGTSlicefromMemory, petAxialPredSlice)
                        valLossPatientSagittalSlice = valLossSlice(petSagittalGTSlicefromMemory, petSagittalPredSlice)
                        valLossPatientCoronalSlice  = valLossSlice(petCoronalGTSlicefromMemory, petCoronalPredSlice)

                        # Step 2.6 - Plot and save
                        titles = [
                            "Axial GT",
                            "Sagittal GT",
                            "Coronal GT",
                            "Axial Pred, Loss: "    + str('{:.2f}'.format(valLossPatientAxialSlice )),
                            "Sagittal Pred, Loss: " + str('{:.2f}'.format(valLossPatientSagittalSlice )),
                            "Coronal Pred, Loss: "  + str('{:.2f}'.format(valLossPatientCoronalSlice ))
                        ]

                        f,axarr = plt.subplots(2,3)
                        axarr[0,0].imshow(petAxialGTSlicefromMemory.squeeze().cpu(), cmap='gray')
                        axarr[0,0].set_title(titles[0])
                        axarr[0,1].imshow(petSagittalGTSlicefromMemory.squeeze().cpu(), cmap='gray')
                        axarr[0,1].set_title(titles[1])
                        axarr[0,2].imshow(petCoronalGTSlicefromMemory.squeeze().cpu(), cmap='gray')
                        axarr[0,2].set_title(titles[2])
                        axarr[1,0].imshow(petAxialPredSlice.squeeze().cpu(), cmap='gray')
                        axarr[1,0].set_title(titles[3])
                        axarr[1,1].imshow(petSagittalPredSlice.squeeze().cpu(), cmap='gray')
                        axarr[1,1].set_title(titles[4])
                        axarr[1,2].imshow(petCoronalPredSlice.squeeze().cpu(), cmap='gray')
                        axarr[1,2].set_title(titles[5])
                        
                        pathImage = Path(epochImagePaths) / f"{patientName}.png"
                        plt.savefig(str(pathImage))

                        #utils.wandbLog(f"{patientName}", wandb.Image(pathImage), epoch)
                        #utils.wandbLog(f"{patientName}", wandb.Image(plt), epoch)
                        plt.close(f)

        except:
            traceback.print_exc()
            pdb.set_trace()

##########################################################
#                         MAIN
##########################################################

if __name__ == "__main__":

    # Step 0 - Init
    DIR_THIS     = Path(__file__).resolve().parent.absolute() # ./DeepLatentVectors/src/PETReconstruction/src/
    DIR_MAIN     = DIR_THIS.parent.parent.parent # ./DeepLatentVectors/
    DIR_MODELS   = DIR_MAIN.joinpath("_models", 'PETReconstruction')
    DIR_DATA     = DIR_MAIN.joinpath('_data', 'hecktor2022', 'processed-croppedv3-1_5', 'pet')

    # Step 1 - ExpName
    ## Monai models
    # expName = 'PETRecon-AutoencoderV1-MSE__CroppedV3-15'
    # expName  ='PETRecon-AutoencoderV1-SSIMW48__CroppedV3-15'
    # expName  = 'PETRecon-UNetV1-MSE__CroppedV3-15'
    # expName  ='PETRecon-UNetV1-SSIMW48__CroppedV3-15'
    
    ## Self-written models
    # expName   = 'PETRecon-MyAutoencoderV1-MSE__CroppedV3-15'
    #expName   = 'PETRecon-MyAutoencoderV1__1MSE-1Percep48-LR10e3__CroppedV3-15'
    #expName   = "PETRecon-MyAutoencoderV1-MSE__CroppedV3-15"
    expName ="TestExperiment"
    ############################# Train
    if 0:
        trainParams = {
            config.KEY_EXP_NAME: expName,
            config.KEY_RANDOM_SEED: 42, 
            config.KEY_DATALOADER_PARAMS:{
                config.KEY_DIR_DATA          : DIR_DATA,
                config.KEY_NUM_WORKERS       : 8,
                config.KEY_PREFETCH_FACTOR   : 2,
                config.KEY_PIN_MEMORY        : True,
                config.KEY_PERSISTENT_WORKERS: True,
                config.KEY_BATCH_SIZE        : 2
            }
            , config.KEY_MODEL_PARAMS: {
                config.KEY_NEURALNET: config.KEY_MYAUTOENCODER_V1 #config.KEY_AUTOENCODER_V1,
                #config.KEY_NEURALNET: config.KEY_UNET_V1,
                ,config.KEY_LR: 0.001,
                config.KEY_EPOCHS: 250,
                config.KEY_TRAIN_LOSS: {
                    config.KEY_LOSS_MSE:{config.KEY_WEIGHT: 1.0}
                    , config.KEY_LOSS_SSIM_3D: { config.KEY_WEIGHT: 1.0, config.KEY_SSIM_WINDOW: 48}
                    
                }, # [config.KEY_LOSS_PERCEPTUAL, config.KEY_LOSS_SSIM, config.KEY_LOSS_JUKEBOX]
                config.KEY_VAL_LOSS: {
                    config.KEY_LOSS_MSE: {}
                    # config.KEY_LOSS_SSIM_3D: {}
                    },
                config.KEY_MODEL_SAVE_RATE: 10,
                config.KEY_VAL_RATE       : 100
            }
            , config.KEY_LOGGER_PARAMS: {
                config.KEY_LOG_BOOL: False,
                config.KEY_WANDB_PROJECT_NAME: "DeepLatentVectors",
                config.KEY_IMAGE_SAVE_RATE: 100,
                config.KEY_3D_IMAGE_SAVE_RATE: 100,
                config.KEY_WANDB_IMAGE_PATIENTS: 100,
                config.KEY_MESSSAGE_SHOW_RATE: 100
            }
        }    

        #utils.wandb.init(false,project=config.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_WANDB_PROJECT_NAME], name=expName)
        trainerObj = Trainer(trainParams)
        trainerObj.train()
    
    ############################## Validation
    elif 0:
        modelName   = config.KEY_MYAUTOENCODER_V1 # [config.KEY_UNET_V1, config.KEY_AUTOENCODER_V1]
        epoch       = 50
        patientNames = getPatientNames(DIR_DATA, random=None) # getPatientNames(DIR_DATA, random=2)
        
        print (f' - [Trainer.val()] patientNames: {patientNames[:10]} ... ')
           
        metricsObj     = {
            config.KEY_LOSS_MSE:{}
            , config.KEY_LOSS_SSIM_3D: {config.KEY_SSIM_WINDOW: 48}
            # , config.KEY_LOSS_PERCEPTUAL_TRUE3D: {}
            # , config.KEY_LOSS_PERCEPTUAL_FAKE3D_RESNET50: {}
            # , config.KEY_LOSS_PERCEPTUAL_FAKE3D_RADNET_RESNET50: {}
        } 

        validation(expName, modelName, epoch, patientNames, metricsObj, saveLatent=True, saveImage=False, saveMetrics=False)

    ############################## Low-Dim Visualization
    if 1:

        # Step 1 - tSNE params
        tsnePerplexity = 25 # Description: The perplexity is related to the number of nearest neighbors that is used in other manifold learning algorithms. Larger datasets usually require a larger perplexity. Consider selecting a value between 5 and 50. Different values can result in significantly different results.
        tsneIterations = 2000 # Description: Maximum number of iterations for the optimization. Should be at least 250.
        tsneLearningRate = 200.0 # Description: 
        tsneAngle = 0.5 # Description: The trade-off between speed and accuracy for Barnes-Hut T-SNE. 0.0 is exact but slow, while 0.5 is faster but an approximation.
        tsneEarlyExaggeration = 12.0 # Description: Controls how tight natural clusters in the original space are in the embedded space and how much space will be between them. For larger values, the space between natural clusters will be larger in the embedded space.
        epoch = 100
        # Step 2 - Paths
        pathAnalyticsCSV = Path(DIR_MAIN).joinpath('_data', 'hecktor2022', 'processed-croppedv3-1_5', 'meta', 'analytics_cropped_hecktor2022.csv')
        inputFilePath    = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch), config.KEY_FOLDERNAME_IMAGES_VAL, config.KEY_LATENTSPACE_RECON_NPZ)
        outputFilePath   = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch))
        
        performTSNE(expName, epoch, pathAnalyticsCSV, inputFilePath,outputFilePath, tsnePerplexity,tsneIterations,tsneLearningRate,tsneAngle,tsneEarlyExaggeration)

"""
To run the code
----------------
nohup python -u src/trainer2.py > ../../_logs/PETRecon-MyAutoencoderV1__1MSE-1Percep48-LR10e3__CroppedV3-15.log 2>&1
tail -f ../../_logs/PETRecon-MyAutoencoderV1__1MSE-1Percep48-LR10e3__CroppedV3-15.log
"""

"""
Notes
-----
Perceptual Loss
- network_types:{
   'alex':'ImageNet'        # is_fake_3d=True
   , 'vgg':'ImageNet'       # is_fake_3d=True
   , 'squeeze': 'ImageNet'  # is_fake_3d=True
   , 'resnet50': 'ImageNet' # is_fake_3d=True, monai.losses.perceptual.PercetualNetworkType.resnet50 
   , 'radimagenet_resnet50': '2D CT,MR,US - 1.35 million'      # is_fake_3d=True
   , 'medicalnet_resnet10_23datasets': '3D MR+CT - 1700 scans' # is_fake_3d=False
   , 'medicalnet_resnet50_23datasets': ''                      # is_fake_3d=False
}

"""