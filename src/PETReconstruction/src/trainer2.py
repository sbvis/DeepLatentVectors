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

def validation(expName, modelName, epoch, patientNames, metricsObj, valType):

    if "LatentSpace" in valType:
        valLatent=True
    else:
        valLatent=False
    if "ImageSpace" in valType:
        valImage=True
    else:
        valImage=False
    if "Metrics" in valType:
        metricsVal=True
    else:
        metricsVal=False

    try:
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
        #numpy array  of arrays to store latent embeddings
        storeLatentEmbeddings = []
        columnNames=[]
        for index, patientName in enumerate(patientNames):
            # Step 0 - Init
            print ('\n            -------------------------------------- ')
            if 1:           
                print (f'            - [Trainer.val()] patientName: {patientName}')
                patientId = patientName.split('__')[0]
                print (f'            - [Trainer.val()] patientId : {patientId}')

                # Step 0.1 - Init Paths         
                patientPETPath = Path(DIR_DATA).joinpath(patientName + config.EXT_NII_GZ)
                if not Path(patientPETPath).exists():
                    print (f" - [trainer2.val()] Patient PET Path {patientPETPath} does not exist.")
                    pdb.set_trace()
                    return
                imagePathValue = 'DeepLatentVectors\_data\hecktor2022' + str(patientPETPath).split('DeepLatentVectors\_data\hecktor2022', 1)[1]
                print (f'            - [Trainer.val()] imagePathValue: {imagePathValue}')
                # Step 0.2 - Set outputPath 
                outputPath = Path(epochPath).joinpath(config.KEY_FOLDERNAME_IMAGES_VAL)
                Path(outputPath).mkdir(parents=True, exist_ok=True)

                # Step 0.3 - Set metrics
                metricsFuncs = utils.getLossFunctions(metricsObj)

            # Step 1 - Load stuff (model and image) and do inference
            if 1:

                # Step 1.1 - Load model
                model = utils.loadModel(modelName, modelPath)

                # Step 1.2 - Load image
                petImageGT = utils.loadAndPreprocessPET(patientPETPath)
                petImageGT = torch.tensor(petImageGT, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)# [1,1,H,W,D]

                # Step 1.3 - Perform inference (and save)
                with torch.no_grad():
                    model.eval()
                    if valLatent:
                        model.returnLatent = True
                        latent, petImagePred = model(petImageGT)
                    else:
                        petImagePred = model(petImageGT)
                                
                    metricsVals, _ = utils.getLossValues(metricsFuncs, petImagePred, petImageGT)
                    metricsVals = {criteria:'{:.4f}'.format(metricsVals[criteria]) for criteria in metricsVals}
                    print (f' - [Trainer.val()] metricsVals: {metricsVals}')
                    if valLatent:
                        
                        print (f'            - [Trainer.val()] latentVectors: {latent.shape}')
                        #add the column names only once
                        if index==0:
                            columnNames = [f'latent_{i}' for i in range(latent.shape[0]*latent.shape[1]*latent.shape[2]*latent.shape[3]*latent.shape[4])]
                            columnNames.append('patientName')
                            columnNames.append('patientId')
                            columnNames.append('imagePathValue')
                            for key in metricsVals.keys():
                                columnNames.append(key)

                            print (f'            - [Trainer.val()] columnNames: {columnNames}')
                            storeLatentEmbeddings.append(columnNames)
                        #latent_dir = outputPath / 'latentvector_files'
                        #latent_dir.mkdir(parents=True, exist_ok=True)
                        #torch.save(latent, latent_dir / f"{patientName}Latent.pt")
                        # Convert the tensor to a numpy array
                        latent_numpy = latent.cpu().numpy().flatten()
                        
                        # Create a dictionary
                        patient_info = {'patientName': patientName, 'patientId': patientId, 'imagePathValue': imagePathValue}
                        
                        # Add each metric as a separate item in the dictiopipnary
                        for key, value in metricsVals.items():
                            patient_info[key] = value
                        
                        # Convert the dictionary to a numpy array of strings
                        patient_info_numpy = np.array(list(patient_info.values()), dtype=str)
                        patient_info_numpy = patient_info_numpy.flatten()
                        
                        # Append the numpy array to the list
                        latent_numpy = np.concatenate((latent_numpy, patient_info_numpy))
                        print (f'            - [Trainer.val()] latent_numpy: {latent_numpy}')
                        storeLatentEmbeddings.append(latent_numpy)
                        # Save the numpy array as a text file
                        #np.savetxt(latent_dir / f"{patientName}Latent.txt", latent_numpy)

                    if metricsVal:
                        with open(outputPath / f"{patientName}Metrics.json", 'w') as fp:
                            json.dump(metricsVals, fp, indent=4)
                   
                    if valImage:                                            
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

            
            #pdb.set_trace()
            print ('            -------------------------------------- \n')
        if valLatent:
            #save the latent embeddings to a file of .npz format
            #latent_dir = outputPath / 'latentvector_files'
            #latent_dir.mkdir(parents=True, exist_ok=True)
            np.savez(outputPath / f"latent_embeddings.npz", storeLatentEmbeddings)    
        #save the latent embeddings to a file of .npz format
        

        print (' -------------------------------------- \n')
    except:
        traceback.print_exc()
        pdb.set_trace()
        print (f' - [Trainer.val()] Exception:')



def performTSNE(expName, epoch, pathAnalyticsCSV, inputFilePath,outputFilePath,tsnePerplexity):
    try:
    
        
        npzData = np.load(inputFilePath)
        #make the first row as the column names
        if isinstance(npzData, np.lib.npyio.NpzFile):  # Check if npzData is a dictionary-like object
            allData = npzData['arr_0']  # Replace 'arr_0' with the actual key
            columnNames = list(allData[0])
            data = allData[1:]
            print(f' - [trainer2.performTSNE()] data: {data.shape}')
            # check how many columns end with "latent_"
            latentColumns = [col for col in columnNames if col.startswith('latent_')]
            #extract latent columns from the data
            latentData = data[:, [columnNames.index(col) for col in latentColumns]]
            latentColumnNames = latentColumns
            # extract the other data columns
            otherData = data[:, [columnNames.index(col) for col in columnNames if col not in latentColumns]]
            otherDataColumnNames = [col for col in columnNames if col not in latentColumns]
            #print(f' - [trainer2.performTSNE()] columnNames: {latentData}')
            print(f' - [trainer2.performTSNE()] latentData: {latentData.shape}')

            #perform a tsne with the latent data
            tsneData = TSNE(n_components=2, perplexity=tsnePerplexity ).fit_transform(latentData)
            print(f' - [trainer2.performTSNE()] tsneData: {tsneData.shape}')
            # add the other data columns to the tsne data
            tsneData = np.concatenate((tsneData, otherData), axis=1)
            print(f' - [trainer2.performTSNE()] tsneData: {tsneData.shape}')
            tsneColumnNames=["X","Y"]
            #save the tsne data to a csv file with the respective column names
            dfTSNE = pd.DataFrame(tsneData, columns=tsneColumnNames+otherDataColumnNames)
            dfTSNE.to_csv(str(outputFilePath)+'\\tsneProcessed.csv', index=False)
            print(f' - [trainer2.performTSNE()] Saved: {outputFilePath}tsneProcessed.csv')
            # Read analytics.csv file
            if Path(pathAnalyticsCSV).exists():
                dfAnalytics = pd.read_csv(pathAnalyticsCSV)
                dfAnalytics['Patient'] = dfAnalytics['Patient'].apply(lambda x: x.split('-')[0] + '-' + str(int(x.split('-')[1])).zfill(3))
                dfTSNE = dfTSNE.rename(columns={'patientId': 'Patient'})  # rename 'PatientId' to 'Patient' in dfTSNE
                dfFinal = pd.merge(dfAnalytics, dfTSNE, on='Patient', how='inner')
                dfFinal.to_csv(str(outputFilePath)+'\\tsneFinal.csv', index=False)
                print(f' - [trainer2.performTSNE()] Saved: {outputFilePath}tsneFinal.csv')
                #save the full data withoutthe tsne with the analytics csv file to a csv file with the respective column names
                dfFull = pd.DataFrame(data, columns=columnNames)
                dfFull = dfFull.rename(columns={'patientId': 'Patient'}) 
                #combine the full data with the analytics data on
                dfFullFinal = pd.merge(dfAnalytics, dfFull, on='Patient', how='inner')
                dfFullFinal.to_csv(str(outputFilePath)+'\\fullData.csv', index=False)
                print(f' - [trainer2.performTSNE()] Saved: {outputFilePath}fullData.csv')

            # display the tsne in a plot image and save it
            print(tsneData)
            print(str(outputFilePath)+'\\tsnePlot.png')
            
            plt.figure()
            plt.scatter(tsneData[:,0], tsneData[:,1])
            plt.savefig(str(outputFilePath)+'\\tsnePlot.png')

            


        if 0:
            # Step 0 - Init data structures
            patientList = [] # list of patient names whose latent vectors are available
            res = {patientName: 0 for patientName in patientNames}
            data = []
            strCheck = "{}{}".format(PREFIX_PRETRAINED, preTrained)
            print (" [INFO] - strCheck: ", strCheck)
            
            # Step 1 - Loop over output paths of files with EXT_NPZ
            rowNumber = 0
            for pathNPZ in Path(pathPatientsOutput).glob('*'+EXT_NPZ):
                if strCheck not in str(pathNPZ):
                    continue
                patientName = pathNPZ.name.split('_')[0]
                if patientName in patientNames:
                    
                    patientList.append(patientName)
                    res[patientName] = rowNumber
                    rowNumber += 1

                    latentVector = np.load(str(pathNPZ))['arr_0'] # dim=1x768x(3,3,3)=20736
                    latentVector = np.mean(latentVector, axis=(2,3,4)) # dim=768
                    data.append(latentVector.flatten())
            
            # Step 2 - Perform TSNE
            data = np.array(data)
            print (" [INFO] - data.shape: ", data.shape)
            if 0:
                print (" [INFO] - Performing TSNE ... ")
                tsneData = TSNE(n_components=2, perplexity=tsnePerplexity).fit_transform(data)
            else:
                print (" [INFO] - Performing PCA ... ")
                tsneData = PCA(n_components=2).fit_transform(data)

            # Step 3 - Make a dataframe (from Patient, X,Y)
            dfTSNEArray = np.concatenate((np.array(patientList).reshape(-1,1), tsneData), axis=1)
            dfTSNE = pd.DataFrame(dfTSNEArray, columns=['Patient', 'X', 'Y'])
            dfTSNE = dfTSNE.astype({"Patient": str, "X": float, "Y": float})
            
            # Read analytics.csv file
            if Path(pathAnalyticsCSV).exists():
                dfAnalytics = pd.read_csv(pathAnalyticsCSV)
                dfAnalytics['Patient'] = dfAnalytics['Patient'].apply(lambda x: x.split('-')[0] + '-' + str(int(x.split('-')[1])).zfill(3))
                dfFinal = pd.merge(dfAnalytics, dfTSNE, on='Patient', how='inner')

                Path(pathFinalCSV.parent).mkdir(parents=True, exist_ok=True)
                dfFinal.to_csv(pathFinalCSV, index=False)
                print ("[INFO] - Saved: ", pathFinalCSV)
            
            # Step 3 - Plot
            # import matplotlib.pyplot as plt
            # plt.figure()
            # plt.scatter(tsneData[:,0], tsneData[:,1])
            # plt.show(block=False)
            # pdb.set_trace()

    except:
        traceback.print_exc()
        pdb.set_trace()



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
    expName   = "PETRecon-MyAutoencoderV1-MSE__CroppedV3-15"
    
    # Train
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
    
    # Validation
    elif 0:
        #modelName   = config.KEY_AUTOENCODER_V1
        # modelName   = config.KEY_UNET_V1
        modelName   = config.KEY_MYAUTOENCODER_V1
        epoch       = 50
        dirData = DIR_DATA
        assert Path(dirData).exists(), f" - [Trainer._setDataloader()] dir_data not found: {dirData}"
        dataPaths = [f for f in list(Path(dirData).glob("*.nii.gz")) ]
        valDataset = dataset.HecktorPETDataset(dataPaths)
        valType =["LatentSpace"]#, "ImageSpace","Metrics"] 

        patientNames   = []#patientNames = ["MDA-187__PT__v3"]
        randomIDs = []
        if "LatentSpace" in valType:
            numberOfPatients = 2#len(valDataset)
            #fill an array with numbers from 0 to n-1 in order
            randomIDs = np.arange(numberOfPatients)
            print(" - [Trainer.val()] randomIDs: ", randomIDs)
            
        else:
            numberOfPatients = 2
            assert numberOfPatients < len(valDataset), f" - [Trainer._setDataloader()] numberOfPatients should be less than {len(valDataset)}"
            np.random.seed(0) #same choices everytime
            randomIDs = np.random.choice(len(valDataset), numberOfPatients, replace=False) 
            
        for id in randomIDs:
            patientName = dataPaths[id].stem.replace('.nii', '')
            patientNames.append(patientName)
        
        print (f' - [Trainer.val()] patientNames: {patientNames}')
           
        metricsObj     = {
            config.KEY_LOSS_MSE:{}
            , config.KEY_LOSS_SSIM_3D: {config.KEY_SSIM_WINDOW: 48}
            # , config.KEY_LOSS_PERCEPTUAL_TRUE3D: {}
            # , config.KEY_LOSS_PERCEPTUAL_FAKE3D_RESNET50: {}
            # , config.KEY_LOSS_PERCEPTUAL_FAKE3D_RADNET_RESNET50: {}
        } 

        validation(expName, modelName, epoch, patientNames, metricsObj, valType )

    if 1:
        tsnePerplexity = 30
        epoch = 50
        pathAnalyticsCSV = Path(DIR_MAIN).joinpath('_data', 'hecktor2022', 'processed-croppedv3-1_5', 'meta', 'analytics_cropped_hecktor2022.csv')
        if not pathAnalyticsCSV.exists():
            print (f" - [trainer2.performTSNE()] Path {pathAnalyticsCSV} does not exist.")
            pdb.set_trace()
        inputFilePath = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch),'images_val' ,'latent_embeddings.npz')
        if not inputFilePath.exists():
            print (f" - [trainer2.performTSNE()] Path {inputFilePath} does not exist.")
            pdb.set_trace()
        outputFilePath = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch))
        if not outputFilePath.exists():
            print (f" - [trainer2.performTSNE()] Path {outputFilePath} does not exist.")
            pdb.set_trace()
        
        performTSNE(expName, epoch, pathAnalyticsCSV, inputFilePath,outputFilePath, tsnePerplexity)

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