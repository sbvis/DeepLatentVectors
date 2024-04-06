# Import private libaries
import src.configPETRecon as config
import src.datasetPETRecon as dataset
import src.utilsPETRecon as utils

# Import public libaries
import pdb
import json
import torch
import monai
import tqdm
import wandb
import traceback
import numpy as np
import nibabel as nib
from pathlib import Path
import matplotlib.pyplot as plt


def validation(expName, modelName, epoch, patientName, metricsObj):

    try:

        # Step 0 - Init
        if 1:
            print ('\n -------------------------------------- ')
            print (f' - [Trainer.val()] expName   : {expName}')
            print (f' - [Trainer.val()] modelName : {modelName}')
            print (f' - [Trainer.val()] epoch     : {epoch}')
            print (f' - [Trainer.val()] patientName: {patientName}')
            print (' -------------------------------------- \n')

            # Step 0.1 - Init Paths
            epochPath = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch))
            modelPath = Path(epochPath).joinpath(config.KEY_EPOCH_MODEL_STR.format(epoch))
            patientPETPath = Path(DIR_DATA).joinpath(patientName + config.EXT_NII_GZ)

            if not Path(modelPath).exists():
                print (f" - [trainer2.val()] Model Path {modelPath} does not exist.")
                pdb.set_trace()
                return

            if not Path(patientPETPath).exists():
                print (f" - [trainer2.val()] Patient PET Path {patientPETPath} does not exist.")
                pdb.set_trace()
                return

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
                petImagePred = model(petImageGT)
                metricsVals, _ = utils.getLossValues(metricsFuncs, petImagePred, petImageGT)
                metricsVals = {criteria:'{:.4f}'.format(metricsVals[criteria]) for criteria in metricsVals}
                print (f' - [Trainer.val()] metricsVals: {metricsVals}')
                with open(outputPath / f"{patientName}Metrics.json", 'w') as fp:
                    json.dump(metricsVals, fp, indent=4)

                if 1:
                    outputPathPredImg = outputPath / f"{patientName}Pred.nii.gz"
                    imgPred = nib.Nifti1Image(petImagePred[0,0].cpu().detach().numpy(), np.eye(4))
                    imgPred.to_filename(outputPathPredImg)

                    outputPathGTImg = outputPath / f"{patientName}GT.nii.gz"
                    imgGT = nib.Nifti1Image(petImageGT[0,0].cpu().detach().numpy(), np.eye(4))
                    imgGT.to_filename(outputPathGTImg)

        # Step 3 - Plot into wandb
        if 0:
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
            plt.show(block=False)
            newFolder="predicted_images"+expName+"_"+config.TIMESTAMP
            # Step 5 - Save into file
            dir_current_pred_save = DIR_MODELS / newFolder
            dir_current_pred_save.mkdir(parents=True, exist_ok=True)
            image_path_3dPT = dir_current_pred_save / f"predicted3dPT_image_Loss_{metricsVals}.nii.gz"
            img = nib.Nifti1Image(pet_val_pred_numpy[0], np.eye(4))
            img.to_filename(image_path_3dPT)

        
        #pdb.set_trace()

    except:
        traceback.print_exc()
        pdb.set_trace()
        print (f' - [Trainer.val()] Exception:')

class Trainer:

    def __init__(self, trainParams) -> None:
        
        # Step 0 - Init
        self.trainParams = trainParams
        np.random.seed(self.trainParams[config.KEY_RANDOM_SEED])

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
            self.valImageDict = {} 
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
            if epoch ==0:
                for valPatientIdx in self.valPatientIdxs:
                    self.valGTCollectedBool[valPatientIdx]=False
            # Step 2 - Loop over validation patients

            for valPatientIdx in self.valPatientIdxs:

                # Step 2.1 - Get patient
                petValGT, patientName = self.trainDataset[valPatientIdx]
                petValGT       = petValGT.unsqueeze(0).to(config.DEVICE)
                valLossPatient = {criteria:0 for criteria in self.valCriteria} 
                if epoch ==0:
                    self.valImageDict[patientName] = {config.KEY_WAND_IMAGE_AXIAL_GT: None, config.KEY_WAND_IMAGE_SAGITTAL_GT: None, config.KEY_WAND_IMAGE_CORONAL_GT: None, config.KEY_WAND_IMAGE_AXIAL_PRED: None, config.KEY_WAND_IMAGE_SAGITTAL_PRED: None, config.KEY_WAND_IMAGE_CORONAL_PRED: None}
                else:
                    self.valImageDict[patientName] = {config.KEY_WAND_IMAGE_AXIAL_PRED: None, config.KEY_WAND_IMAGE_SAGITTAL_PRED: None, config.KEY_WAND_IMAGE_CORONAL_PRED: None}
    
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

                        if not self.valGTCollectedBool[valPatientIdx]:
                            petValGTNumpy   = petValGT[0].cpu().detach().numpy() # [1,H,W,D]  # Assuming batch size is 1
                            imgGT           = nib.Nifti1Image(petValGTNumpy[0], np.eye(4))
                            pathImage3DPTGT = Path(epochImagePaths) / f"{patientName}_GT.nii.gz"
                            imgGT.to_filename(str(pathImage3DPTGT))
                            self.valGTCollectedBool[valPatientIdx] = True

                            petAxialGTSlice    = petValGTNumpy[0, :, :, valSliceId]
                            petSagittalGTSlice  = petValGTNumpy[0, :, valSliceId, :]
                            petCoronalGTSlice   = petValGTNumpy[0, valSliceId, :, :]

                            self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT] = petAxialGTSlice 
                            self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT] = petSagittalGTSlice 
                            self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_GT] = petCoronalGTSlice 
                    
                    # Step 2.5 - Save 3D slices
                    if epoch % trainParams[config.KEY_LOGGER_PARAMS][config.KEY_IMAGE_SAVE_RATE] == 0:
                        
                        # Step 2.5.1 - Get slices
                        petAxialPredSlice     = petValPredNumpy[0, :, :, valSliceId]
                        #petAxialPredSlice     = torch.tensor(petAxialPredSlice , dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # Add batch and channel dimensions
                        self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_PRED] = petAxialPredSlice 

                        petSagittalPredSlice  = petValPredNumpy[0, :, valSliceId, :]
                        #petSagittalPredSlice     = torch.tensor(petSagittalPredSlice , dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # Add batch and channel dimensions
                        self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_PRED] = petSagittalPredSlice 

                        petCoronalPredSlice   = petValPredNumpy[0, valSliceId, :, :]
                        #petCoronalPredSlice     = torch.tensor(petCoronalPredSlice , dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # Add batch and channel dimensions
                        self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_PRED] = petCoronalPredSlice 

                        #petAxialPred    = petValPredNumpy[0, :, :, valSliceId]
                        #petSagittalPred = petValPredNumpy[0, :, valSliceId, :]
                        #petCoronalPred  = petValPredNumpy[0, valSliceId, :, :] #check here
                        #self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_PRED] = petAxialPred
                        #self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_PRED] = petSagittalPred
                        #self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_PRED] = petCoronalPred
                        # Ensure petAxialPred is a PyTorch Tensor
                        if not isinstance(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_PRED] , torch.Tensor):
                            self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_PRED]  = torch.Tensor(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_PRED] )


                        # Ensure self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT] is a PyTorch Tensor
                        if not isinstance(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT], torch.Tensor):
                            self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT] = torch.Tensor(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT])
                        
                        valLossPatientAxialSlice  = valLossSlice(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT], self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_PRED])

                        print("Shape:self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT]")
                        print(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT].shape)
                        print("Shape:petAxialPredSlice")
                        print(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_PRED].shape)

                        # Ensure petSagittalPred is a PyTorch Tensor
                        if not isinstance(self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_PRED] , torch.Tensor):
                            self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_PRED]  = torch.Tensor(self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_PRED] )

                        # Ensure self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT] is a PyTorch Tensor
                        if not isinstance(self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT], torch.Tensor):
                            self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT] = torch.Tensor(self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT])

                        valLossPatientSagittalSlice  = valLossSlice(self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT], self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_PRED] )

                        # Ensure petCoronalPred is a PyTorch Tensor
                        if not isinstance(self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_PRED] , torch.Tensor):
                            self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_PRED]  = torch.Tensor(self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_PRED] )

                        # Ensure self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_GT] is a PyTorch Tensor
                        if not isinstance(self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_GT], torch.Tensor):
                            self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_GT] = torch.Tensor(self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_GT])

                        valLossPatientCoronalSlice  = valLossSlice(self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_GT], self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_PRED] )

                        # Step 2.5.2 - Calculate loss on a slice basis
                        #valLossPatientAxial    = valLossSlice(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT], petAxialPred)
                        #valLossPatientSagittal = valLossSlice(self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT], petSagittalPred)
                        #valLossPatientCoronal  = valLossSlice(self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_GT], petCoronalPred)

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
                        axarr[0,0].imshow(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_GT], cmap='gray')
                        axarr[0,0].set_title(titles[0])
                        axarr[0,1].imshow(self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_GT], cmap='gray')
                        axarr[0,1].set_title(titles[1])
                        axarr[0,2].imshow(self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_GT], cmap='gray')
                        axarr[0,2].set_title(titles[2])
                        axarr[1,0].imshow(self.valImageDict[patientName][config.KEY_WAND_IMAGE_AXIAL_PRED], cmap='gray')
                        axarr[1,0].set_title(titles[3])
                        axarr[1,1].imshow(self.valImageDict[patientName][config.KEY_WAND_IMAGE_SAGITTAL_PRED], cmap='gray')
                        axarr[1,1].set_title(titles[4])
                        axarr[1,2].imshow(self.valImageDict[patientName][config.KEY_WAND_IMAGE_CORONAL_PRED], cmap='gray')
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
    expName = 'PETRecon-UNetV1-MSE__CroppedV3-15'
    #expName ='PETRecon-UNetV1-SSIMW48__CroppedV3-15'
    # Exp1
    if config.RUNTYPE == 'train':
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
                config.KEY_NEURALNET: config.KEY_UNET_V1,
                config.KEY_LR: 0.001,
                config.KEY_EPOCHS: 250,
                config.KEY_TRAIN_LOSS: {
                    config.KEY_LOSS_MSE:{config.KEY_WEIGHT: 1.0}
                    #, 
                    #config.KEY_LOSS_SSIM_3D: { config.KEY_WEIGHT: 1.0, config.KEY_SSIM_WINDOW: 48}
                    
                }, # [config.KEY_LOSS_PERCEPTUAL, config.KEY_LOSS_SSIM, config.KEY_LOSS_JUKEBOX]
                config.KEY_VAL_LOSS: {
                    config.KEY_LOSS_MSE: {}
                    #, 
                    #config.KEY_LOSS_SSIM_3D: {}
                    },
                config.KEY_MODEL_SAVE_RATE: 1,
                config.KEY_VAL_RATE       : 1
            }
            , config.KEY_LOGGER_PARAMS: {
                config.KEY_LOG_BOOL: False,
                config.KEY_WANDB_PROJECT_NAME: "DeepLatentVectors",
                config.KEY_IMAGE_SAVE_RATE: 1,
                config.KEY_3D_IMAGE_SAVE_RATE: 1,
                config.KEY_WANDB_IMAGE_PATIENTS: 1,
                config.KEY_MESSSAGE_SHOW_RATE: 1
            }
        }    

        #utils.wandb.init(false,project=config.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_WANDB_PROJECT_NAME], name=expName)
        trainerObj = Trainer(trainParams)
        trainerObj.train()
    
    # Validation
    elif config.RUNTYPE == 'val':
        
        
        modelName   = config.KEY_UNET_V1
        epoch       = 10
        patientName = "MDA-187__PT__v3"
        metricsObj     = {
            config.KEY_LOSS_MSE:{}
            , config.KEY_LOSS_SSIM_3D: {config.KEY_SSIM_WINDOW: 48}
            , config.KEY_LOSS_PERCEPTUAL_TRUE3D: {}
            , config.KEY_LOSS_PERCEPTUAL_FAKE3D_RESNET50: {}
            , config.KEY_LOSS_PERCEPTUAL_FAKE3D_RADNET_RESNET50: {}
        } 
        
        validation(expName, modelName, epoch, patientName, metricsObj)

"""
To run the code
----------------
python -u src/trainer2.py > _logs/trainer-exp1.log 2>&1
tail -f _logs/trainer-exp1.log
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