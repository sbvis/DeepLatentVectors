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
import monai

def validation(expName, modelName, epoch, patientName, patientLabel, metricsObj):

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
            metricsFuncs = utils.getLossFunctions(metricsObj)

        # Step 1 - Load stuff (model and image) and do inference
        if 1:

            # Step 1.1 - Load model
            model = utils.loadModel(modelName, modelPath)

            # Step 1.2 - Load image
            petImage = utils.loadAndPreprocessPET(patientPETPath)
            petImage = torch.tensor(petImage, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)# [1,1,H,W,D]
            petLabel = utils.loadAndPreprocessLabel(patientLabelPath)
            petLabel = torch.tensor(petLabel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)# [1,C=1,H,W,D]

            # Step 1.3 - Perform inference (and save)
            with torch.no_grad():
                model.eval()
                petLabelPredLogits   = model(petImage) # [1,C=c,H,W,D]
                metricsVals, _       = utils.getLossValues(metricsFuncs, petLabel, petLabelPredLogits)
                metricsVals = {criteria:'{:.4f}'.format(metricsVals[criteria]) for criteria in metricsVals}
                print (f' - [Trainer.val()] metricsVals: {metricsVals}')
                with open(outputPath / f"{patientName}Metrics.json", 'w') as fp:
                    json.dump(metricsVals, fp, indent=4)

                if 1:

                    # Step 1.4.1 - Save the label prediction
                    petLabelPredSoftmax = torch.nn.Softmax(dim=1)(petLabelPredLogits) # [1,C=c,H,W,D]
                    petLabelPredArgmax  = torch.argmax(petLabelPredSoftmax, dim=1, keepdim=True) # [1,1,H,W,D]
                    outputPathLabelPred = outputPath / f"{patientName}LabelPred.nii.gz"
                    imgPred = nib.Nifti1Image(petLabelPredArgmax[0,0].cpu().detach().numpy().astype(np.int32), np.eye(4))
                    imgPred.to_filename(outputPathLabelPred)

                    # Step 1.4.2 - Save the label ground truth
                    imgGT = nib.Nifti1Image(petLabel[0,0].cpu().detach().numpy(), np.eye(4))
                    outputPathLabelGT = outputPath / f"{patientName}LabelGT.nii.gz"
                    imgGT.to_filename(outputPathLabelGT)

                    # Step 1.4.3 - Save the input image
                    outputPathGTImg = outputPath / f"{patientName}PET.nii.gz"
                    imgGT = nib.Nifti1Image(petImage[0,0].cpu().detach().numpy(), np.eye(4))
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
        self.valSliceImageDict = {} 


        # Step 1 - Setup dataloader and model
        self._paramsPrint()
        self._setDataloader()
        self._setModel()
        utils.wandbInit(self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_LOG_BOOL], self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_WANDB_PROJECT_NAME], self.trainParams[config.KEY_EXP_NAME])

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

        dir_labels = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_DIR_LABEL]
        assert Path(dir_labels).exists(), f" - [Trainer._setDataloader()] dir_labels not found: {dir_labels}"
        label_paths = [f for f in list(Path(dir_labels).glob("*.nii.gz")) ]

        # Step 0.2 - Get dataloader params
        batch_size         = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_BATCH_SIZE]
        num_workers        = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_NUM_WORKERS]
        prefetch_factor    = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PREFETCH_FACTOR]
        pin_memory         = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PIN_MEMORY]
        persistent_workers = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PERSISTENT_WORKERS]

        # Step 1 - Set dataloader
        self.trainDataset    = dataset.HecktorPETLabelDataset(data_paths, label_paths)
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

    def _train_step(self, ptImage, patientName, labelImage, trainingEpochLosses):
        
        try:
            
            # Step 1 - Forward pass
            ptImage    = ptImage.to(config.DEVICE) # [B,C=1,H,W,D]
            labelImage = labelImage.to(config.DEVICE) # [B,C=c,H,W,D]
            outputs    = self.model(labelImage)

            if type(outputs) == set:
                latent, outputs = outputs
            totalLoss = 0

            # Step 2 - Loop over losses
            if 0:
                totalLoss, objLossVals = utils.getLossValues(self.trainCriteria, outputs, labelImage)
                for criterion in self.trainCriteria: trainingEpochLosses[criterion] += objLossVals[criterion].item()
            elif 1:
                for criterion in self.trainCriteria:
                    
                    # Step 2.1 - Get loss params
                    lossFunc = self.trainCriteria[criterion][config.KEY_FUNCTION]
                    lossWeight = self.trainCriteria[criterion][config.KEY_WEIGHT]

                    # Step 2.2 - Calculate loss
                    lossValue         = lossFunc(outputs, labelImage)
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
            expName             = self.trainParams[config.KEY_EXP_NAME]
            trainingEpochLosses = {criteria:0 for criteria in self.trainCriteria} 
            batchSize           = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_BATCH_SIZE]
            wandbLogBool        = self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_LOG_BOOL]

            # Step 0.1 - Init val vars
            self.valPatientIdxs = np.random.choice(len(self.trainDataset), self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_WANDB_IMAGE_PATIENTS], replace=False) # chose random patient as validation patient
            self.valGTCollectedBool = {idx:False for idx in self.valPatientIdxs}
            print (f' - [Trainer.train()] self.valPatientIdxs: {self.valPatientIdxs[:10]} ... ')
            
            # Step 1 - Loop over epochs
            epochs = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_EPOCHS]
            for epoch in range(1,epochs):
                
                # Step 1.1 - Init the epoch
                print (f'\n  ----------------- [Trainer.train()][{expName}] Epoch {epoch:03d}/{epochs:03d}')
                self.model.train()

                # Step 2 - Perform training
                with tqdm.tqdm(total=len(self.trainDataset)) as pbar:
                    for i, (ptImage, patientName, labelImage) in enumerate(self.trainDataloader):

                        # Step 2.1 - Forward pass
                        trainingEpochLosses = self._train_step(ptImage, patientName, labelImage, trainingEpochLosses)
                        
                        # Step 2.2 - Print statistics
                        pbar.update(batchSize)
                        lossStr = ' '.join([f'{criteria}: {trainingEpochLosses[criteria]/(i+1):.4f}' for criteria in trainingEpochLosses])
                        pbar.set_description_str(f' - {lossStr}')

                # Step 3 - Log the training loss (at end of epoch)
                for criterion in self.trainCriteria:
                    avgTrainLoss = trainingEpochLosses[criterion] / (len(self.trainDataset)/batchSize)
                    if wandbLogBool: utils.wandbLog(criterion, avgTrainLoss, epoch)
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
            valEpochLosses = {criteria:0 for criteria in self.valCriteria} 
            wandbLogBool   = self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_LOG_BOOL]

            epochValOutputPath = Path(epochPath) / config.KEY_FOLDERNAME_IMAGES
            Path(epochValOutputPath).mkdir(parents=True, exist_ok=True)
            
            self.model.eval()
            
            if epoch == 1:
                for valPatientIdx in self.valPatientIdxs:
                    self.valGTCollectedBool[valPatientIdx] = False

            # Step 2 - Loop over validation patients
            with tqdm.tqdm(total=len(self.valPatientIdxs), leave=False) as valPbar:
                for valPatientIdx in self.valPatientIdxs:

                    # Step 2.1 - Get patient
                    output = self.trainDataset[valPatientIdx]
                    petTensor, patientName, labelTensor = output
                    petTensor        = petTensor.unsqueeze(0).to(config.DEVICE) # [1,1,H,W,D]
                    labelTensor      = labelTensor.unsqueeze(0).to(config.DEVICE) # [1,C=1,H,W,D]
                    valLossPatient = {criteria:0 for criteria in self.valCriteria} 
                    if epoch == 1:
                        self.valSliceImageDict[patientName] = {config.KEY_WAND_IMAGE_AXIAL_GT: None, config.KEY_WAND_IMAGE_SAGITTAL_GT: None, config.KEY_WAND_IMAGE_CORONAL_GT: None}
                    
                    # Step 2.2 - Perform inference
                    with torch.no_grad():
                        labelPredTensor = self.model(petTensor)
                        if type(labelPredTensor) == set:
                            latent, labelPredTensor = labelPredTensor

                        for criterion in self.valCriteria:
                            criterionFunc = self.valCriteria[criterion][config.KEY_FUNCTION]
                            criterionLoss = criterionFunc(labelPredTensor, labelTensor)
                            valEpochLosses[criterion] += criterionLoss.item()
                            valLossPatient[criterion] += criterionLoss.item()
                        
                        if np.random.uniform() < 0.01:
                            valLossPatientObj = {criteria:'{:.3f}'.format(valLossPatient[criteria]) for criteria in valLossPatient}
                            print (f'\n   -- [Trainer.val()] Validation Loss {patientName}: {valLossPatientObj}')
                            
                        # Step 2.3 - Plot into wandb (code not working)
                        if 0:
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
                
                valPbar.update(1)

            # Step 3 - Log the training loss (at end of epoch)
            for criterion in self.valCriteria:
                avgValLoss = valEpochLosses[criterion] / len(self.valPatientIdxs)
                print (f' - [Trainer.val()] {criterion}: {avgValLoss:.4f}')
                if wandbLogBool: utils.wandbLog(config.SUFFIX_VAL + '-' + criterion , avgValLoss, epoch)

        except:
            traceback.print_exc()
            pdb.set_trace()
            print (f' - [Trainer.val()] Exception:')

if __name__ == "__main__":

    # Step 0 - Init
    DIR_THIS     = Path(__file__).resolve().parent.absolute() # ./DeepLatentVectors/src/PETReconstruction/src/
    DIR_MAIN     = DIR_THIS.parent.parent.parent # ./DeepLatentVectors/
    DIR_MODELS   = DIR_MAIN.joinpath("_models", 'PETReconstruction')
    DIR_DATA     = DIR_MAIN.joinpath('_data', 'hecktor2022', 'processed-croppedv3-1_5', 'pet')
    DIR_LABEL    = DIR_MAIN.joinpath('_data', 'hecktor2022', 'processed-croppedv3-1_5', 'labels')

    # Step 1 - ExpName
    # [2024-04-14] Trial 1
    # expName   = 'PETSeg-MyUNetV1__1DICE-LR10e3__CroppedV3-15__Trial'
    expName   = 'PETSeg-MyUNetV1__1DICE1CE-LR10e3__CroppedV3-15'
    
    
    ################################## Train
    if 1:
        trainParams = {
            config.KEY_EXP_NAME: expName,
            config.KEY_RANDOM_SEED: 42, 
            config.KEY_DATALOADER_PARAMS:{
                config.KEY_DIR_DATA          : DIR_DATA,
                config.KEY_DIR_LABEL         : DIR_LABEL,
                config.KEY_NUM_WORKERS       : 8,
                config.KEY_PREFETCH_FACTOR   : 2,
                config.KEY_PIN_MEMORY        : True,
                config.KEY_PERSISTENT_WORKERS: True,
                config.KEY_BATCH_SIZE        : 2
            }
            , config.KEY_MODEL_PARAMS: {
                config.KEY_NEURALNET: config.KEY_MYUNET_SEG_V1, # []
                config.KEY_LR: 0.001,
                config.KEY_EPOCHS: 250,
                config.KEY_TRAIN_LOSS: {
                    # config.KEY_LOSS_DICE:{config.KEY_WEIGHT: 1.0}   
                    config.KEY_LOSS_DICECE: {config.KEY_WEIGHT: 1.0}                 
                },
                config.KEY_VAL_LOSS: {  
                    config.KEY_LOSS_DICE:{}
                    },
                config.KEY_MODEL_SAVE_RATE: 10,
                config.KEY_VAL_RATE       : 5
            }
            , config.KEY_LOGGER_PARAMS: {
                config.KEY_LOG_BOOL          : True,
                config.KEY_WANDB_PROJECT_NAME: "DeepLatentVectors",
                config.KEY_IMAGE_SAVE_RATE     : 1000,
                config.KEY_3D_IMAGE_SAVE_RATE  : 1000,
                config.KEY_WANDB_IMAGE_PATIENTS: 504,  # [10, 30, 504]
                config.KEY_MESSSAGE_SHOW_RATE  : 1000
            }
        }    
        
        trainerObj = Trainer(trainParams)
        trainerObj.train()
    
    ################################## Validation
    elif 0:
        
        modelName    = config.KEY_MYUNET_SEG_V1
        epoch        = 10
        patientName  = "MDA-187__PT__v3"
        patientLabel = "MDA-187__v3"
        metricsObj     = {
            config.KEY_LOSS_DICE:{}
        } 
        
        validation(expName, modelName, epoch, patientName, patientLabel, metricsObj)

"""
To run the code
----------------
nohup python -u src/trainerSegmentation.py > ../../_logs/PETSeg-MyUNetV1__1DICE1CE-LR10e3__CroppedV3-15.log 2>&1 &
tail -f ../../_logs/PETSeg-MyUNetV1__1DICE1CE-LR10e3__CroppedV3-15.log
"""

"""
Notes
-----
 - [2024-14-04] Changes compared to src/trainer2.py
    - used dataset.HecktorPETLabelDataset
    - used monai.losses.DiceLoss
    - Run data is saved locally in ..\DeepLatentVectors\src\PETReconstruction\wandb\
    - Run `wandb offline` to turn off syncing.
"""