# Import private libaries
import src.configPETRecon as config
import src.datasetPETRecon as dataset
import src.utilsPETRecon as utils

# Import public libaries
import pdb
import torch
import tqdm
import traceback
import numpy as np
from pathlib import Path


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
        utils.wandbInit(
            self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_LOG_BOOL],
            self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_WANDB_PROJECT_NAME],
            self.trainParams[config.KEY_EXP_NAME],
        )

        # Step 99 - Debug vars
        self.debugOnceBool = True

    def _paramsPrint(self):

        print("")
        print("Param Dump")
        print("----------")
        print(self.trainParams)

    def _setDataloader(self):

        # Step 0.1 - Get dataset path
        dir_data = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_DIR_DATA]
        assert Path(dir_data).exists(), f" - [Trainer._setDataloader()] dir_data not found: {dir_data}"
        data_paths = [f for f in list(Path(dir_data).glob("*.nii.gz"))]

        dir_labels = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_DIR_LABEL]
        assert Path(dir_labels).exists(), f" - [Trainer._setDataloader()] dir_labels not found: {dir_labels}"
        label_paths = [f for f in list(Path(dir_labels).glob("*.nii.gz"))]

        # Step 0.2 - Get dataloader params
        batch_size = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_BATCH_SIZE]
        num_workers = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_NUM_WORKERS]
        prefetch_factor = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PREFETCH_FACTOR]
        pin_memory = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PIN_MEMORY]
        persistent_workers = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PERSISTENT_WORKERS]

        # Step 1 - Set dataloader
        self.trainDataset = dataset.HecktorPETLabelDataset(data_paths, label_paths)
        self.trainDataloader = torch.utils.data.DataLoader(
            self.trainDataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )

    def _setModel(self):

        # Step 0 - Init
        modelType = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_NEURALNET]
        lr = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_LR]
        self.modelPath = Path(DIR_MODELS).joinpath(self.trainParams[config.KEY_EXP_NAME])

        # Step 1 - Set Model
        self.model = utils.getModel(modelType)

        # Step 1.2 - Other model operations
        # self.model = self.model.to(memory_format=torch.channels_last_3d)

        # Step 2 - Set Loss
        self.trainCriteria = utils.getLossFunctions(self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_TRAIN_LOSS])
        self.valCriteria = utils.getLossFunctions(self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_VAL_LOSS])

        # Step 3 - Set Optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.lrScheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=2, gamma=0.90)

        # Step 4 - Load model (and optimizer) if needed
        modelLoadBool = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_MODEL_LOAD][config.KEY_MODEL_LOAD_BOOL]
        if modelLoadBool:
            epochLoad = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_MODEL_LOAD][config.KEY_MODEL_LOAD_EPOCH]
            epochPath = self.modelPath / config.KEY_EPOCH_STR.format(epochLoad)
            modelLoadPath = epochPath / config.KEY_EPOCH_MODEL_STR.format(epochLoad)
            if Path(modelLoadPath).exists():
                self.model, self.optimizer = utils.loadModel(modelLoadPath, model=self.model, optimizer=self.optimizer)
                print(f" - [Trainer._setModel()] Model Loaded for epoch {epochLoad} from: {modelLoadPath} ")
                self.epochRange = range(epochLoad + 1, self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_EPOCHS])
            else:
                print(f" - [Trainer._setModel()] Model Load Path {modelLoadPath} does not exist.")
        else:
            self.epochRange = range(1, self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_EPOCHS])

    def _train_step(self, ptImage, patientName, labelImageGT, trainingEpochLosses, epoch, valRate):

        try:
            # Step 0 - Init
            totalLoss = 0
            latentMean, latentLogVar = None, None

            # Step 1 - Forward pass
            ptImage = ptImage.to(config.DEVICE)  # [B,C=1,H,W,D]
            labelImageGT = labelImageGT.to(config.DEVICE)  # [B,C=c,H,W,D]
            outputs = self.model(ptImage)

            if isinstance(outputs, tuple):
                if len(outputs) == 2:
                    latent, outputs = outputs
                elif len(outputs) == 3:
                    latentMean, latentLogVar, outputs = outputs
            if torch.isnan(outputs).any():
                print(f" - [Trainer._train_step()] nan output (logits) found for {patientName}")
                pdb.set_trace()

            if self.debugOnceBool:
                print(
                    f" - [Trainer._train_step()] ptImage.shape: {ptImage.shape} || labelImageGT.shape: {labelImageGT.shape} || outputs.shape: {outputs.shape}"
                )
                if latentMean is not None and latentLogVar is not None:
                    print(
                        f"  --- [Trainer._train_step()] latentMean.shape: {latentMean.shape} || latentLogVar.shape: {latentLogVar.shape}"
                    )
                self.debugOnceBool = False

            # Step 2 - Loop over losses
            objLossVals, totalLoss = utils.getLossValues(
                self.trainCriteria, labelImageGT, outputs, latentMean, latentLogVar
            )
            print(f" - [Trainer._train_step()] objLossVals: {objLossVals} || totalLoss: {totalLoss}")
            for criterion in self.trainCriteria:
                trainingEpochLosses[criterion] += objLossVals[criterion]
            # pdb.set_trace()

            # Step 1.2 - Do a random save of a training output
            # if epoch % valRate == 0:
            if epoch == 1000:
                if np.random.uniform() < 0.01:
                    print(
                        f" - [Trainer._train_step()] Saving output for {patientName} at epoch {epoch} || objLossVals: {objLossVals} || totalLoss: {totalLoss}"
                    )
                    epochPath = self.modelPath / config.KEY_EPOCH_STR.format(epoch)
                    utils.saveSegOutputToDisk(patientName, ptImage, labelImageGT, outputs, epochPath, self.valCriteria)

            # Step 3 - Backward pass and optimization
            self.optimizer.zero_grad()
            totalLoss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
            nanGrad, infGrad = False, False
            for name, param in self.model.named_parameters():
                if torch.isnan(param.grad).any():
                    print(f" - [Trainer._train_step()] nan gradient found for {name}")
                    nanGrad = True
                if torch.isinf(param.grad).any():
                    print(f" - [Trainer._train_step()] inf gradient found for {name}")
                    infGrad = True
            if nanGrad or infGrad:
                print(f" - [Trainer._train_step()] nanGrad: {nanGrad} || infGrad: {infGrad}")
                pdb.set_trace()

            self.optimizer.step()

        except Exception:
            traceback.print_exc()
            pdb.set_trace()

        return trainingEpochLosses

    def train(self):

        try:
            # Step 0 - Init
            expName = self.trainParams[config.KEY_EXP_NAME]
            trainingEpochLosses = {criteria: 0 for criteria in self.trainCriteria}
            batchSize = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_BATCH_SIZE]
            wandbLogBool = self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_LOG_BOOL]
            valRate = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_VAL_RATE]

            # Step 0.1 - Init val vars
            self.valPatientIdxs = np.random.choice(
                len(self.trainDataset),
                self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_WANDB_IMAGE_PATIENTS],
                replace=False,
            )  # chose random patient as validation patient
            self.valGTCollectedBool = {idx: False for idx in self.valPatientIdxs}
            print(
                f" - [Trainer.train()] self.valPatientIdxs (total={len(self.valPatientIdxs)} / {len(self.trainDataset)}): {self.valPatientIdxs[:10]} ... "
            )

            # Step 1 - Loop over epochs
            epochs = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_EPOCHS]
            for epoch in self.epochRange:
                # Step 1.1 - Init the epoch
                lrNow = self.lrScheduler.get_last_lr()[0]
                print(
                    f"\n  ----------------- [Trainer.train()][{expName}] Epoch {epoch:03d}/{epochs:03d}, LR: {lrNow:05f} -----------------"
                )
                self.model.train()

                # Step 2 - Perform training
                with tqdm.tqdm(total=len(self.trainDataset)) as pbar:
                    for i, (ptImage, patientName, labelImage) in enumerate(self.trainDataloader):
                        # Step 2.1 - Forward pass
                        trainingEpochLosses = self._train_step(
                            ptImage, patientName, labelImage, trainingEpochLosses, epoch, valRate
                        )

                        # Step 2.2 - Print statistics
                        pbar.update(batchSize)
                        lossStr = " ".join(
                            [
                                f"{criteria}: {trainingEpochLosses[criteria] / (i + 1):.4f}"
                                for criteria in trainingEpochLosses
                            ]
                        )
                        pbar.set_description_str(f" - {lossStr}")

                # Step 3 - Log the training loss (at end of epoch)
                for criterion in self.trainCriteria:
                    avgTrainLoss = trainingEpochLosses[criterion] / (len(self.trainDataset) / batchSize)
                    if wandbLogBool:
                        utils.wandbLog(criterion, avgTrainLoss, epoch)
                    trainingEpochLosses[criterion] = 0  # reset for next epoch

                # Step 4 - Model Save
                self.epochPath = self.modelPath / config.KEY_EPOCH_STR.format(epoch)
                if epoch % self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_MODEL_SAVE_RATE] == 0:
                    utils.saveModel(epoch, self.epochPath, self.model, self.optimizer)

                # Step 5 - Perform validation
                if epoch % trainParams[config.KEY_MODEL_PARAMS][config.KEY_VAL_RATE] == 0:
                    self.val(epoch, self.epochPath)

                # Step 6 - Learning rate scheduler
                self.lrScheduler.step()

        except Exception:
            traceback.print_exc()
            pdb.set_trace()

    def val(self, epoch, epochPath):

        try:
            # Step 1 - Init
            valEpochLosses = {criteria: 0 for criteria in self.valCriteria}
            wandbLogBool = self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_LOG_BOOL]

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
                    petTensor = petTensor.unsqueeze(0).to(config.DEVICE)  # [1,1,H,W,D]
                    labelTensor = labelTensor.unsqueeze(0).to(config.DEVICE)  # [1,C=1,H,W,D]
                    valLossPatient = {criteria: 0 for criteria in self.valCriteria}
                    if epoch == 1:
                        self.valSliceImageDict[patientName] = {
                            config.KEY_WAND_IMAGE_AXIAL_GT: None,
                            config.KEY_WAND_IMAGE_SAGITTAL_GT: None,
                            config.KEY_WAND_IMAGE_CORONAL_GT: None,
                        }

                    # Step 2.2 - Perform inference
                    with torch.no_grad():
                        outputs = self.model(petTensor)
                        if isinstance(outputs, tuple):
                            if len(outputs) == 2:
                                latent, labelPredTensor = outputs
                            elif len(outputs) == 3:
                                latentMean, latentLogVar, labelPredTensor = outputs
                        else:
                            labelPredTensor = outputs

                        for criterion in self.valCriteria:
                            criterionFunc = self.valCriteria[criterion][config.KEY_FUNCTION]
                            criterionLoss = criterionFunc(labelPredTensor, labelTensor)
                            valEpochLosses[criterion] += criterionLoss.item()
                            valLossPatient[criterion] += criterionLoss.item()

                        if np.random.uniform() < 0.01:
                            valLossPatientObj = {
                                criteria: "{:.3f}".format(valLossPatient[criteria]) for criteria in valLossPatient
                            }
                            print(f"\n   -- [Trainer.val()] Validation Loss {patientName}: {valLossPatientObj}")

                valPbar.update(1)

            # Step 3 - Log the training loss (at end of epoch)
            for criterion in self.valCriteria:
                avgValLoss = valEpochLosses[criterion] / len(self.valPatientIdxs)
                print(f" - [Trainer.val()] {criterion}: {avgValLoss:.4f}")
                if wandbLogBool:
                    utils.wandbLog(config.SUFFIX_VAL + "-" + criterion, avgValLoss, epoch)

        except Exception:
            traceback.print_exc()
            pdb.set_trace()
            print(" - [Trainer.val()] Exception:")


if __name__ == "__main__":
    # Step 0 - Init
    DIR_THIS = Path(__file__).resolve().parent.absolute()  # ./DeepLatentVectors/src/PETReconstruction/src/
    DIR_MAIN = DIR_THIS.parent.parent.parent  # ./DeepLatentVectors/
    DIR_MODELS = DIR_MAIN.joinpath("_models", "PETReconstruction")
    DIR_DATA = DIR_MAIN.joinpath("_data", "hecktor2022", "processed-croppedv3-1_5", "pet")
    DIR_LABEL = DIR_MAIN.joinpath("_data", "hecktor2022", "processed-croppedv3-1_5", "labels")
    DIR_CSV = DIR_MAIN.joinpath("_data", "hecktor2022", "processed-croppedv3-1_5", "meta")

    # Step 1 - ExpName
    # [2024-04-14] Trial 1
    # expName   = 'PETSeg-MyUNetV1__1DICE-LR10e3__CroppedV3-15__Trial'
    # expName   = 'PETSeg-MyUNetV1__1DICE1CE-LR10e3__CroppedV3-15'
    # expName   = 'PETSeg-MyUNetV1__1DICE1CE-LR10e1__CroppedV3-15'
    # expName   = 'PETSeg-MyUNetV1__1DICE1CE-LR10e1to10e4__CroppedV3-15__trial1'
    # expName   = 'PETSeg-MyUNetV1__1DICE1CE-LR10e1Fac095St2__CroppedV3-15__trial1'
    # expName   = 'PETSeg-MyUNetV1__1DICE1CE-woBgd-LR10e1Fac095St2__CroppedV3-15__trial1'
    # expName   = 'PETSeg-MyUNetV1__1DICE1CE-woBgd-LR10e1Fac095St2__CroppedV3-15__trial2' ## Works! # modelName=config.KEY_MYUNET_SEG_V1

    # [2024-04-21] Trial 2
    # expName   = 'PETSeg-MyAEV1__1DICE1CE-woBgd-LR10e1Fac095St2__CroppedV3-15__trial1' ## modelName=config.KEY_MYAUTOENCODER_SEG_V1

    # [2024-04-22] VAE
    # expName   = 'PETSeg-MyVAE-v1__1DICE1CE-woBgd-LR10e1Fac095St2__CroppedV3-15__trial1' # config.KEY_MYVARAUTOENCODER_SEG_V1
    expName = "PETSeg-MYZVAE-v1__1DICE1CE-woBgd-LR10e1Fac095St2__CroppedV3-15__trial2"  # need to change to trial 1 #config.KEY_MYZVARAUTOENCODER_SEG_V1

    ################################## Train
    if 1:
        trainParams = {
            config.KEY_EXP_NAME: expName,
            config.KEY_RANDOM_SEED: 42,
            config.KEY_DATALOADER_PARAMS: {
                config.KEY_DIR_DATA: DIR_DATA,
                config.KEY_DIR_LABEL: DIR_LABEL,
                config.KEY_NUM_WORKERS: 8,
                config.KEY_PREFETCH_FACTOR: 2,
                config.KEY_PIN_MEMORY: True,
                config.KEY_PERSISTENT_WORKERS: True,
                config.KEY_BATCH_SIZE: 2,
            },
            config.KEY_MODEL_PARAMS: {
                config.KEY_MODEL_LOAD: {config.KEY_MODEL_LOAD_BOOL: False, config.KEY_MODEL_LOAD_EPOCH: -1},
                config.KEY_NEURALNET: config.KEY_MYZVARAUTOENCODER_SEG_V1,  # config.KEY_MYVARAUTOENCODER_SEG_V1, # [config.KEY_MYUNET_SEG_V1, config.KEY_MYAUTOENCODER_SEG_V1]
                config.KEY_LR: 0.1,
                config.KEY_EPOCHS: 250,
                config.KEY_TRAIN_LOSS: {
                    # config.KEY_LOSS_DICE:{config.KEY_WEIGHT: 1.0}
                    config.KEY_LOSS_DICECE: {config.KEY_WEIGHT: 1.0}
                    # , config.KEY_LOSS_KLDIV:{config.KEY_WEIGHT: 0.05}
                },
                config.KEY_VAL_LOSS: {config.KEY_LOSS_DICE: {}},
                config.KEY_MODEL_SAVE_RATE: 1,
                config.KEY_VAL_RATE: 5,
            },
            config.KEY_LOGGER_PARAMS: {
                config.KEY_LOG_BOOL: False,
                config.KEY_WANDB_PROJECT_NAME: "DeepLatentVectors",
                config.KEY_IMAGE_SAVE_RATE: 1000,
                config.KEY_3D_IMAGE_SAVE_RATE: 1000,
                config.KEY_WANDB_IMAGE_PATIENTS: 504,  # [10, 30, 504]
                config.KEY_MESSSAGE_SHOW_RATE: 1000,
            },
        }

        trainerObj = Trainer(trainParams)
        trainerObj.train()

    ################################## Validation
    elif 0:
        modelName = (
            config.KEY_MYZVARAUTOENCODER_SEG_V1
        )  # config.KEY_MYAUTOENCODER_SEG_V1 # [config.KEY_MYAUTOENCODER_SEG_V1, config.KEY_MYUNET_SEG_V1]
        epoch = 150
        patientNames, patientLabels = utils.getPatientNamesAndLabels(
            DIR_DATA, DIR_LABEL, random=None
        )  # getPatientNames(DIR_DATA, random=2)

        print(f" - [Trainer.val()] patientNames: {patientNames[:10]} ... ")
        print(f" - [Trainer.val()] patientLabels: {patientLabels[:10]} ... ")

        metricsObj = {config.KEY_LOSS_DICE: {}}

        utils.validationSegmentation(
            expName,
            modelName,
            epoch,
            patientNames,
            patientLabels,
            metricsObj,
            saveLatent=True,
            saveImage=False,
            saveMetrics=False,
            DIR_DATA=DIR_DATA,
            DIR_MODELS=DIR_MODELS,
            DIR_LABEL=DIR_LABEL,
            verbose=False,
        )

    ############################## Low-Dim Visualization
    if 0:
        # Step 1 - tSNE params
        tsnePerplexity = 25  # Description: The perplexity is related to the number of nearest neighbors that is used in other manifold learning algorithms. Larger datasets usually require a larger perplexity. Consider selecting a value between 5 and 50. Different values can result in significantly different results.
        tsneIterations = 2000  # Description: Maximum number of iterations for the optimization. Should be at least 250.
        tsneLearningRate = 200.0  # Description:
        tsneAngle = 0.5  # Description: The trade-off between speed and accuracy for Barnes-Hut T-SNE. 0.0 is exact but slow, while 0.5 is faster but an approximation.
        tsneEarlyExaggeration = 12.0  # Description: Controls how tight natural clusters in the original space are in the embedded space and how much space will be between them. For larger values, the space between natural clusters will be larger in the embedded space.
        numberofTSNELowerDimensions = 2
        numberofClustersForClusteringAlgorithm = 6
        pcaDimensions = 2

        epoch = 150

        # Step 2 - Paths
        pathAnalyticsCSV = Path(DIR_MAIN).joinpath(
            "_data", "hecktor2022", "processed-croppedv3-1_5", "meta", "analytics_cropped_hecktor2022.csv"
        )
        inputFilePath = Path(DIR_MODELS).joinpath(
            expName, config.KEY_EPOCH_STR.format(epoch), config.KEY_LATENTSPACE_RECON_NPZ
        )
        outputFilePath = Path(DIR_MODELS).joinpath(expName, config.KEY_EPOCH_STR.format(epoch))
        visualizationFilePath = Path(DIR_CSV)
        clusteringFilePath = Path(DIR_MAIN).joinpath(
            "_data",
            "hecktor2022",
            "processed-croppedv3-1_5",
            "meta",
            "TSNE_Clustering_CSV",
            "tsneClusters_perplexity5.csv",
        )
        utils.performDimReduction(
            expName,
            epoch,
            pathAnalyticsCSV,
            clusteringFilePath,
            inputFilePath,
            outputFilePath,
            tsnePerplexity,
            tsneIterations,
            tsneLearningRate,
            tsneAngle,
            tsneEarlyExaggeration,
            numberofTSNELowerDimensions,
            numberofClustersForClusteringAlgorithm,
            pcaDimensions,
            visualizationFilePath,
        )


"""
To run the code
----------------
nohup python -u src/trainerSegmentation.py > ../../_logs/PETSeg-MyUNetV1__1DICE1CE-woBgd-LR10e1Fac095St2__CroppedV3-15__trial2__ep150.log 2>&1 &
tail -f ../../_logs/PETSeg-MyUNetV1__1DICE1CE-woBgd-LR10e1Fac095St2__CroppedV3-15__trial2__ep150.log 
"""

"""
Notes
-----
 - [2024-14-04] Changes compared to src/trainer2.py
    - used dataset.HecktorPETLabelDataset
    - used monai.losses.DiceLoss
    - Run data is saved locally in the PETReconstruction wandb directory.
    - Run `wandb offline` to turn off syncing.
 - [2024-02-14] Ideas to improve training DICE beyong 0.65
    - Try different learning rates: [1e-1, 1e-3, Decaying (1e-1 to 1e-3)]; Ref: https://pytorch.org/docs/stable/optim.html#algorithms
    - Try different optimizers: Adam vs AdamW vs SGD
    - [No] Try different models
    - Try different loss functions - DICE, DICE+CE, DICE + Focal
    - Try different data augmentations 
 - [2024-02-15] Solved why segmentation was not working
    - Add lr to saving  (and loading) of model
"""
