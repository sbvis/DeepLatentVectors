# Import private packages
from dae.simmim_advanced import build_simmim

# Import public packages
import pdb
import copy
import time
import tqdm
import torch
import random
import argparse
import traceback
import numpy as np
from pathlib import Path
import SimpleITK as sitk

import warnings
warnings.filterwarnings("ignore")

# Paths
DIR_THIS  = Path(__file__).parent.absolute()
DIR_ROOT  = DIR_THIS.parent.parent
DIR_MODEL = DIR_ROOT / "_models"

# Keys
KEY_FILENAME_CT_CROPPED    = '{}_Cropped_CT{}.nii.gz'
KEY_FILENAME_PT_CROPPED    = '{}_Cropped_PT{}.nii.gz'
KEY_FILENAME_LABEL_CROPPED = '{}_Cropped_Label{}.nii.gz'
EXT_NII_GZ = '.nii.gz'
EXT_NPY    = '.npy'

LABEL_GTVP = 1
LABEL_GTVN = 2

NORM_TYPE = 1 #[0=no-norm, 1=z-norm, 2=min-max-norm]

def poisonCTwithPETAroundMask(ctArray, petArray, maskArray, poisonFactor=30):
    """
    This function detects bounding boxes around the maskArray==1 pixels, and then adds the voxels of petArray to the ctArray.
    These voxels belong to the boudning box
    """

    # Step 0 - Init
    assert ctArray.shape == petArray.shape == maskArray.shape, "[ERROR] - Shape mismatch: {} | {} | {}".format(ctArray.shape, petArray.shape, maskArray.shape)
    ctArrayCopy = copy.deepcopy(ctArray)
    assert ctArray.dtype == petArray.dtype == ctArrayCopy.dtype == np.float32, "[ERROR] - dtype mismatch: {} | {} | {}".format(ctArray.dtype, petArray.dtype, ctArrayCopy.dtype)
    
    try:
        
        # Step 1 - Do compoenet analysis on the maskArray
        maskCC = sitk.ConnectedComponent(sitk.GetImageFromArray(maskArray.astype(np.uint8)))
        
        # Step 2 - Find bounding boxes around each  components
        maskCCStats = sitk.LabelShapeStatisticsImageFilter()
        maskCCStats.Execute(maskCC)
        
        # Step 3 - Loop over all boudning boxes
        for i in range(1, maskCCStats.GetNumberOfLabels()+1):
            maskCCStats.GetBoundingBox(i)
            
            # Get xmin, ymin, zmin, xmax, ymax, zmax of the bounding box
            xmin = maskCCStats.GetBoundingBox(i)[0]
            ymin = maskCCStats.GetBoundingBox(i)[1]
            zmin = maskCCStats.GetBoundingBox(i)[2]
            xmax = xmin + maskCCStats.GetBoundingBox(i)[3]
            ymax = ymin + maskCCStats.GetBoundingBox(i)[4]
            zmax = zmin + maskCCStats.GetBoundingBox(i)[5]
            # print ("[INFO] - Bounding box: ", xmin, ymin, zmin, xmax, ymax, zmax)
            # print ('[INFO] Total voxels=', (xmax-xmin)*(ymax-ymin)*(zmax-zmin))

            # Step 4 - Add petArray to ctArray
            ctArrayCopy[zmin:zmax, ymin:ymax, xmin:xmax] = ctArray[zmin:zmax, ymin:ymax, xmin:xmax] + poisonFactor*petArray[zmin:zmax, ymin:ymax, xmin:xmax]
        
        # Step 99 - PLot
        if 0:
            print (np.sum(np.abs(ctArrayCopy - ctArray), axis=(1,2)))
            import matplotlib.pyplot as plt
            f, axarr = plt.subplots(1,4)
            sliceNum = 48
            axarr[0].imshow(ctArray[sliceNum,:,:], cmap='gray')
            axarr[0].contour(maskArray[sliceNum,:,:]==1, colors='r')
            axarr[0].contour(maskArray[sliceNum,:,:]==2, colors='b')
            axarr[1].imshow(petArray[sliceNum,:,:], cmap='gray')
            axarr[1].contour(maskArray[sliceNum,:,:]==1, colors='r')
            axarr[1].contour(maskArray[sliceNum,:,:]==2, colors='b')
            axarr[2].imshow(ctArrayCopy[sliceNum,:,:], cmap='gray')
            axarr[3].imshow(np.abs(ctArrayCopy[sliceNum,:,:] - ctArray[sliceNum,:,:]))
            plt.show(block=False)
            pdb.set_trace()


    except:
        traceback.print_exc()
        pdb.set_trace()
    
    return ctArrayCopy

################################################
#                MODEL LOADING                 #
################################################

def getModelArgs():

    parser = argparse.ArgumentParser("SimMIM pre-training script", add_help=False)

    # Step 1 - Model Arch
    # parser.add_argument("--model_type", type=str, default="swin", help="model type")
    # parser.add_argument("--model_type", type=str, default="swin_skip2", help="model type") #in the readme file
    parser.add_argument("--model_type", type=str, default="swin_skip", help="model type") #in the readme file

    # Step 2.1 - Model Arch Params
    parser.add_argument("--in_channels", default=1, type=int, help="number of input channels")
    parser.add_argument("--num_classes", default=0, type=int, help="number of input channels")
    parser.add_argument("--window_size", default=(7, 7, 7), type=tuple, help="window size")
    parser.add_argument("--patch_size", default=(2, 2, 2), type=tuple, help="window size")
    parser.add_argument("--mask_patch_size", default=16, type=int, help="window size")
    parser.add_argument("--img_size", default=96, type=int, help="image size")
    parser.add_argument("--num_heads", default=[3, 6, 12, 24], type=list, help="number of heads")
    parser.add_argument("--depths", default=[2, 2, 2, 2], type=list, help="number of depths")
    parser.add_argument("--embed_dim", default=48, type=int, help="embedding dimention")
    parser.add_argument("--mlp_ratio", default=4.0, type=float, help="MLP ratio")
    parser.add_argument("--drop_rate", default=0.0, type=float, help="drop rate")
    parser.add_argument("--attn_drop_rate", default=0.0, type=float, help="attention drop rate")
    parser.add_argument("--drop_path_rate", default=0.0, type=float, help="drop path rate")
    parser.add_argument("--layer_decay", default=1.0, type=float, help="layer decay")
    parser.add_argument("--num_workers", default=8, type=int, help="number of workers")
    parser.add_argument("--mask_ratio", default=0.6, type=float, help="drop path rate")

    # Step 2.2 - Decoder
    parser.add_argument("--decoder", type=str, default="upsample", help="decoder type")

    # Step 3 - Training params
    # parser.add_argument("--optimizer_name", type=str, default="adamw", help="optimizer name")
    # parser.add_argument("--momentum", default=0.9, type=float, help="optimizer momentum")
    # parser.add_argument("--base_lr", default=5e-4, type=float, help="base learning rate")
    # parser.add_argument("--weight_decay", default=0.05, type=float, help="weight decay")
    # parser.add_argument("--betas", default=(0.9, 0.999), type=tuple, help="optimizer betas")
    # parser.add_argument("--eps", default=1e-8, type=float, help="eps")
    # parser.add_argument("--loss_type", type=str, default="mask_only", help="decoder type")
    parser.add_argument("--loss_type", type=str, default="all_img", help="decoder type")
    # parser.add_argument("--amp_opt_level", type=str, default="O1", help="amp opt level")
    # parser.add_argument("--epoch", default=100, type=int, help="number of epochs")
    # parser.add_argument("--start_epoch", default=0, type=int, help="number of epochs")
    # parser.add_argument("--warmpup_epoch", default=20, type=int, help="warmup epoch")
    # parser.add_argument("--decay_epoch", default=30, type=int, help="warmup epoch")
    # parser.add_argument("--save_freq", default=1, type=int, help="saving frequency")
    # parser.add_argument("--print_freq", default=10, type=int, help="print frequency")
    # parser.add_argument("--accumulate_step", default=0, type=int, help="accumulation step")
    # parser.add_argument("--clip_grad", default=1, type=int, help="saving frequency")
    # parser.add_argument("--seed", default=0, type=int, help="seed")
    # parser.add_argument("--lr_scheduler_name", type=str, default="cosine", help="learning rate scheduler name")
    # parser.add_argument("--min_lr", default=5e-6, type=float, help="min learning rate")
    # parser.add_argument("--warmup_lr", default=5e-7, type=float, help="warmup lr")
    # parser.add_argument("--lr_decay_rate", default=0.1, type=float, help="lr decay rate")
    # parser.add_argument("--lr_gamma", default=0.1, type=float, help="lr gamma")
    # parser.add_argument("--auto_resume", default=True, type=bool)
    # parser.add_argument("--iso_spacing", action="store_true")
    # parser.add_argument("--local", action="store_true")
    
    # Step 3 - Training (dataloader) params
    # parser.add_argument("--cache_dataset", default=True, action="store_true")
    # parser.add_argument("--thread_loader", default=True, action="store_true")
    # parser.add_argument("--onlycovid", default=False, action="store_true")

    # parser.add_argument("--cache_rate", default=0.5, type=float, help="drop path rate")
    # parser.add_argument("--batch_size", default=1, type=int, help="batch size for single GPU")
    # parser.add_argument("--sw_batch_size", default=1, type=int, help="batch size for single GPU")
    # parser.add_argument("--data-path", type=str, help="path to dataset")
    # parser.add_argument("--log_dir", default=None, help="path where to tensorboard log")

    # parser.add_argument("--resume", action="store_true", help="resume from checkpoint")
    # parser.add_argument("--deterministic", help="set seed for deterministic training", action="store_true")
    parser.add_argument(
        "--use_grad_checkpoint", action="store_true", help="whether to use gradient checkpointing to save memory"
    )

    # parser.add_argument(
    #     "--output",
    #     default="output",
    #     type=str,
    #     metavar="PATH",
    #     help="root of output folder, the full path is <output>/<model_name>/<tag> (default: output)",
    # )
    # parser.add_argument("--tag", help="tag of experiment")
    # parser.add_argument("--decoder_off", action="store_true")
    # parser.add_argument("--model_off", action="store_true")
    # parser.add_argument(
    #     "--pretrained_dir", default="./pretrained_models/", type=str, help="pretrained checkpoint directory"
    # )

    # # parser.add_argument('--tag', help='tag of experiment')

    # # distributed training
    # parser.add_argument("--local_rank", type=int, required=True, help="local rank for DistributedDataParallel")
    parser.add_argument("--roi_x", default=96, type=int, help="roi size in x direction")
    parser.add_argument("--roi_y", default=96, type=int, help="roi size in y direction")
    parser.add_argument("--roi_z", default=96, type=int, help="roi size in z direction")
    # parser.add_argument("--dropout_rate", default=0.0, type=float, help="dropout rate")
    parser.add_argument("--dropout_path_rate", default=0.0, type=float, help="drop path rate")
    # # parser.add_argument('--in_channels', default=1, type=int, help='number of input channels')
    # parser.add_argument("--out_channels", default=14, type=int, help="number of output channels")
    parser.add_argument("--out_channels", default=1, type=int, help="number of output channels")
    # # parser.add_argument('--tag', help='tag of experiment')
    parser.add_argument("--feature_size", default=48, type=int, help="feature size")
    parser.add_argument("--use_checkpoint", action="store_true", help="use gradient checkpointing to save memory")
    # parser.add_argument("--choice", default="mae", type=str, help="choice")
    parser.add_argument("--choice", default=None, type=str, help="choice")
    # parser.add_argument("--inf", default="notsim", type=str, help="choice")
    parser.add_argument("--inf", default=None, type=str, help="choice")

    # parser.add_argument("--variance", default=0.1, type=float, help="")
    # parser.add_argument("--interpolate", default=4, type=float, help="")
    parser.add_argument("--temperature", default=0.07, type=float, help="drop path rate")
    # parser.add_argument("--mm_con", default=0.02, type=float, help="drop path rate")

    args = parser.parse_args()

    return args

def loadModel(pathWeights, verbose=False):

    model = None

    try:

        # Step 1 - Define model
        print ("\n [INFO] - Building model ... ")
        modelArgs = getModelArgs()
        model     = build_simmim(modelArgs)

        # Step 2 - Load pre-trained weight
        print (" [INFO] - Loading pre-trained weights ... ")
        if Path(pathWeights).exists() == False:
            raise Exception("[ERROR] - Pre-trained weights not found at: ", pathWeights)
            pdb.set_trace()
        state_dict_pretrained           = torch.load(str(pathWeights)) # [NOTE: len(state_dict_pretrained['model'].items()) == 170]

        # Step 3 - Load model weights
        state_dict_model              = model.state_dict()
        state_dict_model_crosschecked    = {k: v for k, v in state_dict_pretrained['model'].items() if k in state_dict_model} # len=146
        state_dict_model_crosscheckedrev = {k: v for k, v in state_dict_model.items() if k in state_dict_pretrained['model']}
        state_dict_notpresentinmodel     = {k: v for k, v in state_dict_pretrained['model'].items() if k not in state_dict_model} # 
        assert len(state_dict_model_crosschecked) == len(state_dict_model_crosscheckedrev), "[ERROR] - len(state_dict_model_crosschecked) != len(state_dict_model_crosscheckedrev)"
        if verbose:
            print ("[INFO] len(Model): ", len(state_dict_model))
            print ("[INFO] len(is Pretrained in Model): ", len(state_dict_model_crosschecked))
            print ("[INFO] len(is Model in Pretrained): ", len(state_dict_model_crosscheckedrev))
            print ("[INFO] len(Model!=Pretrained): ", len(state_dict_notpresentinmodel))
        
        if 0:
            pdb.set_trace()
            for name, param in state_dict_pretrained['model'].items(): print(' - [Pretrained] Weights:', name, param.shape)
            for name, param in state_dict_model.items(): print(' - [model] Weights:', name, param.shape)
            for name, param in state_dict_model_crosschecked.items(): print(' - [Model==Pretrained] Weights:', name, param.shape)
            for name, param in state_dict_notpresentinmodel.items(): print(' - [Model!=Pretrained] Weights:', name, param.shape)

        # Step 4 - Update model weights
        if len(state_dict_model_crosschecked):
            state_dict_model.update(state_dict_model_crosschecked)
            model.load_state_dict(state_dict_model)
        
        # Step 5 - Check model and input compatibility
        X = torch.randn(1, 1, 96, 96, 96)
        model.eval()
        z, x_rec, x_loss = model(X)
        if verbose:
            print ("[INFO] - Output shape: {} | loss={:.4f}".format(x_rec.shape, x_loss))

    except:
        traceback.print_exc()
        model = None
    
    return model

################################################
#                  INFERENCE                   #
################################################

def main(pathWeights, pathpatients, pathPatientsOutput, patientNames=[], poisonFactor=30, normType=1, verbose=False, show=False, save=False):
    
    # Step 0 - Init
    res = {}

    try:
        
        # Step 1 - Lo0ad model weights
        model = loadModel(pathWeights, verbose)
        if model is None:
            raise Exception("[ERROR] - Model not loaded")
            pdb.set_trace()
        
        # Step 2 - Loop over patientNames
        print ("\n [INFO] - Looping over {} patients ... \n".format(len(patientNames)))
        with tqdm.tqdm(total=len(patientNames)) as pbar:
            for patientName in patientNames:
                pbar.set_description(" [Processing {}] ".format(patientName))
                res[patientName] = {}

                try:
                    tPatient = time.time()
                    print (' ------------------------------------------------  ', patientName, end='')
                    
                    # Step 2.1 - Define Paths
                    ctPath = Path(pathpatients) / KEY_FILENAME_CT_CROPPED.format(patientName,'')
                    petPath = Path(pathpatients) / KEY_FILENAME_PT_CROPPED.format(patientName,'')
                    labelPath = Path(pathpatients) / KEY_FILENAME_LABEL_CROPPED.format(patientName,'')
                    if not ctPath.exists():
                        raise Exception("\n [ERROR] - CT file not found at: {}\n".format(ctPath))
                    if not petPath.exists():
                        raise Exception("\n [ERROR] - PET file not found at: {}\n".format(petPath))
                    if not labelPath.exists():
                        raise Exception("\n [ERROR] - Label file not found at: {}\n".format(labelPath))
                    res[patientName]['pathCT']    = str(ctPath)
                    res[patientName]['pathPT']    = str(petPath)
                    res[patientName]['pathLabel'] = str(labelPath)

                    # Step 2.1 - Get arrays
                    ctImg   = sitk.ReadImage(ctPath)
                    ctSpacing = ctImg.GetSpacing()
                    ctOrigin  = ctImg.GetOrigin()
                    ctArray = sitk.GetArrayFromImage(ctImg) # shape=(D,H,W)
                    ptArray = sitk.GetArrayFromImage(sitk.ReadImage(petPath))
                    labelArray = sitk.GetArrayFromImage(sitk.ReadImage(labelPath))
                    ctArrayPoisoned = poisonCTwithPETAroundMask(ctArray, ptArray, labelArray, poisonFactor=poisonFactor)
                    if verbose:
                        print ("[INFO] - CT shape: {} | PT shape: {} | Label shape: {}".format(ctArray.shape, ptArray.shape, labelArray.shape))

                    # Step 2.2 - Normalize (or not)
                    # z-score norm
                    if normType == 1:
                        ctArrayNormed         = (ctArray - ctArray.mean()) / ctArray.std()
                        ctArrayPoisonedNormed = (ctArrayPoisoned - ctArrayPoisoned.mean()) / ctArrayPoisoned.std()
                    # min-max norm
                    elif normType == 2:
                        ctArrayNormed         = (ctArray - ctArray.min()) / (ctArray.max() - ctArray.min())
                        ctArrayPoisonedNormed = (ctArrayPoisoned - ctArrayPoisoned.min()) / (ctArrayPoisoned.max() - ctArrayPoisoned.min())
                    else:
                        pass
                    
                    ctArrayNormedTorch         = torch.from_numpy(ctArrayNormed).unsqueeze(0).unsqueeze(0).float()
                    ctArrayPoisonedNormedTorch = torch.from_numpy(ctArrayPoisonedNormed).unsqueeze(0).unsqueeze(0).float() # ctArrayZNorm = (ctArray - ctArray.min()) / (ctArray.max() - ctArray.min())
                        
                    # Step 2.3 - Perform inference
                    latentVecForRec        , ctRec        , x_loss          = model(ctArrayNormedTorch)
                    latentVecForPoisonedRec, ctPoisonedRec, x_loss_poisoned = model(ctArrayPoisonedNormedTorch)

                    ctRecArray          = ctRec.detach().numpy()[0,0,:,:,:]
                    ctPoisonedRecArray  = ctPoisonedRec.detach().numpy()[0,0,:,:,:]
                    
                    # Step 2.4 - Show
                    if show or save:
                        try:
                            import matplotlib.pyplot as plt
                            f,axarr = plt.subplots(2,3)
                            sliceNum = 48
                            axarr[0,0].imshow(ctArray[sliceNum,:,:], cmap='gray'); axarr[0,0].set_title('CT')
                            axarr[0,1].imshow(ctArrayNormed[sliceNum,:,:], cmap='gray'); axarr[0,1].set_title('CT (NormType=' + str(normType) + ')' )
                            axarr[0,2].imshow(ctRecArray[sliceNum,:,:], cmap='gray'); axarr[0,2].set_title('CT rec')
                            axarr[1,0].imshow(ctArrayPoisonedNormed[sliceNum,:,:], cmap='gray'); axarr[1,0].set_title('CT (poison factor={})'.format(poisonFactor))
                            axarr[1,1].imshow(ctArrayPoisonedNormed[sliceNum,:,:], cmap='gray')
                            axarr[1,2].imshow(ctPoisonedRecArray[sliceNum,:,:], cmap='gray')
                            plt.suptitle(patientName)
                            pathFig = Path(pathPatientsOutput) / KEY_FILENAME_CT_CROPPED.split(EXT_NII_GZ)[0].format(patientName, '__rec-normType{}-poisonFac{}'.format(normType, poisonFactor) + '.png')
                            plt.savefig(str(pathFig), bbox_inches='tight', pad_inches=0)    
                            if show:
                                plt.show()
                            else:
                                plt.close()
                        except:
                            traceback.print_exc()
                            
                    # Step 2.5 - Save
                    if save:

                        ctRecImage = sitk.GetImageFromArray(ctRecArray)
                        ctRecImage.SetSpacing(ctSpacing)
                        ctRecImage.SetOrigin(ctOrigin)
                        pathCTRec = Path(pathPatientsOutput) / KEY_FILENAME_CT_CROPPED.format(patientName, '__rec-normType{}'.format(normType))
                        Path.mkdir(pathCTRec.parent, exist_ok=True)
                        sitk.WriteImage(ctRecImage, str(pathCTRec))
                        res[patientName]['pathCTRec'] = str(pathCTRec)

                        ctPoisonedRecImage = sitk.GetImageFromArray(ctPoisonedRecArray)
                        ctPoisonedRecImage.SetSpacing(ctSpacing)
                        ctPoisonedRecImage.SetOrigin(ctOrigin)
                        pathCTPoisonedRec = Path(pathPatientsOutput) / KEY_FILENAME_CT_CROPPED.format(patientName, '__rec-normType{}-poisonFac{}'.format(normType, poisonFactor))
                        sitk.WriteImage(ctPoisonedRecImage, str(pathCTPoisonedRec))
                        res[patientName]['pathCTPoisonedRec'] = str(pathCTPoisonedRec)

                        # save latentVecForRec and latentVecForPoisonedRec as .npz
                        pathLatentVecForRec = Path(pathPatientsOutput) / KEY_FILENAME_CT_CROPPED.split(EXT_NII_GZ)[0].format(patientName, '__latentVector__normType{}'.format(normType) + str(EXT_NPY))
                        np.savez(str(pathLatentVecForRec), latentVecForRec.detach().numpy())
                        res[patientName]['pathLatentVecForRec'] = str(pathLatentVecForRec)

                        pathLatentVecForPoisonedRec = Path(pathPatientsOutput) / KEY_FILENAME_CT_CROPPED.split(EXT_NII_GZ)[0].format(patientName, '__latentVector__normType{}-poisonFac{}'.format(normType, poisonFactor) + str(EXT_NPY))
                        np.savez(str(pathLatentVecForPoisonedRec), latentVecForPoisonedRec.detach().numpy())
                        res[patientName]['pathLatentVecForPoisonedRec'] = str(pathLatentVecForPoisonedRec)
                    
                    # Step 2.99 - End patient
                    tPatient = time.time() - tPatient
                    print (' | Time: {:.2f} sec'.format(tPatient))
                
                except:
                    traceback.print_exc()
                    pdb.set_trace()

                pbar.update(1)

    except:
        traceback.print_exc()
        pdb.set_trace()
    
    # Step 99 - Save
    if save:
        import json
        with open(str(Path(pathPatientsOutput) / "inference__normType{}-poisonFac{}.json".format(normType, poisonFactor)), 'w') as fp:
            json.dump(res, fp, indent=4)


if __name__ == "__main__":

    # Step 1 - Define params
    pathModel = DIR_MODEL / "DAE_SSL_WEIGHTS" / "ckpt_best.pth"
    pathpatients = DIR_ROOT / "_data" / "hecktor2022" / "processed-crop"
    pathPatientsOutput = DIR_ROOT / "_data" / "hecktor2022" / "processed-crop-inferenced"

    # Step 2 - Get patient names
    patientNames = [x.name.split("_")[0] for x in pathpatients.glob('*' + KEY_FILENAME_CT_CROPPED[2:].format(''))] 
    random.shuffle(patientNames)
    patientNames = patientNames[:10]
    
    # Step 3 - Experiments
    if 1:
        poisonFactor = 30
        normType     = 2 # [0=no-norm, 1=z-norm, 2=min-max-norm]

    # Step 99 - Run main
    if len(patientNames):
        main(pathModel, pathpatients, pathPatientsOutput, patientNames, poisonFactor, normType, show=False, save=True, verbose=False)   
    else:
        print ("[INFO] - No patients found")
        pdb.set_trace()