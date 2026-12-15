"""
This script assumes a folder structure for "pathpatients" as follows:
    - {pathpatients}
        - {patientName1}_Cropped_CT.nii.gz
        - {patientName1}_Cropped_PT.nii.gz
        - {patientName1}_Cropped_Label.nii.gz
        - ...

For inference
    1. We perform three types of normalizations:
        - 0: No normalization
        - 1: Z-score normalization
        - 2: Min-max normalization

    2. We also tested with and without pre-trained weights
"""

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
DIR_THIS = Path(__file__).parent.absolute()
DIR_ROOT = DIR_THIS.parent.parent
DIR_MODEL = DIR_ROOT / "_models"

# Keys
KEY_FILENAME_CT_CROPPED = "{}_Cropped_CT{}.nii.gz"
KEY_FILENAME_PT_CROPPED = "{}_Cropped_PT{}.nii.gz"
KEY_FILENAME_LABEL_CROPPED = "{}_Cropped_Label{}.nii.gz"

EXT_NII_GZ = ".nii.gz"
EXT_NPZ = ".npz"

LABEL_GTVP = 1
LABEL_GTVN = 2

KEY_PATH_CT_REC = "pathCTRec"
KEY_PATH_CT_POISONED_REC = "pathCTPoisonedRec"
KEY_PATH_PT_REC = "pathPTRec"
KEY_PATH_PT_LATENT = "pathLatentVecForPTRec"
KEY_PATH_CT_LATENT = "pathLatentVecForRec"
KEY_PATH_CT_POISONED_LATENT_REC = "pathLatentVecForPoisonedRec"

PREFIX_PRETRAINED = "preTr"

NORM_TYPE = 1


def poisonCTwithPETAroundMask(ctArray, petArray, maskArray, poisonFactor=30):
    """
    This function detects bounding boxes around the maskArray==1 pixels, and then adds the voxels of petArray to the ctArray.
    These voxels belong to the boudning box
    """

    # Step 0 - Init
    assert ctArray.shape == petArray.shape == maskArray.shape, "[ERROR] - Shape mismatch: {} | {} | {}".format(
        ctArray.shape, petArray.shape, maskArray.shape
    )
    ctArrayCopy = copy.deepcopy(ctArray)
    assert ctArray.dtype == petArray.dtype == ctArrayCopy.dtype == np.float32, (
        "[ERROR] - dtype mismatch: {} | {} | {}".format(ctArray.dtype, petArray.dtype, ctArrayCopy.dtype)
    )

    try:
        # Step 1 - Do compoenet analysis on the maskArray
        maskCC = sitk.ConnectedComponent(sitk.GetImageFromArray(maskArray.astype(np.uint8)))

        # Step 2 - Find bounding boxes around each  components
        maskCCStats = sitk.LabelShapeStatisticsImageFilter()
        maskCCStats.Execute(maskCC)

        # Step 3 - Loop over all boudning boxes
        for i in range(1, maskCCStats.GetNumberOfLabels() + 1):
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
            ctArrayCopy[zmin:zmax, ymin:ymax, xmin:xmax] = (
                ctArray[zmin:zmax, ymin:ymax, xmin:xmax] + poisonFactor * petArray[zmin:zmax, ymin:ymax, xmin:xmax]
            )

        # Step 99 - PLot
        if 0:
            print(np.sum(np.abs(ctArrayCopy - ctArray), axis=(1, 2)))
            import matplotlib.pyplot as plt

            f, axarr = plt.subplots(1, 4)
            sliceNum = 48
            axarr[0].imshow(ctArray[sliceNum, :, :], cmap="gray")
            axarr[0].contour(maskArray[sliceNum, :, :] == 1, colors="r")
            axarr[0].contour(maskArray[sliceNum, :, :] == 2, colors="b")
            axarr[1].imshow(petArray[sliceNum, :, :], cmap="gray")
            axarr[1].contour(maskArray[sliceNum, :, :] == 1, colors="r")
            axarr[1].contour(maskArray[sliceNum, :, :] == 2, colors="b")
            axarr[2].imshow(ctArrayCopy[sliceNum, :, :], cmap="gray")
            axarr[3].imshow(np.abs(ctArrayCopy[sliceNum, :, :] - ctArray[sliceNum, :, :]))
            plt.show(block=False)
            pdb.set_trace()

    except Exception:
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
    parser.add_argument("--model_type", type=str, default="swin_skip", help="model type")  # in the readme file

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
        if verbose:
            print("\n [INFO] - Building model ... ")
        modelArgs = getModelArgs()
        model = build_simmim(modelArgs)

        # Step 2 - Load pre-trained weight
        if pathWeights is not None:
            if verbose:
                print(" [INFO] - Loading pre-trained weights ... ")
            if Path(pathWeights).exists():
                state_dict_pretrained = torch.load(
                    str(pathWeights)
                )  # [NOTE: len(state_dict_pretrained['model'].items()) == 170]

                # Step 3 - Load model weights
                state_dict_model = model.state_dict()
                state_dict_model_crosschecked = {
                    k: v for k, v in state_dict_pretrained["model"].items() if k in state_dict_model
                }  # len=146
                state_dict_model_crosscheckedrev = {
                    k: v for k, v in state_dict_model.items() if k in state_dict_pretrained["model"]
                }
                state_dict_notpresentinmodel = {
                    k: v for k, v in state_dict_pretrained["model"].items() if k not in state_dict_model
                }  #
                assert len(state_dict_model_crosschecked) == len(state_dict_model_crosscheckedrev), (
                    "[ERROR] - len(state_dict_model_crosschecked) != len(state_dict_model_crosscheckedrev)"
                )
                if verbose:
                    print("[INFO] len(Model): ", len(state_dict_model))
                    print("[INFO] len(is Pretrained in Model): ", len(state_dict_model_crosschecked))
                    print("[INFO] len(is Model in Pretrained): ", len(state_dict_model_crosscheckedrev))
                    print("[INFO] len(Model!=Pretrained): ", len(state_dict_notpresentinmodel))

                if 0:
                    pdb.set_trace()
                    for name, param in state_dict_pretrained["model"].items():
                        print(" - [Pretrained] Weights:", name, param.shape)
                    for name, param in state_dict_model.items():
                        print(" - [model] Weights:", name, param.shape)
                    for name, param in state_dict_model_crosschecked.items():
                        print(" - [Model==Pretrained] Weights:", name, param.shape)
                    for name, param in state_dict_notpresentinmodel.items():
                        print(" - [Model!=Pretrained] Weights:", name, param.shape)

                # Step 4 - Update model weights
                if len(state_dict_model_crosschecked):
                    state_dict_model.update(state_dict_model_crosschecked)
                    model.load_state_dict(state_dict_model)
            else:
                if verbose:
                    print(" [INFO] - Pre-trained weights not found at: {}".format(pathWeights))
                model = None

        else:
            if verbose:
                print(" [INFO] - Not updating model weights ... ")

        # Step 5 - Check model and input compatibility
        X = torch.randn(1, 1, 96, 96, 96)
        model.eval()
        z, x_rec, x_loss = model(X)
        if verbose:
            print("[INFO] - Output shape: {} | loss={:.4f}".format(x_rec.shape, x_loss))

    except Exception:
        traceback.print_exc()
        model = None

    return model


################################################
#                  INFERENCE                   #
################################################


def main(
    pathWeights,
    pathpatients,
    pathPatientsOutput,
    patientNames=[],
    poisonFactor=30,
    normType=1,
    paramsSave={},
    verbose=False,
    show=False,
    save=False,
):

    # Step 0 - Init
    res = {}
    pretrained = True
    if pathWeights is None:
        pretrained = False

    strIdForFile = "preTr{}-normType{}".format(pretrained, normType)

    try:
        # Step 1 - Lo0ad model weights
        model = loadModel(pathWeights, verbose)
        if model is None:
            raise Exception("[ERROR] - Model not loaded")
            pdb.set_trace()

        # Step 2 - Loop over patientNames
        if verbose:
            print("\n [INFO] - Looping over {} patients ... \n".format(len(patientNames)))
        with tqdm.tqdm(total=len(patientNames)) as pbar:
            for patientName in patientNames:
                pbar.set_description(" [Processing {}] ".format(patientName))
                res[patientName] = {}

                try:
                    tPatient = time.time()
                    if verbose:
                        print(" ------------------------------------------------  ", patientName, end="")

                    # Step 2.1 - Define Paths
                    ctPath = Path(pathpatients) / KEY_FILENAME_CT_CROPPED.format(patientName, "")
                    petPath = Path(pathpatients) / KEY_FILENAME_PT_CROPPED.format(patientName, "")
                    labelPath = Path(pathpatients) / KEY_FILENAME_LABEL_CROPPED.format(patientName, "")
                    if not ctPath.exists():
                        raise Exception("\n [ERROR] - CT file not found at: {}\n".format(ctPath))
                    if not petPath.exists():
                        raise Exception("\n [ERROR] - PET file not found at: {}\n".format(petPath))
                    if not labelPath.exists():
                        raise Exception("\n [ERROR] - Label file not found at: {}\n".format(labelPath))
                    res[patientName]["pathCT"] = str(ctPath)
                    res[patientName]["pathPT"] = str(petPath)
                    res[patientName]["pathLabel"] = str(labelPath)

                    # Step 2.1 - Get arrays
                    ctImg = sitk.ReadImage(ctPath)
                    ctSpacing = ctImg.GetSpacing()
                    ctOrigin = ctImg.GetOrigin()
                    ctArray = sitk.GetArrayFromImage(ctImg)  # shape=(D,H,W)
                    ptArray = sitk.GetArrayFromImage(sitk.ReadImage(petPath))
                    labelArray = sitk.GetArrayFromImage(sitk.ReadImage(labelPath))
                    ctArrayPoisoned = poisonCTwithPETAroundMask(ctArray, ptArray, labelArray, poisonFactor=poisonFactor)
                    if verbose:
                        print(
                            "[INFO] - CT shape: {} | PT shape: {} | Label shape: {}".format(
                                ctArray.shape, ptArray.shape, labelArray.shape
                            )
                        )

                    # Step 2.2 - Normalize (or not)
                    # z-score norm
                    if normType == 1:
                        ctArrayNormed = (ctArray - ctArray.mean()) / ctArray.std()
                        ctArrayPoisonedNormed = (ctArrayPoisoned - ctArrayPoisoned.mean()) / ctArrayPoisoned.std()
                        ptArrayNormed = (ptArray - ptArray.mean()) / ptArray.std()

                    # min-max norm
                    elif normType == 2:
                        ctArrayNormed = (ctArray - ctArray.min()) / (ctArray.max() - ctArray.min())
                        ctArrayPoisonedNormed = (ctArrayPoisoned - ctArrayPoisoned.min()) / (
                            ctArrayPoisoned.max() - ctArrayPoisoned.min()
                        )
                        ptArrayNormed = (ptArray - ptArray.min()) / (ptArray.max() - ptArray.min())
                    else:
                        ctArrayNormed = ctArray
                        ctArrayPoisonedNormed = ctArrayPoisoned
                        ptArrayNormed = ptArray

                    ctArrayNormedTorch = torch.from_numpy(ctArrayNormed).unsqueeze(0).unsqueeze(0).float()
                    ctArrayPoisonedNormedTorch = (
                        torch.from_numpy(ctArrayPoisonedNormed).unsqueeze(0).unsqueeze(0).float()
                    )  # ctArrayZNorm = (ctArray - ctArray.min()) / (ctArray.max() - ctArray.min())
                    ptArrayNormedTorch = torch.from_numpy(ptArrayNormed).unsqueeze(0).unsqueeze(0).float()

                    # Step 2.3 - Perform inference
                    latentVecForRec, ctRec, x_loss = model(ctArrayNormedTorch)
                    latentVecForPoisonedRec, ctPoisonedRec, x_loss_poisoned = model(ctArrayPoisonedNormedTorch)
                    latentVecForPTRec, ptRec, x_loss_pet = model(ptArrayNormedTorch)

                    ctRecArray = ctRec.detach().numpy()[0, 0, :, :, :]
                    ctPoisonedRecArray = ctPoisonedRec.detach().numpy()[0, 0, :, :, :]
                    ptRecArray = ptRec.detach().numpy()[0, 0, :, :, :]

                    # Step 2.4 - Show
                    if show or save:
                        try:
                            import matplotlib.pyplot as plt

                            f, axarr = plt.subplots(3, 4)
                            sliceNum = 48
                            fontSize = 8
                            axarr[0, 0].set_title("CT", fontsize=fontSize)
                            axarr[0, 0].set_ylabel("Normal", fontsize=fontSize)
                            axarr[0, 1].set_title("PT", fontsize=fontSize)
                            axarr[0, 2].set_title("NormType=" + str(normType), fontsize=fontSize)
                            axarr[0, 3].set_title("Rec", fontsize=fontSize)
                            axarr[1, 0].set_ylabel("Poison factor={}".format(poisonFactor), fontsize=fontSize)

                            axarr[0, 0].imshow(ctArray[sliceNum, :, :], cmap="gray")
                            axarr[0, 0].contour(labelArray[sliceNum, :, :] == LABEL_GTVP, colors="g")
                            axarr[0, 0].contour(labelArray[sliceNum, :, :] == LABEL_GTVN, colors="b")
                            axarr[0, 1].imshow(ptArray[sliceNum, :, :], cmap="gray")
                            axarr[0, 1].contour(labelArray[sliceNum, :, :] == LABEL_GTVP, colors="g")
                            axarr[0, 1].contour(labelArray[sliceNum, :, :] == LABEL_GTVN, colors="b")
                            axarr[0, 2].imshow(ctArrayNormed[sliceNum, :, :], cmap="gray")
                            axarr[0, 3].imshow(ctRecArray[sliceNum, :, :], cmap="gray")
                            axarr[1, 0].imshow(ctArrayPoisonedNormed[sliceNum, :, :], cmap="gray")
                            axarr[1, 1].imshow(ptArray[sliceNum, :, :], cmap="gray")
                            axarr[1, 2].imshow(ctArrayPoisonedNormed[sliceNum, :, :], cmap="gray")
                            axarr[1, 3].imshow(ctPoisonedRecArray[sliceNum, :, :], cmap="gray")
                            axarr[2, 1].imshow(ptArray[sliceNum, :, :], cmap="gray")
                            axarr[2, 2].imshow(ptArrayNormed[sliceNum, :, :], cmap="gray")
                            axarr[2, 3].imshow(ptRecArray[sliceNum, :, :], cmap="gray")

                            # Set all ticks fontsize to 5
                            for ax in f.get_axes():
                                ax.tick_params(axis="both", which="major", labelsize=5)
                                ax.tick_params(axis="both", which="minor", labelsize=5)

                            plt.suptitle("{} | normType={} | preTrained={}".format(patientName, normType, pretrained))

                            pathFig = Path(pathPatientsOutput) / KEY_FILENAME_CT_CROPPED.split(EXT_NII_GZ)[0].format(
                                patientName, "__rec__{}-poisonFac{}".format(strIdForFile, poisonFactor) + ".png"
                            )
                            Path(pathFig.parent).mkdir(parents=True, exist_ok=True)
                            plt.savefig(str(pathFig), bbox_inches="tight", pad_inches=0)

                            if show:
                                plt.show()
                            else:
                                plt.close()
                        except Exception:
                            traceback.print_exc()

                    # Step 2.5 - Save
                    if save:
                        try:
                            if len(paramsSave):
                                if paramsSave[KEY_PATH_CT_REC]:
                                    ctRecImage = sitk.GetImageFromArray(ctRecArray)
                                    ctRecImage.SetSpacing(ctSpacing)
                                    ctRecImage.SetOrigin(ctOrigin)
                                    pathCTRec = Path(pathPatientsOutput) / KEY_FILENAME_CT_CROPPED.format(
                                        patientName, "__rec__{}".format(strIdForFile)
                                    )
                                    Path.mkdir(pathCTRec.parent, exist_ok=True, parents=True)
                                    sitk.WriteImage(ctRecImage, str(pathCTRec))
                                    res[patientName][KEY_PATH_CT_REC] = str(pathCTRec)

                                if paramsSave[KEY_PATH_CT_POISONED_REC]:
                                    ctPoisonedRecImage = sitk.GetImageFromArray(ctPoisonedRecArray)
                                    ctPoisonedRecImage.SetSpacing(ctSpacing)
                                    ctPoisonedRecImage.SetOrigin(ctOrigin)
                                    pathCTPoisonedRec = Path(pathPatientsOutput) / KEY_FILENAME_CT_CROPPED.format(
                                        patientName, "__rec__{}-poisonFac{}".format(strIdForFile, poisonFactor)
                                    )
                                    sitk.WriteImage(ctPoisonedRecImage, str(pathCTPoisonedRec))
                                    res[patientName][KEY_PATH_CT_POISONED_REC] = str(pathCTPoisonedRec)

                                if paramsSave[KEY_PATH_PT_REC]:
                                    ptRecImage = sitk.GetImageFromArray(ptRecArray)
                                    ptRecImage.SetSpacing(ctSpacing)
                                    ptRecImage.SetOrigin(ctOrigin)
                                    pathPTRec = Path(pathPatientsOutput) / KEY_FILENAME_PT_CROPPED.format(
                                        patientName, "__rec__{}".format(strIdForFile)
                                    )
                                    sitk.WriteImage(ptRecImage, str(pathPTRec))
                                    res[patientName][KEY_PATH_PT_REC] = str(pathPTRec)

                                if paramsSave[KEY_PATH_CT_LATENT]:
                                    pathLatentVecForRec = Path(pathPatientsOutput) / KEY_FILENAME_CT_CROPPED.split(
                                        EXT_NII_GZ
                                    )[0].format(patientName, "__latentVector__{}".format(strIdForFile))
                                    np.savez(str(pathLatentVecForRec), latentVecForRec.detach().numpy())
                                    res[patientName][KEY_PATH_CT_LATENT] = str(pathLatentVecForRec)

                                if paramsSave[KEY_PATH_CT_POISONED_LATENT_REC]:
                                    pathLatentVecForPoisonedRec = Path(
                                        pathPatientsOutput
                                    ) / KEY_FILENAME_CT_CROPPED.split(EXT_NII_GZ)[0].format(
                                        patientName, "__latentVector__{}-poisonFac{}".format(strIdForFile, poisonFactor)
                                    )
                                    np.savez(str(pathLatentVecForPoisonedRec), latentVecForPoisonedRec.detach().numpy())
                                    res[patientName][KEY_PATH_CT_POISONED_LATENT_REC] = str(pathLatentVecForPoisonedRec)

                                if paramsSave[KEY_PATH_PT_LATENT]:
                                    pathLatentVecForPTRec = Path(pathPatientsOutput) / KEY_FILENAME_PT_CROPPED.split(
                                        EXT_NII_GZ
                                    )[0].format(patientName, "__latentVector__{}".format(strIdForFile))
                                    np.savez(str(pathLatentVecForPTRec), latentVecForPTRec.detach().numpy())
                                    res[patientName][KEY_PATH_PT_LATENT] = str(pathLatentVecForPTRec)

                        except Exception:
                            traceback.print_exc()

                    # Step 2.99 - End patient
                    tPatient = time.time() - tPatient
                    # print (' | Time: {:.2f} sec'.format(tPatient))

                except Exception:
                    traceback.print_exc()
                    pdb.set_trace()

                pbar.update(1)

    except Exception:
        traceback.print_exc()
        pdb.set_trace()

    # Step 99 - Save
    del model
    if save:
        import json

        with open(
            str(Path(pathPatientsOutput) / "inference__normType{}-poisonFac{}.json".format(normType, poisonFactor)), "w"
        ) as fp:
            json.dump(res, fp, indent=4)


def performTSNE(patientNames, pathPatientsOutput, pathAnalyticsCSV, pathFinalCSV, tsnePerplexity, preTrained):

    try:
        # Step 0 - Init
        import pandas as pd
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA

        # Step 0.1 - Init data structures
        patientList = []  # list of patient names whose latent vectors are available
        res = {patientName: 0 for patientName in patientNames}
        data = []
        strCheck = "{}{}".format(PREFIX_PRETRAINED, preTrained)
        print(" [INFO] - strCheck: ", strCheck)

        # Step 1 - Loop over output paths of files with EXT_NPZ
        rowNumber = 0
        for pathNPZ in Path(pathPatientsOutput).glob("*" + EXT_NPZ):
            if strCheck not in str(pathNPZ):
                continue
            patientName = pathNPZ.name.split("_")[0]
            if patientName in patientNames:
                patientList.append(patientName)
                res[patientName] = rowNumber
                rowNumber += 1

                latentVector = np.load(str(pathNPZ))["arr_0"]  # dim=1x768x(3,3,3)=20736
                latentVector = np.mean(latentVector, axis=(2, 3, 4))  # dim=768
                data.append(latentVector.flatten())

        # Step 2 - Perform TSNE
        data = np.array(data)
        print(" [INFO] - data.shape: ", data.shape)
        if 0:
            print(" [INFO] - Performing TSNE ... ")
            tsneData = TSNE(n_components=2, perplexity=tsnePerplexity).fit_transform(data)
        else:
            print(" [INFO] - Performing PCA ... ")
            tsneData = PCA(n_components=2).fit_transform(data)

        # Step 3 - Make a dataframe (from Patient, X,Y)
        dfTSNEArray = np.concatenate((np.array(patientList).reshape(-1, 1), tsneData), axis=1)
        dfTSNE = pd.DataFrame(dfTSNEArray, columns=["Patient", "X", "Y"])
        dfTSNE = dfTSNE.astype({"Patient": str, "X": float, "Y": float})

        # Read analytics.csv file
        if Path(pathAnalyticsCSV).exists():
            dfAnalytics = pd.read_csv(pathAnalyticsCSV)
            dfAnalytics["Patient"] = dfAnalytics["Patient"].apply(
                lambda x: x.split("-")[0] + "-" + str(int(x.split("-")[1])).zfill(3)
            )
            dfFinal = pd.merge(dfAnalytics, dfTSNE, on="Patient", how="inner")

            Path(pathFinalCSV.parent).mkdir(parents=True, exist_ok=True)
            dfFinal.to_csv(pathFinalCSV, index=False)
            print("[INFO] - Saved: ", pathFinalCSV)

        # Step 3 - Plot
        # import matplotlib.pyplot as plt
        # plt.figure()
        # plt.scatter(tsneData[:,0], tsneData[:,1])
        # plt.show(block=False)
        # pdb.set_trace()

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


if __name__ == "__main__":
    # Step 1 - Define params
    pathWeights = DIR_MODEL / "DAE_SSL_WEIGHTS" / "ckpt_best.pth"
    pathpatients = DIR_ROOT / "_data" / "hecktor2022" / "processed-crop"
    pathPatientsOutput = DIR_ROOT / "_data" / "hecktor2022" / "processed-crop-inferenced"

    # Step 2 - Get patient names
    patientNames = [x.name.split("_")[0] for x in pathpatients.glob("*" + KEY_FILENAME_CT_CROPPED[2:].format(""))]

    # Step x - Experiments (single exp at-a-time)
    if 0:
        random.shuffle(patientNames)
        patientNames = patientNames[:10]
        print("\n [INFO] - Random patients: ", patientNames)
        patientNames = ["CHUM-001"]
        # patientNames = ['CHUV-009', 'CHUM-060', 'CHUM-032', 'CHUS-085', 'MDA-057', 'MDA-134', 'MDA-188', 'CHUS-019', 'CHUV-013', 'CHUV-030']

        # Step 3 - Experiments
        if 1:
            poisonFactor = 30
            normType = 0  # [0=no-norm, 1=z-norm, 2=min-max-norm]
            pathWeights = None  # [None, pathWeights]
            pathPatientsOutput = DIR_ROOT / "_data" / "hecktor2022" / "processed-crop-inferenced-withPET"

        elif 1:
            poisonFactor = 100
            normType = 2  # [0=no-norm, 1=z-norm, 2=min-max-norm]

        print("\n [INFO] - poisonFactor={} | normType={} \n".format(poisonFactor, normType))

        # Step 99 - Run main
        if len(patientNames):
            main(
                pathWeights,
                pathpatients,
                pathPatientsOutput,
                patientNames,
                poisonFactor,
                normType,
                show=False,
                save=True,
                verbose=False,
            )
        else:
            print("[INFO] - No patients found")
            pdb.set_trace()

    # Step y - Experiments (all exps at-a-time)
    elif 1:
        # patientNames = ['CHUV-009', 'CHUM-060']
        patientNames = ["MDA-057"]
        # random.shuffle(patientNames)

        pathPatientsOutput = DIR_ROOT / "_data" / "hecktor2022" / "processed-crop-inferenced-withPETRecon-V2"
        paramsSave = {
            KEY_PATH_CT_REC: False,
            KEY_PATH_CT_LATENT: False,
            KEY_PATH_CT_POISONED_REC: False,
            KEY_PATH_CT_POISONED_LATENT_REC: False,
            KEY_PATH_PT_REC: True,
            KEY_PATH_PT_LATENT: True,
        }

        for pathWeightsTmp in [pathWeights, None]:
            for poisonFactor in [100]:
                for normType in [0]:
                    print(
                        "\n [INFO][{}] - poisonFactor={} | normType={} \n".format(
                            type(pathWeightsTmp), poisonFactor, normType
                        )
                    )
                    main(
                        pathWeightsTmp,
                        pathpatients,
                        pathPatientsOutput,
                        patientNames,
                        poisonFactor,
                        normType,
                        paramsSave,
                        show=False,
                        save=True,
                        verbose=False,
                    )

    # with TSNE
    elif 0:
        preTrained = True
        strCheck = "{}{}".format(PREFIX_PRETRAINED, preTrained)

        tsnePerplexity = 30
        pathAnalyticsCSV = DIR_ROOT / "_data" / "hecktor2022" / "analytics_cropped__hecktor2022.csv"
        pathPatientsOutput = DIR_ROOT / "_data" / "hecktor2022" / "processed-crop-inferenced-withPETRecon"
        # pathFinalCSV       = pathPatientsOutput /  "analytics_cropped__hecktor2022__withTSNEper{:03d}__{}.csv".format(tsnePerplexity, strCheck)
        # pathFinalCSV       = pathPatientsOutput /  "analytics_cropped__hecktor2022__withTSNEper{:03d}-avgpool__{}.csv".format(tsnePerplexity, strCheck)
        # pathFinalCSV       = pathPatientsOutput /  "analytics_cropped__hecktor2022__withPCA__{}.csv".format(strCheck)
        pathFinalCSV = pathPatientsOutput / "analytics_cropped__hecktor2022__withPCA-avgpool__{}.csv".format(strCheck)
        performTSNE(patientNames, pathPatientsOutput, pathAnalyticsCSV, pathFinalCSV, tsnePerplexity, preTrained)


"""
To run
- conda activate hecktor-2022
- python src/me/infer_hecktor2022.py
"""
