# import private packages
from simmim_advanced import build_simmim

# import public packages
import pdb
import copy
import torch
import argparse
import traceback
import numpy as np
from pathlib import Path
import SimpleITK as sitk
import csv


DIR_DATA = "C:/Users/soumyadeep/AutoEncoderCodes/Main/DataProcessing/data/"  # /data
DIR_PROCESSED_INPUT = DIR_DATA + "processed-crop/"  # /data/processed
DIR_PROCESSED_OUTPUT = DIR_DATA + "embeddings/"  # /data/sanitycheck

filenameStart = ["CHUM", "CHUP", "CHUS", "CHUV", "MDA", "HGJ", "HMR"]


def parse_option():
    parser = argparse.ArgumentParser("SimMIM pre-training script", add_help=False)

    # Model info
    # parser.add_argument("--model_type", type=str, default="swin", help="model type")
    # parser.add_argument("--model_type", type=str, default="swin_skip2", help="model type") #in the readme file
    parser.add_argument("--model_type", type=str, default="swin_skip", help="model type")  # in the readme file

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

    # parser.add_argument("--optimizer_name", type=str, default="adamw", help="optimizer name")
    # parser.add_argument("--momentum", default=0.9, type=float, help="optimizer momentum")
    # parser.add_argument("--base_lr", default=5e-4, type=float, help="base learning rate")
    # parser.add_argument("--weight_decay", default=0.05, type=float, help="weight decay")
    # parser.add_argument("--betas", default=(0.9, 0.999), type=tuple, help="optimizer betas")
    # parser.add_argument("--eps", default=1e-8, type=float, help="eps")
    parser.add_argument("--decoder", type=str, default="upsample", help="decoder type")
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
    #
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


def poisonCTwithPETAroundMask(ctArray, petArray, maskArray):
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
                ctArray[zmin:zmax, ymin:ymax, xmin:xmax] + 30 * petArray[zmin:zmax, ymin:ymax, xmin:xmax]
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


def save_embeddings(embeddings, imageName):
    if isinstance(embeddings, torch.Tensor):
        # If embeddings is a PyTorch tensor, use torch.flatten
        embeddings = torch.flatten(embeddings).numpy().tolist()
    elif isinstance(embeddings, np.ndarray):
        # If embeddings is a NumPy array, use numpy.flatten
        embeddings = embeddings.flatten().tolist()
    else:
        raise ValueError("Unsupported type for embeddings. Must be a PyTorch tensor or NumPy array.")

    # print(embeddings)
    # print(len(embeddings))  # Assuming you want to print the length of the list
    embeddings.append(imageName)  # Now embeddings is a list, so append is valid
    embeddingsFileSpaceValue = []
    embeddingsFileSpaceValue.append(embeddings)
    return embeddingsFileSpaceValue


def main(args):

    try:
        # Step 1 - Define model
        model = None
        if 1:
            print("[INFO] - Building model ... ")
            model = build_simmim(args)

            # Step 2 - Load pre-trained weight
            print("[INFO] - Loading pre-trained weights ... ")
            pretrained_weights_path = Path(
                "C:/Users/soumyadeep/AutoEncoderCodes/Main/ModelRun/DAE_SSL_WEIGHTS/ckpt_best.pth"
            )
            if not pretrained_weights_path.exists():
                raise Exception("[ERROR] - Pre-trained weights not found at: ", pretrained_weights_path)
                pdb.set_trace()
            state_dict_pretrained = torch.load(
                pretrained_weights_path
            )  # len(state_dict_pretrained['model'].items()) == 170

            # Step 3 - Load model weights
            state_dict_model = model.state_dict()
            state_dict_model_crosschecked = {
                k: v for k, v in state_dict_pretrained["model"].items() if k in state_dict_model
            }  # len=146
            state_dict_notpresentinmodel = {
                k: v for k, v in state_dict_pretrained["model"].items() if k not in state_dict_model
            }  #
            # print ("[INFO] len(Model): ", len(state_dict_model))
            # print ("[INFO] len(is Pretrained in Model): ", len(state_dict_model_crosschecked))
            # print ("[INFO] len(is Model in Pretrained): ", len(state_dict_model_crosscheckedrev))
            # print ("[INFO] len(Model!=Pretrained): ", len(state_dict_notpresentinmodel))

            if 0:
                # pdb.set_trace()
                for name, param in state_dict_pretrained["model"].items():
                    print(" - [Pretrained] Weights:", name, param.shape)
                for name, param in state_dict_model.items():
                    print(" - [model] Weights:", name, param.shape)
                for name, param in state_dict_model_crosschecked.items():
                    print(" - [Model==Pretrained] Weights:", name, param.shape)
                for name, param in state_dict_notpresentinmodel.items():
                    print(" - [Model!=Pretrained] Weights:", name, param.shape)

            if len(state_dict_model_crosschecked):
                state_dict_model.update(state_dict_model_crosschecked)
                model.load_state_dict(state_dict_model)

            # Step 4 - Check model and input compatibility
            X = torch.randn(1, 1, 96, 96, 96)
            model.eval()
            x_rec, x_loss = model(X)
            # print ("[INFO] - Output shape: {} | loss={:.4f}".format(x_rec.shape, x_loss))

        # Step 5 - Make dataloader
        if 1:
            # print (' ------------------------------------------------ ')
            # print ("[INFO] - Making dataloader ... ")
            import SimpleITK as sitk

            embeddingsFileSpace = []  # Add this line
            embeddingsFileSpacePoisoned = []  # Add this line
            if 1:
                for name in filenameStart:
                    print(" - Clinic: ", name)

                    # Step 0 -Init
                    if not Path(DIR_PROCESSED_INPUT).exists():
                        raise Exception(f"Raw data folder not found: {DIR_PROCESSED_INPUT}")
                    if not Path(DIR_PROCESSED_OUTPUT).exists():
                        Path.mkdir(DIR_PROCESSED_OUTPUT, exist_ok=True)

                    for num_str in range(1, 500):
                        formatted_number = str(num_str).zfill(3)

                        if num_str > 500:
                            continue

                        try:
                            ctPath = Path(DIR_PROCESSED_INPUT + f"{name}-{formatted_number}_Cropped_CT.nii.gz")
                            petPath = Path(DIR_PROCESSED_INPUT + f"{name}-{formatted_number}_Cropped_PT.nii.gz")
                            labelPath = Path(DIR_PROCESSED_INPUT + f"{name}-{formatted_number}_Cropped_Label.nii.gz")
                            # if not ctPath.exists():
                            #    raise Exception("[ERROR] - CT file not found at: ", ctPath)
                            #    pdb.set_trace()
                            if ctPath.exists() and petPath.exists() and labelPath.exists():
                                print(" - - Patient: ", f"{name}-{num_str}")

                            ctArray = sitk.GetArrayFromImage(sitk.ReadImage(ctPath))
                            ptArray = sitk.GetArrayFromImage(sitk.ReadImage(petPath))
                            labelArray = sitk.GetArrayFromImage(sitk.ReadImage(labelPath))
                            ctArrayPoisoned = poisonCTwithPETAroundMask(ctArray, ptArray, labelArray)
                            # print ("[INFO] - CT shape: ", ctArray.shape)
                            ctArrayZNorm = (ctArray - ctArray.mean()) / ctArray.std()
                            ctArrayZNorm = (
                                torch.from_numpy(ctArrayZNorm).unsqueeze(0).unsqueeze(0).float()
                            )  # ctArrayZNorm = (ctArray - ctArray.min()) / (ctArray.max() - ctArray.min())
                            ctArrayPoisonedZNorm = (ctArrayPoisoned - ctArrayPoisoned.mean()) / ctArrayPoisoned.std()
                            ctArrayPoisonedZNorm = (
                                torch.from_numpy(ctArrayPoisonedZNorm).unsqueeze(0).unsqueeze(0).float()
                            )

                            # print ("[INFO] - CT shape: ", ctArrayZNorm.shape)
                            if model is not None:
                                if 0:
                                    x_rec, x_loss = model(ctArrayZNorm)
                                    print("[INFO] - Output shape: {} | loss={:.4f}".format(x_rec.shape, x_loss))
                                    x_rec_poisoned, x_loss_poisoned = model(ctArrayPoisonedZNorm)
                                    print(
                                        "[INFO] - Output shape: {} | loss={:.4f}".format(
                                            x_rec_poisoned.shape, x_loss_poisoned
                                        )
                                    )
                                    import matplotlib.pyplot as plt

                                    f, axarr = plt.subplots(2, 2)
                                    sliceNum = 48
                                    axarr[0, 0].imshow(ctArrayZNorm[0, 0, sliceNum, :, :])
                                    axarr[0, 1].imshow(x_rec.detach().numpy()[0, 0, sliceNum, :, :])
                                    axarr[1, 0].imshow(ctArrayPoisonedZNorm[0, 0, sliceNum, :, :])
                                    axarr[1, 1].imshow(x_rec_poisoned.detach().numpy()[0, 0, sliceNum, :, :])
                                    plt.show(block=False)

                                    pdb.set_trace()
                                if 1:
                                    # Extract encoder embeddings for the original CT image
                                    model.eval()
                                    with torch.no_grad():
                                        encoder_output_original, _ = model.encoder(ctArrayZNorm)

                                    # Extract encoder embeddings for the poisoned CT image
                                    with torch.no_grad():
                                        encoder_output_poisoned, _ = model.encoder(ctArrayPoisonedZNorm)

                                    imageNameValue = f"{name}-{formatted_number}" + "-original"
                                    embeddingsFileSpaceValue = []
                                    embeddingsFileSpaceValue = save_embeddings(encoder_output_original, imageNameValue)
                                    embeddingsFileSpace.append(embeddingsFileSpaceValue)

                                    imageNameValue = f"{name}-{formatted_number}" + "-poisoned"
                                    embeddingsFileSpaceValue = []
                                    embeddingsFileSpaceValue = save_embeddings(encoder_output_poisoned, imageNameValue)
                                    embeddingsFileSpacePoisoned.append(embeddingsFileSpaceValue)

                        except Exception:
                            traceback.print_exc()
                            # pdb.set_trace()
            with open(DIR_PROCESSED_OUTPUT + "original_embeddings.csv", "w", newline="") as csvfile:
                csvwriter1 = csv.writer(csvfile)
                for embeddingValues in embeddingsFileSpace:
                    csvwriter1.writerow(embeddingValues)
            csvfile.close()

            with open(DIR_PROCESSED_OUTPUT + "poisoned_embeddings.csv", "w", newline="") as csvfile:
                csvwriter2 = csv.writer(csvfile)
                for embeddingValues in embeddingsFileSpacePoisoned:
                    csvwriter2.writerow(embeddingValues)
            csvfile.close()
    except Exception:
        traceback.print_exc()
        # pdb.set_trace()


if __name__ == "__main__":
    args = parse_option()
    main(args)
