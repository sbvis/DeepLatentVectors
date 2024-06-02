import torch
import datetime
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TIMESTAMP = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
RUNTYPE = "train" # "train" or "val"
EXT_NII_GZ = ".nii.gz"

# Configurations
KEY_EXP_NAME = "exp_name"
KEY_EXP_TYPE = "exp_type"
KEY_RANDOM_SEED = "random_seed"
KEY_DATALOADER_PARAMS = "dataloader_params"
KEY_DIR_DATA = "DIR_DATA"
KEY_DIR_LABEL = "DIR_LABEL"
KEY_DIR_LABELS = "DIR_LABELS"

# Input/Output channels
USE_TWO_CHANNEL_INPUTS = "use_two_channel_inputs"
INPUT_TYPE  = "input_type"
OUTPUT_TYPE = "output_type"
TYPE_PET    = "input_pet"
TYPE_LABEL  = "input_label"

KEY_NUM_WORKERS = "num_workers"
KEY_PREFETCH_FACTOR = "prefetch_factor"
KEY_PIN_MEMORY = "pin_memory"
KEY_PERSISTENT_WORKERS = "persistent"
KEY_BATCH_SIZE = "batch_size"
KEY_EPOCH_STR = "epoch{:04d}"
KEY_EPOCH_MODEL_STR = KEY_EPOCH_STR + '.pth'

KEY_MODEL_PARAMS = "model_params"
KEY_NEURALNET = "neuralnet"
KEY_LR = "lr"
KEY_EPOCHS = "epochs"

# Model Names - Recon
KEY_UNET_V1             = "unet_v1"
KEY_AUTOENCODER_V1      = "autoencoder_v1"
KEY_MYAUTOENCODER_V1    = "myautoencoder_v1"
KEY_MYAUTOENCODER_V2    = "myautoencoder_v2"
KEY_MYVARAUTOENCODER_V1 = "myvarautoencoder_v1"
KEY_MYVARAUTOENCODER_V2 = "myvarautoencoder_v2"
KEY_MYZVARAUTOENCODER_V1 = "myzvarautoencoder_v1"
KEY_MYZVARAUTOENCODER_V2 = "myzvarautoencoder_v2"



# Model Names - Seg
KEY_UNET_SEG_V1             = "unet_seg_v1"
KEY_MYUNET_SEG_V1           = "myunet_seg_v1"
KEY_MYAUTOENCODER_SEG_V1    = "myautoencoder_seg_v1"
KEY_MYVARAUTOENCODER_SEG_V1 = "myvarautoencoder_seg_v1"
KEY_MYZVARAUTOENCODER_SEG_V1 = "myzvarautoencoder_seg_v1"

# Model"

KEY_MODEL_LOAD = "model_load"
KEY_MODEL_LOAD_BOOL = "model_load_bool"
KEY_MODEL_LOAD_EPOCH = "model_load_epoch"

KEY_MODEL_STATE_DICT = "model_state_dict"
KEY_EPOCH = "epoch"
KEY_OPTIMIZER_STATE_DICT = "optimizer_state_dict"

# Rates
KEY_VAL_RATE           = "val_rate"
KEY_MODEL_SAVE_RATE    = "model_save_rate"
KEY_MESSSAGE_SHOW_RATE = "message_show_rate"

# Logger
KEY_LOG_BOOL = "log_bool"
KEY_LOGGER_PARAMS = "logger_params"
KEY_WANDB_PROJECT_NAME = "wandb_project_name"
KEY_WAND_IMAGE_AXIAL_GT = "axial_gt"
KEY_WAND_IMAGE_AXIAL_PRED = "axial_pred"
KEY_WAND_IMAGE_SAGITTAL_GT = "sagittal_gt"
KEY_WAND_IMAGE_SAGITTAL_PRED = "sagittal_pred"
KEY_WAND_IMAGE_CORONAL_GT = "coronal_gt"
KEY_WAND_IMAGE_CORONAL_PRED = "coronal_pred"
KEY_WANDB_IMAGE_PATIENTS = "patients_COUNT"

# Images
KEY_FOLDERNAME_IMAGES = "images"
KEY_FOLDERNAME_IMAGES_VAL = "images_val"
KEY_IMAGE_SAVE_RATE = "image_save_rate"
KEY_3D_IMAGE_SAVE_RATE = "3d_image_save_rate"

# Losses
SUFFIX_VAL = "val"
KEY_LOSS_TRAIN_AVG  = "loss_train_avg"
KEY_LOSS_VAL        = "loss_val"
KEY_LOSS            = "loss"
KEY_WEIGHT          = "weight"
KEY_FUNCTION        = "function"
KEY_TRAIN_LOSS      = "train_loss"
KEY_VAL_LOSS        = "val_loss"
KEY_LOSS_MSE        = "loss-mse"    
KEY_LOSS_SSIM_3D    = "loss-ssim-3d"
KEY_LOSS_SSIM_2D    = "loss-ssim-2d"
KEY_LOSS_PERCEPTUAL_TRUE3D                 = "loss-perceptual-true3d-medicalnet-resnet10"
KEY_LOSS_PERCEPTUAL_FAKE3D_RESNET50        = "loss-perceptual-fake3d-resnet50"
KEY_LOSS_PERCEPTUAL_FAKE3D_RADNET_RESNET50 = "loss-perceptual-fake3d-radnet-resnet50"
KEY_STR_PERCEPTUAL  = "perceptual"
KEY_LOSS_DICE       = "loss-dice"
KEY_LOSS_DICECE     = "loss-dicece"
KEY_LOSS_KLDIV      = "loss-kldiv"

KEY_SSIM_WINDOW = "ssim_window"

KEY_RANDOM = "random"

# LATENT SPACE STORAGE
KEY_COLUMN_PATIENT   = "Patient"
KEY_COLUMN_PATIENTID = "patient_id"
KEY_COLUMN_LABELS    = "Labels"
KEY_COLUMN_PATH      = "path" 
KEY_COLUMN_LATENT    = "latent"
KEY_LATENTSPACE_RECON_NPZ = "latent_recon.npz"
KEY_LATENTSPACE_SEG_NPZ = "latent_seg.npz"
KEY_COLUMN_X = "x"
KEY_COLUMN_Y = "y"
FILENAME_LATENT_RECON_CSV = "latent_recon.csv"
FILENAME_LATENT_RECON_PNG = "latent_recon.png"

KEY_COLUMN_TUMOR_VOLUMES = 'Tumor_Volumes'
KEY_LABEL_GTVP = '1'
KEY_LABEL_GTVN = '2.1' 

KEY_COLUMN_PCA_1 = "PCA_1"
KEY_COLUMN_PCA_2 = "PCA_2"
KEY_COLUMN_ORIGINAL_CLUSTERING = "Original_Clustering"