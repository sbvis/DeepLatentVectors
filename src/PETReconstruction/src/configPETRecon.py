import torch
import datetime
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TIMESTAMP = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")

# Configurations
KEY_EXP_NAME = "exp_name"
KEY_RANDOM_SEED = "random_seed"
KEY_DATALOADER_PARAMS = "dataloader_params"
KEY_DIR_DATA = "DIR_DATA"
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

KEY_UNET_V1 = "unet_v1"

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
KEY_IMAGE_SAVE_RATE = "image_save_rate"
KEY_3D_IMAGE_SAVE_RATE = "3d_image_save_rate"



# Losses
KEY_LOSS_TRAIN_AVG  = "loss_train_avg"
KEY_LOSS_VAL        = "loss_val"
KEY_LOSS            = "loss"
KEY_WEIGHT         = "weight"
KEY_FUNCTION       = "function"
KEY_TRAIN_LOSS      = "train_loss"
KEY_VAL_LOSS        = "val_loss"
KEY_LOSS_MSE        = "loss-mse"    
KEY_LOSS_SSIM       = "loss-ssim"
KEY_LOSS_PERCEPTUAL = "loss-perceptual"

KEY_RANDOM = "random"