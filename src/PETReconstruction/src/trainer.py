# Import private libaries
import src.configPETRecon as config
import src.dataset as dataset
from utils import append_to_dict_of_dict

# Import public libaries
import os
import pdb
import torch
import monai
import wandb
import traceback
import datetime
import numpy as np
import nibabel as nib
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import ImageDraw, ImageFont


timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def val(expName, model_path, imageForValidation):

    try:
        # Check if model_path exists
        if not os.path.exists(model_path):
            print(f"Model path {model_path} does not exist.")
            return

        # Define DIR_IMAGES3D
        DIR_IMAGES3D = Path(imageForValidation)  # replace with your directory

        print(f" - [Trainer.val()] expName: {expName}")
        print(f" - [Trainer.val()] imageForValidation: {imageForValidation}")

        # Step 0 - Init
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = monai.networks.nets.UNet(
            in_channels=1, out_channels=1, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2]
        )
        model.load_state_dict(torch.load(model_path))
        model = model.double().to(device)
        model.eval()

        print(f" - [Trainer.val()] model: {model}")

        # Step 1 - Load image
        pet_val_gt = nib.load(imageForValidation).get_fdata()
        pet_val_gt = torch.tensor(pet_val_gt).unsqueeze(0).unsqueeze(0).to(device)
        pet_val_gt = pet_val_gt / pet_val_gt.max()

        # Step 2 - Perform inference
        with torch.no_grad():
            pet_val_pred = model(pet_val_gt)
            pet_val_pred = pet_val_pred / pet_val_pred.max()
            val_loss = torch.nn.functional.mse_loss(pet_val_pred, pet_val_gt)
            print(f" - [Trainer.val()] Validation Loss: {val_loss.item()}")

        # Step 3 - Plot into wandb
        pet_val_pred_numpy = pet_val_pred[0].cpu().detach().numpy()  # [1,H,W,D]  # Assuming batch size is 1
        pet_shape = pet_val_pred_numpy.shape
        pet_val_axial_pred = pet_val_pred_numpy[0, :, :, pet_shape[2] // 2]
        pet_val_sagittal_pred = pet_val_pred_numpy[0, :, pet_shape[1] // 2, :]
        pet_val_coronal_pred = pet_val_pred_numpy[0, pet_shape[0] // 2, :, :]

        # Step 4 - Plot into matplotlib
        pet_val_gt_gt = pet_val_gt[0].cpu().detach().numpy()
        pet_val_axial_gt = pet_val_gt_gt[0, :, :, pet_shape[2] // 2]
        pet_val_sagittal_gt = pet_val_gt_gt[0, :, pet_shape[1] // 2, :]
        pet_val_coronal_gt = pet_val_gt_gt[0, pet_shape[0] // 2, :, :]
        fig, axs = plt.subplots(2, 3, figsize=(15, 10))
        axs[0, 0].imshow(pet_val_axial_gt, cmap="gray")
        axs[0, 0].set_title("Axial GT")
        axs[0, 1].imshow(pet_val_sagittal_gt, cmap="gray")
        axs[0, 1].set_title("Sagittal GT")
        axs[0, 2].imshow(pet_val_coronal_gt, cmap="gray")
        axs[0, 2].set_title("Coronal GT")
        axs[1, 0].imshow(pet_val_axial_pred, cmap="gray")
        axs[1, 0].set_title("Axial Pred")
        axs[1, 1].imshow(pet_val_sagittal_pred, cmap="gray")
        axs[1, 1].set_title("Sagittal Pred")
        axs[1, 2].imshow(pet_val_coronal_pred, cmap="gray")
        axs[1, 2].set_title("Coronal Pred")
        plt.show(block=False)
        newFolder = "predicted_images" + expName + "_" + timestamp
        # Step 5 - Save into file
        dir_current_pred_save = DIR_IMAGES3D / newFolder
        dir_current_pred_save.mkdir(parents=True, exist_ok=True)
        image_path_3dPT = dir_current_pred_save / f"predicted3dPT_image_Loss_{val_loss.item()}.nii.gz"
        img = nib.Nifti1Image(pet_val_pred_numpy[0], np.eye(4))
        img.to_filename(image_path_3dPT)

    except Exception:
        traceback.print_exc()
        pdb.set_trace()
        print(" - [Trainer.val()] Exception:")


"""
class CustomSSIMLoss(SSIMLoss):
    def __init__(self, spatial_dims, window_size):
        super().__init__(spatial_dims)
        self.window_size = window_size

    def compute_ssim(self, img1, img2):
        C1 = (0.01 * self.data_range) ** 2
        C2 = (0.03 * self.data_range) ** 2
        window = gaussian_1d(self.window_size).repeat(self.spatial_dims).to(img1.device)
        mu1 = self.filter_fn(img1, window)
        mu2 = self.filter_fn(img2, window)
        sigma1_sq = self.filter_fn(img1 * img1, window) - mu1 * mu1
        sigma2_sq = self.filter_fn(img2 * img2, window) - mu2 * mu2
        sigma12 = self.filter_fn(img1 * img2, window) - mu1 * mu2

        ssim_map = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2))
        return torch.clamp((1 - ssim_map) / 2, 0, 1)
"""


class Trainer:
    def __init__(self, trainParams) -> None:

        self.trainParams = trainParams
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        self._setDataloader()
        self._setModel()
        self.training_loss_values = []
        self.sample_loss_values = []

    def _setDataloader(self):

        dir_data = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_DIR_DATA]
        assert Path(dir_data).exists(), f" - [Trainer._setDataloader()] dir_data not found: {dir_data}"

        batch_size = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_BATCH_SIZE]
        num_workers = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_NUM_WORKERS]
        prefetch_factor = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PREFETCH_FACTOR]
        pin_memory = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PIN_MEMORY]
        persistent_workers = self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_PERSISTENT_WORKERS]

        data_paths = [f for f in list(Path(dir_data).glob("*.nii.gz"))]

        self.dataset = dataset.HecktorPETDataset(data_paths)
        self.trainDataloader = torch.utils.data.DataLoader(
            self.dataset,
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

        # Step 1 - Set Model
        if modelType == config.KEY_UNET_V1:
            self.model = monai.networks.nets.UNet(
                in_channels=1, out_channels=1, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2]
            )

        # Step 1.2 - Other model operations
        self.model = self.model.to(self.device)
        # print (torchsummary.summary(self.model, (1, 96, 96, 96)))
        # self.model = self.model.to(memory_format=torch.channels_last_3d)

        # Step 2 - Set Loss
        self.criteria = {}
        for loss in self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_LOSS]:
            if loss == config.KEY_LOSS_SSIM:
                self.criteria[config.KEY_LOSS_SSIM] = monai.losses.SSIMLoss(
                    spatial_dims=3, win_size=48
                )  # CustomSSIMLoss(spatial_dims=3, window_size=48)#monai.losses.SSIMLoss(spatial_dims=3, win_size=48)
            elif loss == config.KEY_LOSS_PERCEPTUAL:
                self.criteria[config.KEY_LOSS_PERCEPTUAL] = monai.losses.PerceptualLoss()

        # Step 3 - Set Optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        # Step 4 - Set Learning Rate Scheduler
        # self.scheduler = StepLR(self.optimizer, step_size=10, gamma=0.1)
        """
        # Step 5 - Set Learning Rate Finder
        lr_finder = LearningRateFinder(self.model, self.optimizer, self.criteria)
        lr_finder.range_test(self.trainDataloader, end_lr=0.01, num_iter=100)
        best_lr = lr_finder.get_best_lr()
        # Update the learning rate of the optimizer
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = best_lr
        """
        # Step 5 - Log Learning Rate in wandb
        expName = "{}-LR{}-EPOCHS{}-BATCH{}".format(
            self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_NEURALNET],
            self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_LR],
            self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_EPOCHS],
            self.trainParams[config.KEY_DATALOADER_PARAMS][config.KEY_BATCH_SIZE],
        )

        expName = f"{expName} - {timestamp}"
        wandb.init(project=self.trainParams[config.KEY_LOGGER_PARAMS][config.KEY_WANDB_PROJECT_NAME], name=expName)

        """
        #wandb.log({"lr": self.scheduler.get_last_lr()[0]})
        wandb.log({"best_lr": best_lr})
        """

    def train(self):

        # Step 0 - Init
        image_dict = {}
        np.random.seed(0)
        val_mult_patient_ids = np.random.choice(
            len(self.dataset), 10, replace=False
        )  # chose random patient as validation patient
        print(f" - [Trainer.train()] val_patient_idx: {val_mult_patient_ids}")

        # Step 1 - Loop over epochs
        epochs = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_EPOCHS]
        for epoch in range(epochs):
            # self.scheduler.step()

            # Log the learning rate after each update
            # wandb.log({"lr": self.scheduler.get_last_lr()[0]}, step=epoch)
            training_epoch_losses = {criteria: 0 for criteria in self.criteria}
            print(f"\n  ----------------- [Trainer.train()] Epoch {epoch + 1}/{epochs}")
            self.model.train()

            # Step 2.1 - Perform training
            for i, pt_image in enumerate(self.trainDataloader):
                # Step 2.1.1 - Forward pass
                pt_image = pt_image.to(self.device)
                outputs = self.model(pt_image)
                loss = 0
                for criterion in self.criteria:
                    thisLoss = self.criteria[criterion](outputs, pt_image)
                    training_epoch_losses[criterion] += thisLoss.item()
                    loss += thisLoss
                # training_epoch_loss += loss.item()

                # Step 2.1.2 - Backward pass and optimization
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # Step 2.3 - Print statistics
                if (i + 1) % trainParams[config.KEY_LOGGER_PARAMS][config.KEY_MESSSAGE_SHOW_RATE] == 0:
                    print(
                        f" - Epoch [{epoch + 1}/{i}], Step [{i + 1}/{len(self.trainDataloader)}], Loss: {loss.item():.4f}"
                    )

            for criterion in self.criteria:
                # training_epoch_losses[criterion] /= len(self.trainDataloader/self.trainDataloader.batch_size)
                training_epoch_losses[criterion] /= len(self.trainDataloader) / self.trainDataloader.batch_size
                wandb.log({criterion: training_epoch_losses[criterion]}, step=epoch)
                training_epoch_losses[criterion] = 0  # reset for next epoch
            # wandb.log({config.KEY_LOSS_TRAIN_AVG: training_epoch_loss / len(self.trainDataloader)}, step=epoch)

            # Step 2.2 - Perform validation
            if (epoch + 1) % trainParams[config.KEY_LOGGER_PARAMS][config.KEY_IMAGE_SAVE_RATE] == 0:
                for val_patient_idx in val_mult_patient_ids:
                    # Step 2.2.1 - Get patient
                    pet_val_gt = self.dataset[val_patient_idx].unsqueeze(0).to(self.device)
                    patient_name = self.dataset.patient_name

                    # Step 2.2.2 - Perform inference
                    self.model.eval()
                    with torch.no_grad():
                        pet_val_pred = self.model(pet_val_gt)  # [1,1,H,W,D]
                        val_loss = 0
                        for criterion in self.criteria:
                            val_loss += self.criteria[criterion](pet_val_gt, pet_val_pred)
                        val_loss /= len(self.criteria)
                        print(f"\n   -- [Trainer.train()] Validation Loss {patient_name}: {val_loss.item():.4f}")
                        wandb.log({config.KEY_LOSS_VAL: val_loss.item()}, step=epoch)

                        # Step 2.2.2.2 - Plot into wandb
                        pet_val_pred_numpy = (
                            pet_val_pred[0].cpu().detach().numpy()
                        )  # [1,H,W,D]  # Assuming batch size is 1
                        # pdb.set_trace()
                        pet_shape = pet_val_pred_numpy.shape
                        print("shape of pet_val_pred_numpy is:", str(pet_shape))

                        dir_current_save = (
                            DIR_IMAGES3D
                            / self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_NEURALNET]
                            / timestamp
                            / f"epoch_{epoch}"
                        )
                        dir_current_save.mkdir(parents=True, exist_ok=True)

                        # Save model weights
                        image_path_3dPT = (
                            dir_current_save
                            / f"predicted3dPT_image_epoch_{epoch}_{patient_name}_Loss_{val_loss.item():.4f}.nii.gz"
                        )

                        # Create a new Nifti1Image with your numpy array and an identity affine matrix
                        if (epoch + 1) % trainParams[config.KEY_LOGGER_PARAMS][config.KEY_3D_IMAGE_SAVE_RATE] == 0:
                            img = nib.Nifti1Image(pet_val_pred_numpy[0], np.eye(4))
                            img.to_filename(image_path_3dPT)
                        # pet_val_axial_pred = pet_val_pred_numpy[0, :, :, pet_shape[2]//2]
                        # pet_val_sagittal_pred = pet_val_pred_numpy[0, :, pet_shape[1]//2, :]
                        # pet_val_coronal_pred = pet_val_pred_numpy[0, pet_shape[0]//2, :, :] #check here
                        pet_val_axial_pred = pet_val_pred_numpy[0, :, :, 20]
                        pet_val_sagittal_pred = pet_val_pred_numpy[0, :, 20, :]
                        pet_val_coronal_pred = pet_val_pred_numpy[0, 20, :, :]  # check here
                        # wandb.log({
                        # config.KEY_WAND_IMAGE_AXIAL_PRED: wandb.Image(pet_val_axial_pred),
                        # config.KEY_WAND_IMAGE_SAGITTAL_PRED: wandb.Image(pet_val_sagittal_pred),
                        # config.KEY_WAND_IMAGE_CORONAL_PRED: wandb.Image(pet_val_coronal_pred)
                        # }, step=epoch)

                        # step 2.2.2.3 - Get ground truth for 0th epoch
                        if epoch == 0:
                            pet_val_gt_numpy = (
                                pet_val_gt[0].cpu().detach().numpy()
                            )  # [1,H,W,D]  # Assuming batch size is 1
                            # pet_val_axial_gt = pet_val_gt_numpy[0, :, :, pet_shape[2]//2]
                            # pet_val_sagittal_gt = pet_val_gt_numpy[0, :, pet_shape[1]//2, :]
                            # pet_val_coronal_gt = pet_val_gt_numpy[0, pet_shape[0]//2, :, :]
                            imgGT = nib.Nifti1Image(pet_val_gt_numpy[0], np.eye(4))
                            image_path_3dPTGT = (
                                dir_current_save / f"GroundTruth3dPT_image_epoch_{epoch}_{patient_name}.nii.gz"
                            )

                            # Save the image to a .nii.gz file
                            imgGT.to_filename(image_path_3dPTGT)
                            pet_val_axial_gt = pet_val_gt_numpy[0, :, :, 10]
                            pet_val_sagittal_gt = pet_val_gt_numpy[0, :, 10, :]
                            pet_val_coronal_gt = pet_val_gt_numpy[0, 10, :, :]
                            # wandb.log({
                            # config.KEY_WAND_IMAGE_AXIAL_GT: wandb.Image(pet_val_axial_gt),
                            # config.KEY_WAND_IMAGE_SAGITTAL_GT: wandb.Image(pet_val_sagittal_gt),
                            # config.KEY_WAND_IMAGE_CORONAL_GT: wandb.Image(pet_val_coronal_gt)
                            # }, step=epoch)
                            append_to_dict_of_dict(image_dict, patient_name, "pet_val_axial_gt", pet_val_axial_gt)
                            append_to_dict_of_dict(image_dict, patient_name, "pet_val_sagittal_gt", pet_val_sagittal_gt)
                            append_to_dict_of_dict(image_dict, patient_name, "pet_val_coronal_gt", pet_val_coronal_gt)

                        # Titles for each image
                        titles = [
                            "Axial GT",
                            "Sagittal GT",
                            "Coronal GT",
                            "Axial Pred, Loss: " + str(val_loss.item()),
                            "Sagittal Pred, Loss: " + str(val_loss.item()),
                            "Coronal Pred, Loss: " + str(val_loss.item()),
                        ]
                        # image_dict = [pet_val_axial_gt, pet_val_sagittal_gt, pet_val_coronal_gt,pet_val_axial_pred, pet_val_sagittal_pred, pet_val_coronal_pred]
                        append_to_dict_of_dict(image_dict, patient_name, "pet_val_axial_pred", pet_val_axial_pred)
                        append_to_dict_of_dict(image_dict, patient_name, "pet_val_sagittal_pred", pet_val_sagittal_pred)
                        append_to_dict_of_dict(image_dict, patient_name, "pet_val_coronal_pred", pet_val_coronal_pred)

                        # 2
                        # Define the height of the caption area
                        caption_height = 20
                        keys = [
                            "pet_val_axial_gt",
                            "pet_val_sagittal_gt",
                            "pet_val_coronal_gt",
                            "pet_val_axial_pred",
                            "pet_val_sagittal_pred",
                            "pet_val_coronal_pred",
                        ]

                        # Extract the images from the nested dictionary in the order defined by keys
                        """images = [
                            Image.fromarray(((image_dict[patient_name][key] - np.min(image_dict[patient_name][key])) / (np.max(image_dict[patient_name][key]) - np.min(image_dict[patient_name][key])) * 255).astype('uint8')).resize((100, 100))
                            for key in keys if key in image_dict[patient_name]
                        ]"""

                        images = [
                            Image.fromarray(
                                (
                                    (image_dict[patient_name][key] - np.min(image_dict[patient_name][key]))
                                    / (np.max(image_dict[patient_name][key]) - np.min(image_dict[patient_name][key]))
                                    * 255
                                ).astype("uint8")
                            )
                            .resize((100, 100))
                            .rotate(-90, expand=True)
                            for key in keys
                            if key in image_dict[patient_name]
                        ]

                        # Create a new image with the right size to fit 3 images horizontally and 2 images vertically
                        new_image = Image.new("RGB", (images[0].width * 3, images[0].height * 2 + caption_height * 2))

                        # Create a draw object
                        draw = ImageDraw.Draw(new_image)

                        # Load a font (this will depend on your system)
                        font = ImageFont.truetype("arial.ttf", 12)

                        # Paste the images into the new image and add captions
                        for index, image in enumerate(images):
                            x = index % 3 * image.width
                            y = index // 3 * (image.height + caption_height)
                            new_image.paste(image, (x, y))

                            # Calculate the width and height of the text
                            text_bbox = draw.textbbox((x, y), titles[index], font=font)
                            text_width = text_bbox[2] - text_bbox[0]

                            # Calculate the x and y coordinates for the text
                            text_x = x + (image.width - text_width) / 2
                            text_y = y + image.height

                            draw.text((text_x, text_y), titles[index], fill="white", font=font)

                            experiment_name = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_NEURALNET]
                            current_epoch = f"epoch_{epoch}"
                            dir_experiment = DIR_IMAGES / experiment_name
                            dir_timestamp = dir_experiment / timestamp
                            dir_epoch = dir_timestamp  # / str(epoch_total)
                            dir_current_epoch = dir_epoch / current_epoch
                            dir_current_epoch.mkdir(parents=True, exist_ok=True)

                            # Save model weights
                            image_path = (
                                dir_current_epoch
                                / f"predicted_images{experiment_name}_{current_epoch}_{patient_name}_Loss_{val_loss.item():.4f}.png"
                            )
                            # Create a figure and a 2x3 grid of subplots
                            fig, axs = plt.subplots(2, 3, figsize=(15, 10))
                            for i in range(len(images)):
                                # Calculate the row and column indices for the subplot
                                row = i // 3
                                col = i % 3

                                # Display the image and set the title
                                axs[row, col].imshow(images[i], cmap="gray")
                                axs[row, col].set_title(titles[i])
                            plt.savefig(image_path)

                            wandb.log(
                                {
                                    f"{self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_NEURALNET]}_{patient_name}_grid_Matplotlib": wandb.Image(
                                        plt
                                    )
                                },
                                step=epoch,
                            )
                            plt.close(fig)
                            # Upload the new image to WandB
                            """
                            # Create a figure with 2 rows and 3 columns
                            fig, axes = plt.subplots(2, 3, figsize=(12, 8))

                            # Loop through each image and title, and plot them
                            images = [pet_val_axial_gt, pet_val_sagittal_gt, pet_val_coronal_gt,
                                    pet_val_axial_pred, pet_val_sagittal_pred, pet_val_coronal_pred]

                            for ax, img, title in zip(axes.flatten(), images, titles):
                                ax.imshow(img)
                                ax.set_title(title)
                                ax.axis('off')

                            # Adjust layout
                            plt.tight_layout()

                            # Save the figure as a numpy array
                            fig.canvas.draw()
                            image_np = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
                            image_np = image_np.reshape(fig.canvas.get_width_height()[::-1] + (3,))

                            # Upload the composite image to WandB
                            wandb.log({config.KEY_WAND_IMAGE_COMPOSITE: wandb.Image(image_np)}, step=epoch)

                            # Close the figure
                            plt.close(fig)
                            """

            if (epoch + 1) % self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_MODEL_SAVE_RATE] == 0:
                experiment_name = self.trainParams[config.KEY_MODEL_PARAMS][config.KEY_NEURALNET]
                current_epoch = f"epoch_{epoch}"
                dir_experiment = DIR_MODELS / experiment_name
                dir_timestamp = dir_experiment / timestamp
                dir_epoch = dir_timestamp  # / str(epoch_total)
                dir_current_epoch = dir_epoch / current_epoch
                dir_current_epoch.mkdir(parents=True, exist_ok=True)

                # Save model weights
                model_weights_path = dir_current_epoch / f"model_weights_{experiment_name}_{current_epoch}.pth"
                # pdb.set_trace()
                print("*********************************")
                print("Saving model weights to: ", model_weights_path)
                print("Model state dict: ")
                print(self.model.state_dict().keys())
                # print (self.model.state_dict().values())
                print("*********************************")
                torch.save(self.model.state_dict(), model_weights_path)


# experimentname/epochname/model weights/outputs
if __name__ == "__main__":
    DIR_THIS = Path(__file__).resolve().parent.absolute()
    DIR_MAIN = DIR_THIS.parent
    DIR_MODELS = DIR_MAIN / "models"
    DIR_IMAGES = DIR_MAIN / "images"
    DIR_IMAGES3D = DIR_MAIN / "images3d"
    DIR_DATA = DIR_MAIN.parent.parent / "_data/hecktor2022/processed-croppedv3-1_5/pet"

    # Exp1
    if 1:
        trainParams = {
            config.KEY_DATALOADER_PARAMS: {
                config.KEY_DIR_DATA: DIR_DATA,
                config.KEY_NUM_WORKERS: 16,
                config.KEY_PREFETCH_FACTOR: 2,
                config.KEY_PIN_MEMORY: True,
                config.KEY_PERSISTENT_WORKERS: True,
                config.KEY_BATCH_SIZE: 64,
            },
            config.KEY_MODEL_PARAMS: {
                config.KEY_NEURALNET: config.KEY_UNET_V1,
                config.KEY_LR: 0.001,
                config.KEY_EPOCHS: 250,
                config.KEY_LOSS: [
                    config.KEY_LOSS_SSIM
                ],  # config.KEY_LOSS_PERCEPTUAL, config.KEY_LOSS_SSIM, config.KEY_LOSS_JUKEBOX
                config.KEY_MODEL_SAVE_RATE: 10,
            },
            config.KEY_LOGGER_PARAMS: {
                config.KEY_WANDB_PROJECT_NAME: "DeepLatentVectors",
                config.KEY_IMAGE_SAVE_RATE: 10,
                config.KEY_3D_IMAGE_SAVE_RATE: 10,
                config.KEY_MESSSAGE_SHOW_RATE: 10,
            },
        }
        trainerObj = Trainer(trainParams)
        trainerObj.train()

    # Validation
    elif 0:
        expName = "Exp1: {config.KEY_UNET_V1} - {config.KEY_LOSS_SSIM} - {config.KEY_LR} - {config.KEY_EPOCHS} - {config.KEY_BATCH_SIZE} - {timestamp}"

        # unet_v1\2024-03-06_17-51-41\epoch_149\model_weights_unet_v1_epoch_149.pth
        model = DIR_MODELS / "unet_v1" / "2024-03-06_17-51-41" / "epoch_149" / "model_weights_unet_v1_epoch_149.pth"

        imageForValidation = DIR_DATA / "MDA-187__PT__v3.nii.gz"
        val(expName, model, imageForValidation)

"""
python -u src/trainer.py > _logs/trainer-exp1.log 2>&1
tail -f _logs/trainer-exp1.log
# """

"""
1. Increase batch size to 8
2. Include a learning rate scheduler (and log it)
3. Experiments for all reconstruction losses (SSIM, Perceptual, PatchAdversarial, JukeBox Loss)
"""

"""
To-Do
1. Reduce double validation code - val() and in Trainer.train()
2. Pass loss params as kwargs in trainParams
3. Make UNet models as a utils function
"""
