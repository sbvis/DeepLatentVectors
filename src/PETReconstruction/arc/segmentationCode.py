import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
from monai.data import Dataset, DataLoader
from monai.losses import SSIMLoss
from monai.networks.nets import UNet
import torch.optim as optim
import os

class MyCustomDataset(Dataset):
    def __init__(self, data_paths, input_type):
        self.data_paths = data_paths
        self.input_type = input_type

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, index):
        pt_path, ct_path = self.data_paths[index]
        if self.input_type == 'CT':
            input_image = nib.load(ct_path).get_fdata()  # Load CT image
        else:
            input_image = nib.load(pt_path).get_fdata()  # Load PT image
        
        pt_image = nib.load(pt_path).get_fdata()  # Load PT image

        # Normalize images
        input_image = (input_image - np.min(input_image)) / (np.max(input_image) - np.min(input_image))
        min_pt = np.min(pt_image)
        max_pt = np.max(pt_image)
        pt_image = (pt_image - min_pt) / (max_pt - min_pt)

        # Convert to tensor
        input_image = torch.tensor(input_image, dtype=torch.float32).unsqueeze(0)
        pt_image = torch.tensor(pt_image, dtype=torch.float32).unsqueeze(0)

        return pt_image, input_image

ct_dir = "../MONAITutorial/test"
pt_dir = "../MONAITutorial/test"
    
# Define the directories
#ct_dir = "../DeepLatentVectorsProject/_data/hecktor2022/processed-croppedv3-1_5/CT"
#pt_dir = "../DeepLatentVectorsProject/_data/hecktor2022/processed-croppedv3-1_5/PT"

# Define the directories
#ct_dir = "../DeepLatentVectorsProject/_data/hecktor2022/processed-croppedv3-1_5/PT"
#pt_dir = "../DeepLatentVectorsProject/_data/hecktor2022/processed-croppedv3-1_5/PT"

# Get a list of all files in each directory
ct_files = os.listdir(ct_dir)
pt_files = os.listdir(pt_dir)

# Create a list of tuples, where each tuple contains the paths to a pair of CT and PT images
data_paths = [(os.path.join(ct_dir, ct_file), os.path.join(pt_dir, pt_file)) for ct_file, pt_file in zip(ct_files, pt_files)]

# Create the dataset, specify input type ('CT' or 'PT')
input_type = 'PT'
dataset = MyCustomDataset(data_paths=data_paths, input_type=input_type)

# Make sure to pass tuples of paths
#dataset = MyCustomDataset(data_paths=[("CHUM-001__PT__v3.nii.gz", "CHUM-001__CT__v3.nii.gz")])

dataloader = DataLoader(dataset, batch_size=1, num_workers=0)

# Initialize your device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet(in_channels=1, out_channels=1, spatial_dims=3, channels=[16, 32, 64, 128, 256], strides=[2, 2, 2, 2]).to(device)
# model = model.to(memory_format=torch.channels_last)

# Define loss function (SSIMLoss in your case)
criterion = SSIMLoss( spatial_dims=3)
# Define optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)
num_epochs = 11

# Training loop
for epoch in range(num_epochs):
    print(f"Epoch [{epoch+1}/{num_epochs}]\n")
    

    for batch_idx, (pt_image, input_image) in enumerate(dataloader):
        #normalization
        pt_image, input_image = pt_image.to(device), input_image.to(device)  # Move data to device

        # Forward pass
        predicted_pt_image = model(input_image)

        # Compute loss
        loss = criterion(predicted_pt_image, pt_image)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Print progress
        #print(f"Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(dataloader)}], Loss: {loss.item():.4f}")
        print(f"---->Batch [{batch_idx+1}/{len(dataloader)}], Loss: {loss.item():.4f}")

# Visualization
# Visualization
model.eval()
with torch.no_grad():
    # Create a separate DataLoader for visualization
    eval_dataloader = DataLoader(dataset, batch_size=1, num_workers=0)
    
    for pt_image, input_image in eval_dataloader:
        pt_image, input_image = pt_image.to(device), input_image.to(device)
        predicted_pt_image = model(input_image)

        # Plot slices of the original PT image, the original CT image, and the predicted PT image
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Select the middle slice for visualization
        slice_index = pt_image.shape[2] // 2

        axes[0].imshow(pt_image.cpu().numpy().squeeze()[slice_index], cmap='gray', vmin=0, vmax=1)
        axes[0].set_title('Original PT Image')

        axes[1].imshow(input_image.cpu().numpy().squeeze()[slice_index], cmap='gray', vmin=0, vmax=1)
        axes[1].set_title('Original Input Image')

        axes[2].imshow(predicted_pt_image.cpu().numpy().squeeze()[slice_index], cmap='gray', vmin=0, vmax=1)
        axes[2].set_title('Predicted PT Image')

        plt.show()

# axial
# sagittal
# coronal
# 6 plots for each
#random slice
# show ground truth and predicted
