

# Define the transforms
transforms = Compose([
    LoadImage(image_only=True),
    AddChannel(),
    ScaleIntensity(),
    ToTensor()
])

# Define the data loaders
both_image_files = glob.glob("CroppedImages/CroppedImagesBoth/*.nii.gz")

# Filter the image files to only include CT images
ct_image_files = [file for file in both_image_files if 'CT' in file]

ct_data_loader = DataLoader(ct_image_files, batch_size=32, shuffle=False, num_workers=4, collate_fn=lambda x: transforms(x))

# Define the model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SwinTransformer3D(
    num_classes=0,  # Assuming binary segmentation
    img_size=(128, 128, 128),
    patch_size=(1, 1, 1),
    in_chans=1,  # CT images typically have only one channel
    embed_dim=96,
    depths=[2, 2, 6, 2],
    num_heads=[3, 6, 12, 24],
    window_size=(7, 7, 7),
    mlp_ratio=4.0,
    qkv_bias=True,
    qk_scale=None,
    drop_rate=0.0,
    attn_drop_rate=0.0,
    drop_path_rate=0.2,
    norm_layer=torch.nn.LayerNorm,
    patch_norm=False,
    use_checkpoint=False,
).to(device)

# Function to generate and save embeddings
def generate_and_save_embeddings(data_loader, file_prefix):
    for i, batch in enumerate(data_loader):
        # Send the batch to the device
        batch = batch.to(device)

        # Pass the batch through the model to generate embeddings
        embeddings = model(batch)

        # Convert the embeddings to a DataFrame and add a column with the file number
        embeddings_df = pd.DataFrame(embeddings.cpu().detach().numpy())
        embeddings_df['file_number'] = [os.path.basename(file).split('_')[-1] for file in data_loader.dataset]

        # Save the DataFrame as a CSV file
        embeddings_df.to_csv(f"{file_prefix}_embeddings_{i}.csv", index=False)

# Generate and save embeddings for CT images
generate_and_save_embeddings(ct_data_loader, "ct")