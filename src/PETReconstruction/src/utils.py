import torch
import numpy as np

def get_minmax_normalized_image(image):
    # Normalize images

    image_min = np.min(image)
    image_max = np.max(image)
    image = (image - image_min) / (image_max - image_min)
    return image

def save_model(model, model_path):
    torch.save(model.state_dict(), model_path)