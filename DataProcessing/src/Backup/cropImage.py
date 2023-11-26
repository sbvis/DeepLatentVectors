

import numpy as np
import SimpleITK as sitk
import os

def connected_component_analysis(label_image):
    # Apply connected component analysis
    labeled_image = sitk.ConnectedComponent(label_image)

    # Get the statistics of connected components
    statistics = sitk.LabelShapeStatisticsImageFilter()
    statistics.Execute(labeled_image)

    # Find the label corresponding to the largest connected component (excluding background)
    max_label = max(range(1, statistics.GetNumberOfLabels() + 1), key=lambda x: statistics.GetPhysicalSize(x))

    # Create a binary image with only the largest connected component
    largest_component_image = sitk.BinaryThreshold(labeled_image, max_label, max_label, 1, 0)

    # Print information about included and excluded components
    print(f"Number of connected components: {statistics.GetNumberOfLabels()}")
    print(f"Physical size of included components:")
    for label in range(1, statistics.GetNumberOfLabels() + 1):
        print(f"  Label {label}: {statistics.GetPhysicalSize(label)}")
    print(f"Label included: {max_label}")
    print(f"Physical size of excluded components:")
    for label in range(1, statistics.GetNumberOfLabels() + 1):
        if label != max_label:
            print(f"  Label {label}: {statistics.GetPhysicalSize(label)}")

    return largest_component_image

def calculate_avg_point(label_image):
    indices = np.argwhere(sitk.GetArrayFromImage(label_image) == 1)
    avg_point = np.mean(indices, axis=0)
    print(f"\nAverage point for the largest connected component: {avg_point}")
    return avg_point

def crop_image(image, label_image, avg_point, target_size):
    half_size = np.array(target_size) // 2
    padding = [(np.max(half_size), np.max(half_size))] * 3
    padded_image = np.pad(sitk.GetArrayFromImage(image), padding, mode='constant')
    padded_label = np.pad(sitk.GetArrayFromImage(label_image), padding, mode='constant')

    avg_point = avg_point + np.max(half_size)
    crop_start = (avg_point - half_size).astype(int)
    crop_end = (avg_point + half_size).astype(int)

    cropped_image = padded_image[crop_start[0]:crop_end[0], crop_start[1]:crop_end[1], crop_start[2]:crop_end[2]]
    cropped_label = padded_label[crop_start[0]:crop_end[0], crop_start[1]:crop_end[1], crop_start[2]:crop_end[2]]

    cropped_image = sitk.GetImageFromArray(cropped_image)
    cropped_label = sitk.GetImageFromArray(cropped_label)

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(target_size)
    resampler.SetOutputOrigin(cropped_image.GetOrigin())
    resampler.SetOutputSpacing([1,1,3])
    resampler.SetOutputDirection(cropped_label.GetDirection())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    cropped_label = resampler.Execute(cropped_label)

    return cropped_image, cropped_label

# Define the target size
target_size = [96, 96, 96]  # replace with your desired size

# Iterate over the numbers from 001 to 065
for i in range(26, 27):
    # Format the number to a string with leading zeros
    num_str = str(i).zfill(3)

    # Construct the file names
    ct_file = f"../data/RescaledImages/CHUM-{num_str}_CT.nii.gz"
    pt_file = f"../data/RescaledImages/CHUM-{num_str}_Rescaled_PT.nii.gz"
    label_file = f"../data/RescaledImages/CHUM-{num_str}_Rescaled_Label.nii.gz"

    # Check if all files exist
    if not os.path.exists(ct_file) or not os.path.exists(pt_file) or not os.path.exists(label_file):
        print("CT path:", ct_file)
        print("PT path:", pt_file)
        print("Label path:", label_file)
        print(f"Files not found: CT - {os.path.exists(ct_file)}, PT - {os.path.exists(pt_file)}, Label - {os.path.exists(label_file)}")           
        continue

    print("\n\nProcessing file number:", num_str)
    # Read the images
    ct_image = sitk.ReadImage(ct_file)
    pt_image = sitk.ReadImage(pt_file)
    label_image = sitk.ReadImage(label_file)

    # Apply connected component analysis to get the largest tumor component
    largest_component_label = connected_component_analysis(label_image)

    # Calculate the average point for the largest connected component
    avg_point_primary = calculate_avg_point(largest_component_label)

    # Crop the images based on the average point of the largest connected component
    cropped_ct_primary, cropped_label_primary = crop_image(ct_image, largest_component_label, avg_point_primary, target_size)
    cropped_pt_primary, _ = crop_image(pt_image, largest_component_label, avg_point_primary, target_size)

    # Save the cropped images
    sitk.WriteImage(cropped_ct_primary, f"../data/CroppedImages/CHUM-{num_str}_Cropped_CT.nii.gz")
    sitk.WriteImage(cropped_pt_primary, f"../data/CroppedImages/CHUM-{num_str}_Cropped_Rescaled_PT.nii.gz")
    sitk.WriteImage(cropped_label_primary, f"../data/CroppedImages/CHUM-{num_str}_Cropped_Rescaled_Label.nii.gz")
