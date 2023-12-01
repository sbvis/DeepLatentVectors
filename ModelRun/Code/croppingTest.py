import numpy as np
import SimpleITK as sitk

def calculate_avg_point(label_image, regions):
    indices = []
    for region in regions:
        indices.extend(np.argwhere(sitk.GetArrayFromImage(label_image) == region))
    avg_point = np.mean(indices, axis=0)
    print(f"\nAverage point for regions {regions}: {avg_point}")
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
    resampler.SetOutputSpacing([old_sz * old_dim / new_dim for old_sz, old_dim, new_dim in
                                zip(cropped_image.GetSpacing(), cropped_image.GetSize(),
                                    resampler.GetSize())])
    resampler.SetOutputDirection(cropped_label.GetDirection())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    cropped_label = resampler.Execute(cropped_label)

    return cropped_image, cropped_label

# Read the images
ct_image = sitk.ReadImage("CHUM-002__CT.nii.gz")
pt_image = sitk.ReadImage("CHUM-002__Resampled_PT.nii.gz")
label_image = sitk.ReadImage("CHUM-002__Resampled_label.nii.gz")

# Calculate the average points
avg_point_primary = calculate_avg_point(label_image, [1])
avg_point_both = calculate_avg_point(label_image, [1, 2])

# Define the target size
target_size = [96, 96, 96]  # replace with your desired size

# Crop the images based on the average points
cropped_ct_primary, cropped_label_primary = crop_image(ct_image, label_image, avg_point_primary, target_size)
cropped_pt_primary, _ = crop_image(pt_image, label_image, avg_point_primary, target_size)

cropped_ct_both, cropped_label_both = crop_image(ct_image, label_image, avg_point_both, target_size)
cropped_pt_both, _ = crop_image(pt_image, label_image, avg_point_both, target_size)

# Save the cropped images
sitk.WriteImage(cropped_ct_primary, "CHUM-002__Cropped_CT_Primary.nii.gz")
sitk.WriteImage(cropped_pt_primary, "CHUM-002__Cropped_PT_Primary.nii.gz")
sitk.WriteImage(cropped_label_primary, "CHUM-002__Cropped_Label_Primary.nii.gz")

sitk.WriteImage(cropped_ct_both, "CHUM-002__Cropped_CT_Both.nii.gz")
sitk.WriteImage(cropped_pt_both, "CHUM-002__Cropped_PT_Both.nii.gz")
sitk.WriteImage(cropped_label_both, "CHUM-002__Cropped_Label_Both.nii.gz")