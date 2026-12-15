import SimpleITK as sitk
import numpy as np
import winshell
from pathlib import Path


def resolve_shortcut(path):
    shortcut = winshell.shortcut(str(path))
    return shortcut.path


DIR_FILE = Path(__file__).parent.absolute()  # /src
DIR_DATA = DIR_FILE.parent / "data"  # /data
DIR_PROCESSED_INPUT = Path(resolve_shortcut(DIR_DATA / "processed.lnk"))  # /data/processed
DIR_PROCESSED_OUTPUT = DIR_DATA / "processed-crop"  # /data/sanitycheck

filenameStart = ["CHUM", "CHUP", "CHUS", "CHUV", "MDA", "HGJ", "HMR"]

ctSpacings = {clinicName: [] for clinicName in filenameStart}


def calculate_avg_point(label_image):
    indices = np.argwhere(sitk.GetArrayFromImage(label_image) == 1)
    avg_point = np.mean(indices, axis=0)
    print(f"\nAverage point for the largest connected component: {avg_point}")
    return avg_point


def crop_image(image, label_image, avg_point, target_size):
    half_size = np.array(target_size) // 2
    padding = [(np.max(half_size), np.max(half_size))] * 3
    padded_image = np.pad(sitk.GetArrayFromImage(image), padding, mode="constant")  # [D,H,W]
    padded_label = np.pad(sitk.GetArrayFromImage(label_image), padding, mode="constant")

    avg_point = avg_point + np.max(half_size)
    crop_start = (avg_point - half_size).astype(int)
    crop_end = (avg_point + half_size).astype(int)

    cropped_image = padded_image[crop_start[0] : crop_end[0], crop_start[1] : crop_end[1], crop_start[2] : crop_end[2]]
    cropped_label = padded_label[crop_start[0] : crop_end[0], crop_start[1] : crop_end[1], crop_start[2] : crop_end[2]]

    cropped_image = sitk.GetImageFromArray(cropped_image)
    cropped_label = sitk.GetImageFromArray(cropped_label)

    # resampler = sitk.ResampleImageFilter()
    # resampler.SetSize(target_size)
    # resampler.SetOutputOrigin(cropped_image.GetOrigin())
    # resampler.SetOutputSpacing([1,1,3])
    # resampler.SetOutputDirection(cropped_label.GetDirection())
    # resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    # cropped_label = resampler.Execute(cropped_label)

    return cropped_image, cropped_label


# Define the target size
target_size = [96, 96, 96]  # replace with your desired size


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
            ct_file = Path(DIR_PROCESSED_INPUT) / f"{name}-{formatted_number}_Rescaled_CT.nii.gz"
            pt_file = Path(DIR_PROCESSED_INPUT) / f"{name}-{formatted_number}_Rescaled_PT.nii.gz"
            label_file = Path(DIR_PROCESSED_INPUT) / f"{name}-{formatted_number}_Rescaled_Label.nii.gz"
            if ct_file.exists() and pt_file.exists() and label_file.exists():
                ct_image = sitk.ReadImage(ct_file)
                label_image = sitk.ReadImage(label_file)
                pt_image = sitk.ReadImage(pt_file)
                print(" - - Patient: ", f"{name}-{num_str}")
                # Calculate the average point for the largest connected component
                avg_point_primary = calculate_avg_point(label_image)
                if avg_point_primary[0] == np.nan or avg_point_primary[1] == np.nan or avg_point_primary[2] == np.nan:
                    print("NaN found")
                    continue

                # Crop the images based on the average point of the largest connected component
                cropped_ct_primary, cropped_label_primary = crop_image(
                    ct_image, label_image, avg_point_primary, target_size
                )
                cropped_pt_primary, _ = crop_image(pt_image, label_image, avg_point_primary, target_size)

                sitk.WriteImage(
                    cropped_ct_primary, Path(DIR_PROCESSED_OUTPUT) / f"{name}-{formatted_number}_Cropped_CT.nii.gz"
                )
                sitk.WriteImage(
                    cropped_pt_primary, Path(DIR_PROCESSED_OUTPUT) / f"{name}-{formatted_number}_Cropped_PT.nii.gz"
                )
                sitk.WriteImage(
                    cropped_label_primary,
                    Path(DIR_PROCESSED_OUTPUT) / f"{name}-{formatted_number}_Cropped_Label.nii.gz",
                )
                print(" - - - Done")
        except Exception as e:
            print(e)
            continue
