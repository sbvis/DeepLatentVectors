"""
- raw/
- processed1/ --> PET/Label mapped to CT i.e. CT-based-rescaling (of pixel-space and dimensions)
- processed2/ --> all mapped to [1,1,3] i.e. global-pxielspace-rescaling
"""

import SimpleITK as sitk
import numpy as np
import csv
import winshell
from pathlib import Path
from scipy import ndimage


def resolve_shortcut(path):
    shortcut = winshell.shortcut(str(path))
    return shortcut.path


DIR_FILE = Path(__file__).parent.absolute()  # /src
DIR_DATA = DIR_FILE.parent / "data"  # /data
DIR_PROCESSED_INPUT = DIR_DATA / "processed-crop"  # /data/processed
DIR_PROCESSED_OUTPUT = DIR_DATA / "sanitycheck"  # /data/sanitycheck

filenameStart = ["CHUM", "CHUP", "CHUS", "CHUV", "MDA", "HGJ", "HMR"]

ctSpacings = {clinicName: [] for clinicName in filenameStart}


def connected_component_analysis(label_array):
    # Find connected components in the label_array

    # Initialize dictionary to store voxel counts for each component
    component_voxel_counts = {1: [], 2: []}

    for labelId in [1, 500]:
        labeled_array, num_components = ndimage.label(label_array == labelId)

        # Iterate through each connected component
        for component_label in range(1, num_components + 1):
            # Extract voxels of the current component
            component_voxels = labeled_array == component_label

            # Count the number of voxels in the component
            voxel_count = np.sum(component_voxels)

            # Store the voxel count in the dictionary
            component_voxel_counts[labelId].append(voxel_count)

    return component_voxel_counts


def calculate_tumor_voxels(ct_array, label_array):

    # Extract tumor voxels based on labels
    ct_tumor_voxelsGTVp = ct_array[label_array == 1]
    ct_tumor_voxelsGTVn = ct_array[label_array == 2]

    # Calculate voxel counts
    CT_tumor_count_GTVp = ct_tumor_voxelsGTVp.size
    CT_tumor_count_GTVn = ct_tumor_voxelsGTVn.size
    return CT_tumor_count_GTVp, CT_tumor_count_GTVn


with open(Path(DIR_PROCESSED_OUTPUT) / "sanitycheck1.csv", "w", newline="") as csvfile:
    fieldnames = [
        "Iter",
        "Patient",
        "Labels",
        "Voxel Counts",  # 'Voxel Count' --> [0={}, 1={}, 2={}], 'Voxel Counts' --> [0={}, 1={}, 2={{}, {}, {}}] depending on CCA
        "CT_Shape",
        "CT_Spacing",
        "PT_Shape",
        "PT_Spacing",
        "GTVp_Volume",
        "GTVn_Volume",
        "Total_Volume",
    ]

    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for name in filenameStart:
        print(" - Clinic: ", name)

        # Step 0 -Init
        if not Path(DIR_PROCESSED_INPUT).exists():
            raise Exception(f"Raw data folder not found: {DIR_PROCESSED_INPUT}")
        if not Path(DIR_PROCESSED_OUTPUT).exists():
            Path.mkdir(DIR_PROCESSED_OUTPUT, exist_ok=True)

        for num_str in range(1, 600):
            formatted_number = str(num_str).zfill(3)

            if num_str > 500:
                continue

            ct_file = Path(DIR_PROCESSED_INPUT) / f"{name}-{formatted_number}_Cropped_CT.nii.gz"
            pt_file = Path(DIR_PROCESSED_INPUT) / f"{name}-{formatted_number}_Cropped_PT.nii.gz"
            label_file = Path(DIR_PROCESSED_INPUT) / f"{name}-{formatted_number}_Cropped_Label.nii.gz"
            if ct_file.exists() and pt_file.exists() and label_file.exists():
                ct_image = sitk.ReadImage(ct_file)
                label_image = sitk.ReadImage(label_file)
                pt_image = sitk.ReadImage(pt_file)
                print(" - - Patient: ", f"{name}-{num_str}")

                # Perform image registration if necessary

                ct_array = sitk.GetArrayFromImage(ct_image)
                label_array = sitk.GetArrayFromImage(label_image)
                pt_array = sitk.GetArrayFromImage(pt_image)

                unique_values, counts = np.unique(label_array, return_counts=True)
                voxel_counts = connected_component_analysis(label_array)

                voxel_size_ct = np.prod(ct_image.GetSpacing())
                voxel_size_pt = np.prod(pt_image.GetSpacing())

                (CT_tumor_count_GTVp, CT_tumor_count_GTVn) = calculate_tumor_voxels(ct_array, label_array)
                # (PT_tumor_count_GTVp,PT_tumor_count_GTVn) = calculate_tumor_voxels(pt_array, label_array)

                # Calculate volumes
                CT_tumor_volume_GTVp = CT_tumor_count_GTVp * voxel_size_ct
                CT_tumor_volume_GTVn = CT_tumor_count_GTVn * voxel_size_ct

                # Calculate total volumes
                totalVolume = CT_tumor_volume_GTVp + CT_tumor_volume_GTVn
                # Write results to CSV
                writer.writerow(
                    {
                        "Iter": num_str,
                        "Patient": f"{name}-{num_str}",
                        "Labels": dict(zip(unique_values, counts)),
                        "Voxel Counts": voxel_counts,
                        "CT_Shape": ct_array.shape,
                        "CT_Spacing": ct_image.GetSpacing(),
                        "PT_Shape": pt_array.shape,
                        "PT_Spacing": pt_image.GetSpacing(),
                        "GTVp_Volume": CT_tumor_volume_GTVp,
                        "GTVn_Volume": CT_tumor_volume_GTVn,
                        "Total_Volume": totalVolume,
                    }
                )


"""
pdb.set_trace = lambda:None
"""
