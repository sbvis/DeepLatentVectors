import pdb
import winshell
import traceback
import numpy as np
from pathlib import Path
import SimpleITK as sitk
import matplotlib.pyplot as plt


def resolve_shortcut(path):
    shortcut = winshell.shortcut(str(path))
    return shortcut.path


DIR_FILE = Path(__file__).parent.absolute()  # /src
DIR_DATA = DIR_FILE.parent / "data"  # /data
DIR_RAW = Path(resolve_shortcut(DIR_DATA / "raw.lnk"))  # /data/RawImages
DIR_RAW_SCANS = DIR_RAW / "imagesTr"  # /data/RawImages/scans
DIR_RAW_LABELS = DIR_RAW / "labelsTr"  # /data/RawImages/labels
DIR_PROCESSED = DIR_DATA / "processed"  # /data/ProcessedImages

filenameStart = ["CHUM", "CHUP", "CHUS", "CHUV", "MDA", "HGJ", "HMR"]

ctSpacings = {clinicName: [] for clinicName in filenameStart}
DEBUG = True


def process1():
    pass


def plot(resampled_ct, resampled_pet, resampled_label, gtvSlice=None):

    try:
        f, axarr = plt.subplots(1, 3, figsize=(15, 15))

        resampleLabel = sitk.GetArrayFromImage(resampled_label)  # [D,H,W]
        if gtvSlice is None:
            gtvVoxelCount = np.sum(resampleLabel == 1, axis=(1, 2))  # [D]
            gtvSlice = np.argmax(gtvVoxelCount)

        ctSlice = sitk.GetArrayFromImage(resampled_ct)[gtvSlice]
        petSlice = sitk.GetArrayFromImage(resampled_pet)[gtvSlice]
        labelSlice = resampleLabel[gtvSlice]

        axarr[0].imshow(ctSlice, cmap="gray")
        axarr[0].contour(labelSlice, colors="g")
        axarr[0].set_title("CT (Slice {})".format(gtvSlice))
        axarr[1].imshow(petSlice, cmap="gray")
        axarr[1].contour(labelSlice, colors="g")
        axarr[1].set_title("PET")
        axarr[2].imshow(ctSlice, cmap="gray")
        axarr[2].imshow(petSlice, cmap="hot", alpha=0.5)
        axarr[2].contour(labelSlice, colors="g")
        axarr[2].set_title("CT+PET")
        plt.show(block=False)
    except Exception:
        traceback.print_exc()


for name in filenameStart:
    print(" - Clinic: ", name)

    # Step 0 -Init
    if not Path(DIR_RAW).exists():
        raise Exception(f"Raw data folder not found: {DIR_RAW}")
    if not Path(DIR_PROCESSED).exists():
        Path.mkdir(DIR_PROCESSED, exist_ok=True)

    for num_str in range(1, 600):
        formatted_number = str(num_str).zfill(3)

        if num_str > 500:
            continue

        ct_file = Path(DIR_RAW_SCANS) / f"{name}-{formatted_number}__CT.nii.gz"
        pt_file = Path(DIR_RAW_SCANS) / f"{name}-{formatted_number}__PT.nii.gz"
        label_file = Path(DIR_RAW_LABELS) / f"{name}-{formatted_number}.nii.gz"
        if ct_file.exists() and pt_file.exists() and label_file.exists():
            print(f"  --- {name}-{formatted_number}")
            petImg = sitk.ReadImage(pt_file)
            ctImg = sitk.ReadImage(ct_file)
            labelImg = sitk.ReadImage(label_file)
            try:
                assert ctImg.GetSize() == labelImg.GetSize(), (
                    f"CT and Label image sizes do not match for {name}-{formatted_number} || Sizes: {ctImg.GetSize()} vs {labelImg.GetSize()}"
                )
                # Step 1 - Respace CT/Label to global spacing
                globalSpacing = [1, 1, 3]
                # build reference size according to ratio between original image spacing and globalSpacing
                reference_size_ct = [
                    int(ctImg.GetSize()[0] * ctImg.GetSpacing()[0] / globalSpacing[0]),
                    int(ctImg.GetSize()[1] * ctImg.GetSpacing()[1] / globalSpacing[1]),
                    int(ctImg.GetSize()[2] * ctImg.GetSpacing()[2] / globalSpacing[2]),
                ]

                reference_image_ct = sitk.Image(reference_size_ct, ctImg.GetPixelIDValue())
                reference_image_ct.SetSpacing(globalSpacing)
                reference_image_ct.SetOrigin(ctImg.GetOrigin())

                reference_image_pet = sitk.Image(reference_size_ct, petImg.GetPixelIDValue())
                reference_image_pet.SetSpacing(globalSpacing)
                reference_image_pet.SetOrigin(ctImg.GetOrigin())

                reference_image_label = sitk.Image(reference_size_ct, labelImg.GetPixelIDValue())
                reference_image_label.SetSpacing(globalSpacing)
                reference_image_label.SetOrigin(ctImg.GetOrigin())

                resampled_ct = sitk.Resample(ctImg, reference_image_ct, sitk.Transform(), sitk.sitkBSpline, 0.0)
                resampled_label = sitk.Resample(
                    labelImg, reference_image_label, sitk.Transform(), sitk.sitkNearestNeighbor, 0.0
                )
                resampled_pet = sitk.Resample(petImg, reference_image_pet, sitk.Transform(), sitk.sitkBSpline, 0.0)
                assert len(np.unique(sitk.GetArrayFromImage(resampled_label))) >= 2, (
                    f"Label image has less than 2 unique values for {name}-{formatted_number}"
                )

                # Save resampled PET image
                sitk.WriteImage(resampled_pet, Path(DIR_PROCESSED) / f"{name}-{formatted_number}_Rescaled_PT.nii.gz")
                sitk.WriteImage(resampled_ct, Path(DIR_PROCESSED) / f"{name}-{formatted_number}_Rescaled_CT.nii.gz")
                sitk.WriteImage(
                    resampled_label, Path(DIR_PROCESSED) / f"{name}-{formatted_number}_Rescaled_Label.nii.gz"
                )
                print(
                    "File:",
                    formatted_number,
                    "- size -->  PET:",
                    resampled_pet.GetSize(),
                    " || Label:",
                    resampled_label.GetSize(),
                    " || CT:",
                    resampled_ct.GetSize(),
                )

                # plot(resampled_ct, resampled_pet, resampled_label, gtvSlice=None)
                # pdb.set_trace()

            except Exception as e:
                print("Error processing file:", formatted_number)
                print("Error:", e)
                traceback.print_exc()
                pdb.set_trace()

if __name__ == "__main__":
    # Step 1 - Rescale the PET to the same size as the CT image
    if 1:
        process1()

    # Step 2 - Map all patient-scans to the same voxel spacing
    if 0:
        pass

    # Step 3 - Crop subvolume from CT and PETc
    if 0:
        pass
