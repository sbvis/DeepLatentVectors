import os
import pdb
import traceback
import numpy as np
import SimpleITK as sitk
import shutil

output_folder = "RescaledImages"
input_folder_labels = "E:/AutoEncodersDatasets/Hecktor2022/hecktor2022/labelsTr/"
input_folder = "E:/AutoEncodersDatasets/Hecktor2022/hecktor2022/imagesTr/"
filenameStart = ["CHUM", "CHUP", "CHUS", "CHUV", "MDA", "HGJ", "HMR"]

ctSpacings = {clinicName: [] for clinicName in filenameStart}
DEBUG = True

for name in filenameStart:
    print(" - Clinic: ", name)
    data_folder_input = input_folder
    data_folder_input_labels = input_folder_labels
    data_folder_output = output_folder

    # Create output folder if it doesn't exist
    os.makedirs(data_folder_output, exist_ok=True)

    for num_str in range(1, 600):
        formatted_number = str(num_str).zfill(3)

        if num_str > 500:
            continue

        ct_file = os.path.join(data_folder_input, f"{name}-{formatted_number}__CT.nii.gz")
        pt_file = os.path.join(data_folder_input, f"{name}-{formatted_number}__PT.nii.gz")
        label_file = os.path.join(data_folder_input_labels, f"{name}-{formatted_number}.nii.gz")

        if not all(os.path.exists(file) for file in [ct_file, pt_file, label_file]):
            # print("CT path:", ct_file)
            # print("PT path:", pt_file)
            # print("Label path:", label_file)
            # print(f"Files not found: CT - {os.path.exists(ct_file)}, PT - {os.path.exists(pt_file)}, Label - {os.path.exists(label_file)}")
            continue
        print(f"  --- {name}-{formatted_number}")

        if DEBUG:
            # Get ctpacing
            reader = sitk.ImageFileReader()

            # Set the file name
            reader.SetFileName(ct_file)

            # Load the image header
            reader.LoadPrivateTagsOn()
            reader.ReadImageInformation()

            # Now you can access the header information
            ctSpacing = reader.GetSpacing()
            ctSpacings[name].append(ctSpacing)

        elif 0:
            petImg = sitk.ReadImage(pt_file)
            ctImg = sitk.ReadImage(ct_file)
            labelImg = sitk.ReadImage(label_file)

            # Resample PET image
            resample_pet = sitk.ResampleImageFilter()
            resample_pet.SetReferenceImage(ctImg)
            resample_pet.SetOutputSpacing(ctImg.GetSpacing())
            resample_pet.SetSize(ctImg.GetSize())
            resample_pet.SetOutputDirection(ctImg.GetDirection())
            resample_pet.SetOutputOrigin(ctImg.GetOrigin())
            resample_pet.SetTransform(sitk.Transform())
            resample_pet.SetDefaultPixelValue(0)
            resampled_pt = resample_pet.Execute(petImg)

            # Resample label image
            resample_label = sitk.ResampleImageFilter()
            resample_label.SetReferenceImage(ctImg)
            resample_label.SetOutputSpacing(ctImg.GetSpacing())
            resample_label.SetSize(ctImg.GetSize())
            resample_label.SetOutputDirection(ctImg.GetDirection())
            resample_label.SetOutputOrigin(ctImg.GetOrigin())
            resample_label.SetTransform(sitk.Transform())
            resample_label.SetDefaultPixelValue(0)
            resampled_label = resample_label.Execute(labelImg)

            # Save resampled PET image
            sitk.WriteImage(
                resampled_pt, os.path.join(data_folder_output, f"{name}-{formatted_number}_Rescaled_PT.nii.gz")
            )

            # Copy original CT image to the output folder
            shutil.copy(ct_file, os.path.join(data_folder_output, f"{name}-{formatted_number}_CT.nii.gz"))

            # Save resampled label image
            sitk.WriteImage(
                resampled_label, os.path.join(data_folder_output, f"{name}-{formatted_number}_Rescaled_Label.nii.gz")
            )

            print(
                "File:",
                formatted_number,
                "- size -->  PET:",
                resampled_pt.GetSize(),
                " || Label:",
                resampled_label.GetSize(),
                " || CT:",
                ctImg.GetSize(),
            )


if DEBUG:
    try:
        import matplotlib.pyplot as plt

        f, axarr = plt.subplots(2, 4, figsize=(15, 7))
        row = 0
        column = 0
        for clinicId, clinicaName in enumerate(ctSpacings):
            zVals = [x[2] for x in ctSpacings[clinicaName]]
            axarr[row, column].hist([x[0] for x in ctSpacings[clinicaName]], bins=10, label="x", color="r", alpha=0.5)
            # axarr[row,column].hist([x[1] for x in ctSpacings[clinicaName]], bins=10,label='y', color='g', alpha=0.5)
            # axarr[row,column].hist([x[2] for x in ctSpacings[clinicaName]], bins=10, label='z', color='b', alpha=0.5)
            axarr[row, column].set_ylim([0, 120])
            zUnique = np.unique([round(each, 2) for each in np.unique(zVals)])
            # axarr[row,column].set_title(clinicaName + '\nz=' + str(zUnique))
            axarr[row, column].set_title(clinicaName)
            print(clinicId, clinicaName, row, column)
            if clinicId == 3:
                row += 1
                column = 0
            else:
                column += 1

        # plt.show()
        plt.tight_layout()
        plt.savefig("plot/" + name + str(num_str) + "x.png")
        plt.show()
        plt.close()

    except Exception:
        traceback.print_exc()
        pdb.set_trace()
