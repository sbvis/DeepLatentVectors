"""
- raw/
- processed1/ --> PET/Label mapped to CT i.e. CT-based-rescaling (of pixel-space and dimensions)
- processed2/ --> all mapped to [1,1,3] i.e. global-pxielspace-rescaling
"""
import SimpleITK as sitk
import numpy as np
import os
import csv

def calculate_tumor_volumes(ct_array, pt_array, label_array, voxel_size):
    ct_tumor_voxelsGTVp = ct_array[label_array == 1]
    pt_tumor_voxelsGTVp = pt_array[label_array == 1]
    ct_tumor_voxelsGTVn = ct_array[label_array == 2]
    pt_tumor_voxelsGTVn = pt_array[label_array == 2]

    CT_tumor_volume_GTVp = ct_tumor_voxelsGTVp.size * voxel_size
    PT_tumor_volume_GTVp = pt_tumor_voxelsGTVp.size * voxel_size
    CT_tumor_volume_GTVn = ct_tumor_voxelsGTVn.size * voxel_size
    PT_tumor_volume_GTVn = pt_tumor_voxelsGTVn.size * voxel_size

    return CT_tumor_volume_GTVp, PT_tumor_volume_GTVp, CT_tumor_volume_GTVn, PT_tumor_volume_GTVn

def main():
    with open('output-rescaled-{}{}{}.csv'.format(), 'w', newline='') as csvfile:
        fieldnames = ['Iter', 'Patient', 'Labels', 'Voxel Count', 'Voxel Counts'  # 'Voxel Count' --> [0={}, 1={}, 2={}], 'Voxel Counts' --> [0={}, 1={}, 2={{}, {}, {}}] depending on CCA
                      'CT_Shape', 'CT_Spacing', 'PT_Shape', 'PT_Spacing',
                      'GTVp_Volume', 'GTVn_Volume', 'GTVn_Volumes'
                      'Total_Volume']
        
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        data_folder = "C:/Users/soumyadeep/AutoEncoderCodes/EditImage/data/RescaledImages/CroppedImages/CroppedImagesBoth"

        for i in range(1, 66):
            num_str = str(i).zfill(3)
            ct_file = os.path.join(data_folder, f"CHUM-{num_str}__Cropped_CT_Both.nii.gz")
            pt_file = os.path.join(data_folder, f"CHUM-{num_str}__Cropped_PT_Both.nii.gz")
            label_file = os.path.join(data_folder, f"CHUM-{num_str}__Cropped_Label_Both.nii.gz")

            if not all(os.path.exists(file) for file in [ct_file, pt_file, label_file]):
                print(f"Files not found: CT - {os.path.exists(ct_file)}, PT - {os.path.exists(pt_file)}, Label - {os.path.exists(label_file)}")
                continue

            ct_image = sitk.ReadImage(ct_file)
            label_image = sitk.ReadImage(label_file)
            pt_image = sitk.ReadImage(pt_file)

            # Perform image registration if necessary

            ct_array = sitk.GetArrayFromImage(ct_image)
            label_array = sitk.GetArrayFromImage(label_image)
            pt_array = sitk.GetArrayFromImage(pt_image)

            unique_values, counts = np.unique(label_array, return_counts=True)

            voxel_size = np.prod(ct_image.GetSpacing()) / 10.0  # Convert from mm to cm [NOTE: Keep it mm3]

            (CT_tumor_volume_GTVp, PT_tumor_volume_GTVp,
             CT_tumor_volume_GTVn, PT_tumor_volume_GTVn) = calculate_tumor_volumes(
                ct_array, pt_array, label_array, voxel_size
            )

            writer.writerow({
                'Iteration': i,
                'Unique_Label_Values': unique_values,
                'Counts': counts,
                'CT_Shape': ct_array.shape,
                'CT_Spacing': ct_image.GetSpacing(),
                'PT_Shape': pt_array.shape,
                'PT_Spacing': pt_image.GetSpacing(),
                'CT_Tumor_Volume_GTVp': CT_tumor_volume_GTVp,
                'PT_Tumor_Volume_GTVp': PT_tumor_volume_GTVp,
                'Total_Tumor_Volume_GTVp': CT_tumor_volume_GTVp + PT_tumor_volume_GTVp,
                'CT_Tumor_Volume_GTVn': CT_tumor_volume_GTVn,
                'PT_Tumor_Volume_GTVn': PT_tumor_volume_GTVn,
                'Total_Tumor_Volume_GTVn': CT_tumor_volume_GTVn + PT_tumor_volume_GTVn,
                'Total_Tumor_Volume_GTVp_and_GTVn':
                    CT_tumor_volume_GTVp + PT_tumor_volume_GTVp + CT_tumor_volume_GTVn + PT_tumor_volume_GTVn,
                'Total_CT_Tumor_Volume': CT_tumor_volume_GTVp + CT_tumor_volume_GTVn,
                'Total_PT_Tumor_Volume': PT_tumor_volume_GTVp + PT_tumor_volume_GTVn,
                'File_Name': f"CHUM-{num_str}",
                'VolumeUnit': "cm3"
            })

if __name__ == "__main__":
    main()
