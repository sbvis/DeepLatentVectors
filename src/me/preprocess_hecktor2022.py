"""


Steps
0. Note: Use resampled data for this script (./preprocess_resample_2022_fromorganizers.py)
1. Crop the data around the mid point of GTVp (i.e., the primary tumor)
"""

import pdb
import tqdm
import random
import traceback
import os
import numpy as np
from pathlib import Path
import SimpleITK as sitk
from collections import Counter
import matplotlib.pyplot as plt

DIR_THIS = Path(__file__).parent.absolute()
DIR_SRC = DIR_THIS.parent.absolute()
DIR_MAIN = DIR_SRC.parent.absolute()

EXT_NII_GZ = ".nii.gz"
SUFFIX_CT = "__CT"
SUFFIX_PT = "__PT"

FILENAME_ANALYTICS = "analytics_cropped_hecktor2022.csv"
COLUMN_IDX = "Iter"
COLUMN_HOSPITAL = "Hospital"
COLUMN_PATIENT = "Patient"
COLUMN_LABELS = "Labels"
COLUMN_CT_SHAPE = "CT_Shape"
COLUMNS_CT_SPACING = "CT_Spacing"
COLUMN_BRAIN_THRESHOLD = "Brain Threshold"

analyticsObj = {
    COLUMN_IDX: [],
    COLUMN_HOSPITAL: [],
    COLUMN_PATIENT: [],
    COLUMN_LABELS: [],
    COLUMN_CT_SHAPE: [],
    COLUMNS_CT_SPACING: [],
    COLUMN_BRAIN_THRESHOLD: [],
}


def getPatientNames(dirData):
    data_dir = Path(dirData)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Resampled data directory does not exist: {data_dir}")

    patient_names = set()
    for path_file in data_dir.glob(f"*{EXT_NII_GZ}"):
        file_name = path_file.name
        if SUFFIX_CT in file_name:
            patient_name = file_name.split(SUFFIX_CT)[0]
        elif SUFFIX_PT in file_name:
            patient_name = file_name.split(SUFFIX_PT)[0]
        else:
            patient_name = file_name.removesuffix(EXT_NII_GZ)
        patient_names.add(patient_name)

    return sorted(patient_names)


def plotWithOG(ctArray, ctCompareArray, totalSliceToShow=5, startSlice=40, endSlice=60):

    try:
        maxSlice = ctArray.shape[0] - 1
        sliceCount = (endSlice - startSlice) // totalSliceToShow

        f, axarr = plt.subplots(totalSliceToShow, 2)
        _ = [
            axarr[id, 0].imshow(ctArray[maxSlice - i], cmap="gray")
            for id, i in enumerate(range(startSlice, endSlice, sliceCount))
        ]
        _ = [
            axarr[id, 1].imshow(ctCompareArray[maxSlice - i], cmap="gray")
            for id, i in enumerate(range(startSlice, endSlice, sliceCount))
        ]
        plt.show(block=False)

        print(np.unique(ctCompareArray))

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


def plotWithOG2(ctArray, ptArray, ctCompareArray, totalSliceToShow=5, startSlice=40, endSlice=60):

    try:
        maxSlice = ctArray.shape[0] - 1
        sliceCount = (endSlice - startSlice) // totalSliceToShow

        f, axarr = plt.subplots(totalSliceToShow, 3)
        axarr[0, 0].set_title("CT")
        axarr[0, 1].set_title("PT")
        axarr[0, 2].set_title("Thresholded")
        _ = [
            axarr[id, 0].imshow(ctArray[maxSlice - i], cmap="gray")
            for id, i in enumerate(range(startSlice, endSlice, sliceCount))
        ]
        _ = [
            axarr[id, 1].imshow(ptArray[maxSlice - i], cmap="gray")
            for id, i in enumerate(range(startSlice, endSlice, sliceCount))
        ]
        _ = [
            axarr[id, 2].imshow(ctCompareArray[maxSlice - i], cmap="gray")
            for id, i in enumerate(range(startSlice, endSlice, sliceCount))
        ]
        plt.show(block=False)

        print(np.unique(ctCompareArray))
        pdb.set_trace()

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


def plot3DSurface(binaryMask, boundingBoxCoords, midPoint, bottomPointOG, bottomPointMod):
    """
    Params
    ------
    binaryMask: [depth, H,W]
    boundingBoxCoords: [hStart, wStart, depthStart, hLen, wLen, depthLen]
    """

    try:
        from skimage import measure
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        verts, faces, normals, values = measure.marching_cubes(binaryMask, 0.5, step_size=3)

        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection="3d")

        ax.set_xlabel("z-axis")
        ax.set_zlabel("Ear-to-ear axis")
        ax.set_ylabel("Back-to-nose axis")

        mesh = Poly3DCollection(verts[faces])
        mesh.set_edgecolor("k")
        mesh.set_alpha(0.5)

        ax.add_collection3d(mesh)
        ax.set_xlim(0, binaryMask.shape[0])
        ax.set_ylim(0, binaryMask.shape[1])
        ax.set_zlim(0, binaryMask.shape[2])

        # print the min and max (x,y,z) containing a value > 0 in binaryMask
        # print (np.min(voxelIdxs[:,0]), np.max(voxelIdxs[:,0]), np.max(voxelIdxs[:,0]) - np.min(voxelIdxs[:,0])

        # Plot the mid point
        ax.scatter(*midPoint[::-1], c="r", marker="o")
        ax.scatter(*bottomPointOG[::-1], c="b", marker="o")
        ax.scatter(*bottomPointMod[::-1], c="g", marker="o")

        # plot the bounding box
        startPoint = boundingBoxCoords[:3][::-1]
        lenDepth, lenH, lenW = boundingBoxCoords[3:][::-1]

        ax.scatter(*startPoint, c="r", marker="o")
        ax.plot(
            [startPoint[0], startPoint[0] + lenDepth],
            [startPoint[1], startPoint[1]],
            [startPoint[2], startPoint[2]],
            c="r",
        )
        ax.plot(
            [startPoint[0], startPoint[0]], [startPoint[1], startPoint[1] + lenH], [startPoint[2], startPoint[2]], c="r"
        )
        ax.plot(
            [startPoint[0], startPoint[0]], [startPoint[1], startPoint[1]], [startPoint[2], startPoint[2] + lenW], c="r"
        )

        ax.plot(
            [startPoint[0] + lenDepth, startPoint[0] + lenDepth],
            [startPoint[1], startPoint[1] + lenH],
            [startPoint[2], startPoint[2]],
            c="r",
        )
        ax.plot(
            [startPoint[0], startPoint[0]],
            [startPoint[1] + lenH, startPoint[1] + lenH],
            [startPoint[2], startPoint[2] + lenW],
            c="r",
        )
        ax.plot(
            [startPoint[0], startPoint[0] + lenDepth],
            [startPoint[1], startPoint[1]],
            [startPoint[2] + lenW, startPoint[2] + lenW],
            c="r",
        )
        # .
        # .

        plt.show(block=False)

    except Exception:
        traceback.print_exc()
        pdb.set_trace()


def cropPatientsv2(
    dirData, dirSave, patientNames, cropSize, moveDepth, moveHeight, skullHUThreshold, debug=False, debug3D=False
):

    try:
        for patientName in patientNames:
            # Step 0 - Get the paths
            if 1:
                pathCT = Path(dirData).joinpath(patientName + SUFFIX_CT + EXT_NII_GZ)
                pathPT = Path(dirData).joinpath(patientName + SUFFIX_PT + EXT_NII_GZ)
                pathLabel = Path(dirData).joinpath(patientName + EXT_NII_GZ)

                if not pathCT.exists():
                    print(" - - CT not found: ", pathCT)
                    continue
                if not pathPT.exists():
                    print(" - - PT not found: ", pathPT)
                    continue
                if not pathLabel.exists():
                    print(" - - Label not found: ", pathLabel)
                    continue

            # Step 1 - Load the data
            if 1:
                ctImage = sitk.ReadImage(str(pathCT))
                ctImage = sitk.Cast(ctImage, sitk.sitkInt16)
                ctArray = sitk.GetArrayFromImage(ctImage)  # [depth, H,W]

            # Step 2 - Threshold the image
            if 1:
                ctImageThresholded = sitk.BinaryThreshold(
                    ctImage, lowerThreshold=skullHUThreshold, upperThreshold=10000, insideValue=1, outsideValue=0
                )
                uniqueValues = np.unique(sitk.GetArrayFromImage(ctImageThresholded))
                if not (uniqueValues == np.array([0, 1])).all():
                    print(" - - - Thresholding failed for: ", patientName)
                    continue
                if 0:
                    plotWithOG(
                        ctArray,
                        sitk.GetArrayFromImage(ctImageThresholded),
                        totalSliceToShow=5,
                        startSlice=40,
                        endSlice=60,
                    )  # [NOTE: Here 0th slice is cranial, and last slice is caudal]
                    pdb.set_trace()

            # Step 3 - Perform connected component analysis
            if 1:
                connectedComponentFilter = sitk.ConnectedComponentImageFilter()
                connectedComponentFilter.SetFullyConnected(True)
                ctImageConnected = connectedComponentFilter.Execute(ctImageThresholded)

            # Step 4 - Get the largest connected component (and convert to sitk image)
            # NOTE: Here the largest component is the skull in CT (see here https://www.imaios.com/en/e-anatomy/head-and-neck/ct-head-and-neck)
            if 1:
                labelShapeStatisticsFilter = sitk.LabelShapeStatisticsImageFilter()
                labelShapeStatisticsFilter.Execute(ctImageConnected)
                labelSizesObj = {
                    label: labelShapeStatisticsFilter.GetNumberOfPixels(label)
                    for label in range(1, labelShapeStatisticsFilter.GetNumberOfLabels())
                }
                labelSizes = list(labelSizesObj.values())
                maxLabelSize = max(labelSizes)
                maxLabelIndex = labelSizes.index(maxLabelSize)
                maxLabelIndexActual = maxLabelIndex + 1
                ctImageLargestComponent = sitk.Equal(ctImageConnected, maxLabelIndexActual)
                if not (np.unique(sitk.GetArrayFromImage(ctImageLargestComponent)) == np.array([0, 1])).all():
                    print(" - - - Connected component analysis failed for: ", patientName)
                    continue
                if 0:
                    plotWithOG(
                        ctArray,
                        sitk.GetArrayFromImage(ctImageLargestComponent),
                        totalSliceToShow=5,
                        startSlice=40,
                        endSlice=60,
                    )
                    pdb.set_trace()

            # Step 5 - Find max slice of ctImageLargestComponent (for debug: and then from (0,maxSlice), set the values of PET as 0)
            if 1:
                ctArrayLargestComponent = sitk.GetArrayFromImage(ctImageLargestComponent)
                maxSliceLargestComponent = np.argmax(np.sum(ctArrayLargestComponent, axis=(1, 2)) > 0)

                if debug:
                    ptImage = sitk.ReadImage(str(pathPT))
                    ptArray = sitk.GetArrayFromImage(ptImage)
                    ptArrayThresholded = np.array(ptArray, copy=True)
                    ptArrayThresholded[maxSliceLargestComponent:] = 0
                    ptArrayThresholded[0, 0, 0] = np.max(ptArray)  # for easy visualization in 3D Slicer
                    if 0:
                        plotWithOG2(
                            ctArray, ptArray, ptArrayThresholded, totalSliceToShow=5, startSlice=40, endSlice=60
                        )  # [NOTE: For this function, 0th slice is cranial, and last slice is caudal]

            # Step 6 - Find bounding box of the largest component
            if 1:
                ctImageLargestComponent = sitk.GetImageFromArray(ctArrayLargestComponent)  # [depth,H,W]
                ctImageLargestComponent.CopyInformation(ctImage)
                labelShapeStatisticsFilter = sitk.LabelShapeStatisticsImageFilter()
                labelShapeStatisticsFilter.Execute(ctImageLargestComponent)
                boundingBox = labelShapeStatisticsFilter.GetBoundingBox(
                    1
                )  #  [hStart, wStart, depthStart, hLen, wLen, depthLen]
                boundingBox = np.array(boundingBox)
                boundingBox = boundingBox.astype(int)
                midPoint = boundingBox[:3] + boundingBox[3:] // 2  # [h,w,depth]
                bottomPointOG = np.array(midPoint, copy=True)
                bottomPointOG[2] = bottomPointOG[2] - boundingBox[5] // 2
                bottomPointMod = np.array(bottomPointOG, copy=True)

                # Step 6.2 - Move midPoint up by a bit (to include the brainstem)
                if moveDepth is not None:
                    print(" - - - Moving bottomPoint[2] up by: ", moveDepth)
                    bottomPointMod[2] = bottomPointMod[2] + moveDepth
                if moveHeight is not None:
                    print(" - - - Moving bottomPoint[1] up by: ", moveHeight)
                    bottomPointMod[1] = bottomPointMod[1] + moveHeight

                if debug3D:
                    print(
                        " - - - MidPoint (h,w,depth): ",
                        midPoint,
                        " || ctArray (depth,h,w): ",
                        ctArray.shape,
                        " || bottomPointOG: ",
                        bottomPointOG,
                        " || ctArrayLargestComponent: ",
                        ctArrayLargestComponent.shape,
                    )
                    plot3DSurface(ctArrayLargestComponent, boundingBox, midPoint, bottomPointOG, bottomPointMod)
                    pdb.set_trace()

            # Step 7 - Crop the data (but keep the original origin and spacing)
            if 1:
                assert bottomPointMod[2] > cropSize[2], (
                    " - - - [Error] Unable to crop! -->  bottomPointMod[2] <= cropSize[2]"
                )
                zStart = int(bottomPointMod[2] - cropSize[2])
                zEnd = int(bottomPointMod[2])
                hStart = int(bottomPointMod[1] - cropSize[1] // 2)
                hEnd = int(bottomPointMod[1] + cropSize[1] // 2)
                wStart = int(bottomPointMod[0] - cropSize[0] // 2)
                wEnd = int(bottomPointMod[0] + cropSize[0] // 2)

                ctArrayCropped = ctArray[zStart:zEnd, hStart:hEnd, wStart:wEnd]
                ctImageCropped = sitk.GetImageFromArray(ctArrayCropped)

                ptImage = sitk.ReadImage(str(pathPT))
                ptArray = sitk.GetArrayFromImage(ptImage)
                ptArrayCropped = ptArray[zStart:zEnd, hStart:hEnd, wStart:wEnd]
                ptImageCropped = sitk.GetImageFromArray(ptArrayCropped)

                labelImage = sitk.ReadImage(str(pathLabel))
                labelArray = sitk.GetArrayFromImage(labelImage)
                labelArrayCropped = labelArray[zStart:zEnd, hStart:hEnd, wStart:wEnd]
                labelImageCropped = sitk.GetImageFromArray(labelArrayCropped)
                assert np.sum(np.bool(labelArray)) == np.sum(np.bool(labelArrayCropped)), (
                    " - - - Error: labelArrayCropped does not match labelArray"
                )

                # Redo origin for cropped images so they overlay in 3D Slicer
                ctSpacing = ctImage.GetSpacing()
                ctOrigin = ctImage.GetOrigin()
                ctCropOrigin = (
                    np.array(ctOrigin) + np.array([zStart, hStart, wStart]) * ctSpacing
                )  # [NOTE: did not work]
                ctImageCropped.SetSpacing(ctSpacing)
                ctImageCropped.SetOrigin(ctCropOrigin)
                ptImageCropped.SetSpacing(ctSpacing)
                ptImageCropped.SetOrigin(ctCropOrigin)
                labelImageCropped.SetSpacing(ctSpacing)
                labelImageCropped.SetOrigin(ctCropOrigin)

            # Step 99 - Save the data
            if 1:
                Path(dirSave).mkdir(exist_ok=True, parents=True)

                if debug:
                    pathPTThresholded = Path(dirSave).joinpath(
                        patientName + SUFFIX_PT + "__belowBrainThresholded" + EXT_NII_GZ
                    )
                    ptImageThresholded = sitk.GetImageFromArray(ptArrayThresholded)
                    ptImageThresholded.CopyInformation(ptImage)
                    sitk.WriteImage(ptImageThresholded, str(pathPTThresholded))

                pathCTCropped = Path(dirSave).joinpath(patientName + SUFFIX_CT + "__belowBrainCropped" + EXT_NII_GZ)
                pathPTCropped = Path(dirSave).joinpath(patientName + SUFFIX_PT + "__belowBrainCropped" + EXT_NII_GZ)
                pathLabelCropped = Path(dirSave).joinpath(patientName + "__belowBrainCropped" + EXT_NII_GZ)
                sitk.WriteImage(ctImageCropped, str(pathCTCropped))
                sitk.WriteImage(ptImageCropped, str(pathPTCropped))
                sitk.WriteImage(labelImageCropped, str(pathLabelCropped))

    except Exception:
        traceback.print_exc()
        pdb.set_trace()

    # pdb.set_trace()


def cropPatientsv3(
    dirData, dirSave, patientNames, cropSize, moveDepth, moveHeight, brainSUVThresholds, debug=False, debug3D=False
):
    """
    This finds the brain using a SUV threshold and then crops the data around the brain.
    Finally, saves a .csv file with analytics
    """

    try:
        with tqdm.tqdm(total=len(patientNames)) as pbar:
            for patientNum, patientName in enumerate(patientNames):
                try:
                    # Step 0 - Get the paths
                    if 1:
                        pathCT = Path(dirData).joinpath(patientName + SUFFIX_CT + EXT_NII_GZ)
                        pathPT = Path(dirData).joinpath(patientName + SUFFIX_PT + EXT_NII_GZ)
                        pathLabel = Path(dirData).joinpath(patientName + EXT_NII_GZ)

                        if not pathCT.exists():
                            print(" - - CT not found: ", pathCT)
                            continue
                        if not pathPT.exists():
                            print(" - - PT not found: ", pathPT)
                            continue
                        if not pathLabel.exists():
                            print(" - - Label not found: ", pathLabel)
                            continue

                    # Step 1 - Load the data (pt scan)
                    if 1:
                        ptImage = sitk.ReadImage(str(pathPT))

                        ctImage = sitk.ReadImage(str(pathCT))
                        ctImage = sitk.Cast(ctImage, sitk.sitkInt16)
                        ctArray = sitk.GetArrayFromImage(ctImage)  # [depth, H,W]

                    # Step 2 - Threshold the image
                    if 1:
                        print("")
                        for brainSUVThreshold in brainSUVThresholds:
                            print(
                                " - [cropPatientsv3] patientName: ",
                                patientName,
                                " || brainSUVThreshold: ",
                                brainSUVThreshold,
                            )
                            ptImageThresholded = sitk.BinaryThreshold(
                                ptImage,
                                lowerThreshold=brainSUVThreshold,
                                upperThreshold=10000,
                                insideValue=1,
                                outsideValue=0,
                            )
                            uniqueValues = np.unique(sitk.GetArrayFromImage(ptImageThresholded))
                            if not (uniqueValues == np.array([0, 1])).all():
                                print(" - - - Thresholding failed for: ", patientName)
                                continue
                            if debug:
                                plotWithOG(
                                    ctArray,
                                    sitk.GetArrayFromImage(ptImageThresholded),
                                    totalSliceToShow=5,
                                    startSlice=40,
                                    endSlice=60,
                                )  # [NOTE: Here 0th slice is cranial, and last slice is caudal]
                                pdb.set_trace()

                            # Step 3 - Perform connected component analysis
                            if 1:
                                connectedComponentFilter = sitk.ConnectedComponentImageFilter()
                                connectedComponentFilter.SetFullyConnected(True)
                                ptImageConnected = connectedComponentFilter.Execute(ptImageThresholded)

                            # Step 4 - Get the largest connected component (and convert to sitk image)
                            # NOTE: Here the largest component "should" be the brain in PET
                            if 1:
                                labelShapeStatisticsFilter = sitk.LabelShapeStatisticsImageFilter()
                                labelShapeStatisticsFilter.Execute(ptImageConnected)
                                labelSizesObj = {
                                    label: labelShapeStatisticsFilter.GetNumberOfPixels(label)
                                    for label in range(1, labelShapeStatisticsFilter.GetNumberOfLabels())
                                }
                                labelSizes = list(labelSizesObj.values())
                                maxLabelSize = max(labelSizes)
                                maxLabelIndex = labelSizes.index(maxLabelSize)
                                maxLabelIndexActual = maxLabelIndex + 1
                                ptImageLargestComponent = sitk.Equal(ptImageConnected, maxLabelIndexActual)
                                if not (
                                    np.unique(sitk.GetArrayFromImage(ptImageLargestComponent)) == np.array([0, 1])
                                ).all():
                                    print(" - - - Connected component analysis failed for: ", patientName)
                                    continue
                                if debug:
                                    plotWithOG(
                                        ctArray,
                                        sitk.GetArrayFromImage(ptImageLargestComponent),
                                        totalSliceToShow=5,
                                        startSlice=40,
                                        endSlice=60,
                                    )
                                    pdb.set_trace()

                            # Step 5 - Find max slice of ptImageLargestComponent (for debug: and then from (0,maxSlice), set the values of PET as 0)
                            if 1:
                                ptArrayLargestComponent = sitk.GetArrayFromImage(ptImageLargestComponent)
                                maxSliceLargestComponent = np.argmax(np.sum(ptArrayLargestComponent, axis=(1, 2)) > 0)

                                if debug:
                                    ptImage = sitk.ReadImage(str(pathPT))
                                    ptArray = sitk.GetArrayFromImage(ptImage)
                                    ptArrayThresholded = np.array(ptArray, copy=True)
                                    ptArrayThresholded[maxSliceLargestComponent:] = 0
                                    ptArrayThresholded[0, 0, 0] = np.max(ptArray)  # for easy visualization in 3D Slicer
                                    if 0:
                                        plotWithOG2(
                                            ctArray,
                                            ptArray,
                                            ptArrayThresholded,
                                            totalSliceToShow=5,
                                            startSlice=40,
                                            endSlice=60,
                                        )  # [NOTE: For this function, 0th slice is cranial, and last slice is caudal]

                            # Step 6 - Find bounding box of the largest component
                            if 1:
                                ptImageLargestComponent = sitk.GetImageFromArray(ptArrayLargestComponent)  # [depth,H,W]
                                ptImageLargestComponent.CopyInformation(ptImage)
                                labelShapeStatisticsFilter = sitk.LabelShapeStatisticsImageFilter()
                                labelShapeStatisticsFilter.Execute(ptImageLargestComponent)
                                boundingBox = labelShapeStatisticsFilter.GetBoundingBox(
                                    1
                                )  #  [hStart, wStart, depthStart, hLen, wLen, depthLen]
                                boundingBox = np.array(boundingBox)
                                boundingBox = boundingBox.astype(int)
                                midPoint = boundingBox[:3] + boundingBox[3:] // 2  # [h,w,depth]
                                bottomPointOG = np.array(midPoint, copy=True)
                                bottomPointOG[2] = bottomPointOG[2] - boundingBox[5] // 2
                                bottomPointMod = np.array(bottomPointOG, copy=True)

                                # Step 6.2 - Move midPoint up by a bit (to include the brainstem)
                                if moveDepth is not None:
                                    bottomPointMod[2] = bottomPointMod[2] + moveDepth
                                if moveHeight is not None:
                                    bottomPointMod[1] = bottomPointMod[1] + moveHeight

                                if debug3D:
                                    print(
                                        " - - - ctArray (depth,h,w): ",
                                        ctArray.shape,
                                        "  || MidPoint (h,w,depth): ",
                                        midPoint,
                                        " || bottomPointOG: ",
                                        bottomPointOG,
                                        " || bottomPointMod: ",
                                        bottomPointMod,
                                    )
                                    plot3DSurface(
                                        ptArrayLargestComponent, boundingBox, midPoint, bottomPointOG, bottomPointMod
                                    )
                                    pdb.set_trace()
                                    plt.close()

                            # Step 7 - Crop the data (but keep the original origin and spacing)
                            if 1:
                                try:
                                    assert bottomPointMod[2] > cropSize[2], (
                                        " - - - [Error] Unable to crop! -->  bottomPointMod[2] <= cropSize[2]"
                                    )
                                except Exception:
                                    print(
                                        " - - - ctArray (depth,h,w): ",
                                        ctArray.shape,
                                        "  || MidPoint (h,w,depth): ",
                                        midPoint,
                                        " || bottomPointOG: ",
                                        bottomPointOG,
                                        " || bottomPointMod: ",
                                        bottomPointMod,
                                    )
                                    continue

                                hStart = int(bottomPointMod[1] - cropSize[1] // 2)
                                hEnd = int(bottomPointMod[1] + cropSize[1] // 2)
                                wStart = int(bottomPointMod[0] - cropSize[0] // 2)
                                wEnd = int(bottomPointMod[0] + cropSize[0] // 2)
                                zStart = int(bottomPointMod[2] - cropSize[2])
                                zEnd = int(bottomPointMod[2])

                                ctImage = sitk.ReadImage(str(pathCT))
                                ctArray = sitk.GetArrayFromImage(ctImage)
                                ctArrayCropped = ctArray[zStart:zEnd, hStart:hEnd, wStart:wEnd]
                                ctImageCropped = sitk.GetImageFromArray(ctArrayCropped)

                                ptImage = sitk.ReadImage(str(pathPT))
                                ptArray = sitk.GetArrayFromImage(ptImage)
                                ptArray = ptArray * (
                                    1 - ptArrayLargestComponent
                                )  # [NOTE: This is to ensure that the cropped PET does not contain the brain]

                                # [TODO] wherever the value == 0, place a random value?
                                pass

                                ptArrayCropped = ptArray[zStart:zEnd, hStart:hEnd, wStart:wEnd]
                                ptImageCropped = sitk.GetImageFromArray(ptArrayCropped)

                                labelImage = sitk.ReadImage(str(pathLabel))
                                labelArray = sitk.GetArrayFromImage(labelImage)
                                if 1 not in labelArray:
                                    print(" - - - Error: labelArray does not contain 1")
                                if 2 not in labelArray:
                                    print(" - - - Error: labelArray does not contain 2")
                                labelArrayCropped = labelArray[zStart:zEnd, hStart:hEnd, wStart:wEnd]
                                if 1 not in labelArrayCropped:
                                    print(" - - - Error: labelArrayCropped does not contain 1")
                                if 2 not in labelArrayCropped:
                                    print(" - - - Error: labelArrayCropped does not contain 2")
                                labelImageCropped = sitk.GetImageFromArray(labelArrayCropped)
                                totalLabelledVoxelsInit = np.sum(labelArray.astype(bool))
                                totalLabelledVoxelsFinal = np.sum(labelArrayCropped.astype(bool))
                                try:
                                    assert totalLabelledVoxelsFinal > 0.9 * totalLabelledVoxelsInit, (
                                        " - - - Error: labelArrayCropped: {} does not match labelArray: {} || ratio={:.2f}".format(
                                            totalLabelledVoxelsFinal,
                                            totalLabelledVoxelsInit,
                                            totalLabelledVoxelsFinal / totalLabelledVoxelsInit,
                                        )
                                    )
                                except Exception:
                                    print(
                                        " - [REDO] patientName: ",
                                        patientName,
                                        " || brainSUVThreshold: ",
                                        brainSUVThreshold,
                                    )
                                    continue

                                # Redo origin for cropped images so they overlay in 3D Slicer
                                ctSpacing = ctImage.GetSpacing()
                                ctOrigin = ctImage.GetOrigin()
                                ctCropOrigin = (
                                    np.array(ctOrigin) + np.array([zStart, hStart, wStart]) * ctSpacing
                                )  # [NOTE: did not work]
                                ctImageCropped.SetSpacing(ctSpacing)
                                ctImageCropped.SetOrigin(ctCropOrigin)
                                ptImageCropped.SetSpacing(ctSpacing)
                                ptImageCropped.SetOrigin(ctCropOrigin)
                                labelImageCropped.SetSpacing(ctSpacing)
                                labelImageCropped.SetOrigin(ctCropOrigin)

                            # Step 99 - Save the data
                            if 1:
                                Path(dirSave).mkdir(exist_ok=True, parents=True)

                                if debug:
                                    pathPTThresholded = Path(dirSave).joinpath(
                                        patientName + SUFFIX_PT + "__belowBrainThresholded" + EXT_NII_GZ
                                    )
                                    ptImageThresholded = sitk.GetImageFromArray(ptArrayThresholded)
                                    ptImageThresholded.CopyInformation(ptImage)
                                    sitk.WriteImage(ptImageThresholded, str(pathPTThresholded))

                                pathCTCropped = Path(dirSave).joinpath(
                                    patientName + SUFFIX_CT + "__belowBrainCropped" + EXT_NII_GZ
                                )
                                pathPTCropped = Path(dirSave).joinpath(
                                    patientName + SUFFIX_PT + "__belowBrainCropped" + EXT_NII_GZ
                                )
                                pathLabelCropped = Path(dirSave).joinpath(
                                    patientName + "__belowBrainCropped" + EXT_NII_GZ
                                )
                                sitk.WriteImage(ctImageCropped, str(pathCTCropped))
                                sitk.WriteImage(ptImageCropped, str(pathPTCropped))
                                sitk.WriteImage(labelImageCropped, str(pathLabelCropped))

                                # Step 99.2 - Build analyticsObj
                                if 1:
                                    analyticsObj[COLUMN_IDX].append(patientNum)
                                    analyticsObj[COLUMN_HOSPITAL].append(patientName.split("-")[0])
                                    analyticsObj[COLUMN_PATIENT].append(patientName)
                                    analyticsObj[COLUMN_LABELS].append(dict(Counter(labelArrayCropped.flatten())))
                                    analyticsObj[COLUMN_CT_SHAPE].append(ctArrayCropped.shape)
                                    analyticsObj[COLUMNS_CT_SPACING].append(ctSpacing)
                                    analyticsObj[COLUMN_BRAIN_THRESHOLD].append(brainSUVThreshold)

                                    # Step 99.3 - find unique object count in labelArrayCropped==2 via connected component analysis
                                    if 1:
                                        labelArrayCroppedGTVn = np.array(labelArrayCropped, copy=True)
                                        labelArrayCroppedGTVn[labelArrayCroppedGTVn != 2] = 0
                                        labelArrayCroppedGTVn[labelArrayCroppedGTVn == 2] = 1
                                        labelArrayCroppedGTVn = sitk.GetImageFromArray(labelArrayCroppedGTVn)
                                        connectedComponentFilter = sitk.ConnectedComponentImageFilter()
                                        connectedComponentFilter.SetFullyConnected(True)
                                        labelArrayCroppedGTVnConnected = connectedComponentFilter.Execute(
                                            labelArrayCroppedGTVn
                                        )
                                        labelShapeStatisticsFilter = sitk.LabelShapeStatisticsImageFilter()
                                        labelShapeStatisticsFilter.Execute(labelArrayCroppedGTVnConnected)
                                        labelSizesObj = {
                                            label: labelShapeStatisticsFilter.GetNumberOfPixels(label)
                                            for label in range(1, labelShapeStatisticsFilter.GetNumberOfLabels() + 1)
                                        }
                                        labelSizes = list(labelSizesObj.values())
                                        analyticsObj[COLUMN_LABELS][-1][2.1] = labelSizes

                                    print(analyticsObj[COLUMN_PATIENT][-1], " :: ", analyticsObj[COLUMN_LABELS][-1])

                                patientSuccess = True
                                pdb.set_trace()

                            break

                        if not patientSuccess:
                            print("\n - - - REDO patient: ", patientName, "\n")
                            continue

                except Exception:
                    print(" - - - Error for patient: ", patientName)
                    traceback.print_exc()
                    print()

                pbar.update(1)

    except Exception:
        traceback.print_exc()
        pdb.set_trace()

    # Step 100 - Save analyticsObj
    if 1:
        import pandas as pd

        df = pd.DataFrame(analyticsObj)
        df.to_csv(Path(dirSave).joinpath(FILENAME_ANALYTICS))


if __name__ == "__main__":
    print()
    DO_SKULLHU_CROPPING = False
    DO_BRAINSUV_CROPPING = True

    if 0:
        DIR_DATA_RESAMPLED = Path(DIR_MAIN / "_data" / "hecktor2022" / "processed-resampled-222")
    elif 1:
        # DIR_DATA_RESAMPLED = Path(DIR_MAIN / '_data' / 'hecktor2022' / 'processed-resampled-15')
        DIR_DATA_RESAMPLED = Path(
            os.environ.get(
                "HECKTOR_RESAMPLED_DIR",
                DIR_MAIN / "_data" / "hecktor2022" / "data_resampled",
            )
        )
        DIR_DATA_CROPPED = Path(DIR_MAIN / "_data" / "hecktor2022" / "processed-croppedv2-15")
        cropSize = (96, 96, 96)

        if DO_SKULLHU_CROPPING:
            ctThreshold = 1400  # [1000, 1400]
            moveDepth = 10  # [None, 10]
            moveHeight = -30
            print(" - ctThreshold: ", ctThreshold)

        elif DO_BRAINSUV_CROPPING:
            suvThresholds = [2.5, 3.0, 3.5, 4.0]  # [2.5, 3.0, 3.5]
            moveDepth = 20  # [None, 10]
            moveHeight = -30
            print(" - suvThresholds: ", suvThresholds)

        print(" - moveDepth: ", moveDepth)
        print(" - moveHeight: ", moveHeight)
        print(" - cropSize: ", cropSize)

        debug = False
        debug3D = False

    patientNames = getPatientNames(DIR_DATA_RESAMPLED)
    print("\n - - Number of patients: ", patientNames, "\n")
    random.shuffle(patientNames)

    if DO_SKULLHU_CROPPING:
        cropPatientsv2(
            DIR_DATA_RESAMPLED,
            DIR_DATA_CROPPED,
            patientNames,
            cropSize,
            moveDepth=moveDepth,
            moveHeight=moveHeight,
            skullHUThreshold=ctThreshold,
            debug=debug,
            debug3D=debug3D,
        )

    elif DO_BRAINSUV_CROPPING:
        cropPatientsv3(
            DIR_DATA_RESAMPLED,
            DIR_DATA_CROPPED,
            patientNames,
            cropSize,
            moveDepth=moveDepth,
            moveHeight=moveHeight,
            brainSUVThresholds=suvThresholds,
            debug=debug,
            debug3D=debug3D,
        )
"""
python src/me/preprocess_hecktor2022.py

nohup python -u src/me/preprocess_hecktor2022.py > _logs/preprocess_hecktor2022.log &
tail -f _logs/preprocess_hecktor2022.log
"""
