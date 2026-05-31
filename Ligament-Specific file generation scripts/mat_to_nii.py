# FILE: mat_to_nii.py
# AUTHOR: Veronica Figueroa
# DATE: 
# DESCRIPTION: This script converts ACL T2* relaxometry data from mat format 
# into NIfTI (nii.gz) image format and constructs an affine matrix encoding voxel
# dimensions.

# INPUT FILES:
    # ACL T2* data grayvalues (mat)
# OUTPUT FILES:
    # ACL T2* map (nii.gz)

# Imports
import scipy.io
import numpy as np
import nibabel as nib

# USER-DEFINED INPUTS (CHANGE DEPENDING ON SPECIFIC INPUT FILES)
MAT_FILE = "ACL_grayvalues.mat"
OUTPUT_NIFTI = "ACL_T2StarMap.nii.gz"

# MATLAB structure field names (CHANGE DEPENDING ON SPECIFIC INPUT FILES)
# NOTE: These names are very specific to current ACL lab data!
ACL_STRUCT_NAME = "ACL"
T2_FIELD_NAME = "T2_ACL"
DICOM_STRUCT_NAME = "inf_dicom"

# Boolean option to convert sec to ms 
# NOTE: Leave as TRUE for releastic T2* ranges (0-50 ms)
CONVERT_TO_MS = True

# Optional axis permutation
# NOTE: Leave as None unless MATLAB array orientation is proven incorrect
AXIS_ORDER = None

# Loads mat file
mat = scipy.io.loadmat(MAT_FILE, struct_as_record=False, squeeze_me=True)

if ACL_STRUCT_NAME not in mat:
    raise KeyError(f"MAT file is missing '{ACL_STRUCT_NAME}'")

if DICOM_STRUCT_NAME not in mat:
    raise KeyError(f"MAT file is missing '{DICOM_STRUCT_NAME}'")

acl_struct = mat[ACL_STRUCT_NAME]
dicom_struct = mat[DICOM_STRUCT_NAME]

if not hasattr(acl_struct, T2_FIELD_NAME):
    raise AttributeError(f"'{ACL_STRUCT_NAME}' is missing field '{T2_FIELD_NAME}'")

if not hasattr(dicom_struct, "PixelSpacing"):
    raise AttributeError(f"'{DICOM_STRUCT_NAME}' is missing field 'PixelSpacing'")

if not hasattr(dicom_struct, "SliceThickness"):
    raise AttributeError(f"'{DICOM_STRUCT_NAME}' is missing field 'SliceThickness'")

# Extracts T2* data array
t2 = np.asarray(getattr(acl_struct, T2_FIELD_NAME), dtype=np.float32)

if t2.ndim != 3:
    raise ValueError(f"Expected a 3D T2* array, got shape {t2.shape}")

if CONVERT_TO_MS:
    t2 = t2 * 1000.0

if AXIS_ORDER is not None:
    t2 = np.transpose(t2, AXIS_ORDER)

print("\nLoaded MATLAB T2* data")
print("----------------------")
print("Shape:", t2.shape)
print("Dtype:", t2.dtype)
print("Min:", np.nanmin(t2))
print("Max:", np.nanmax(t2))
print("Nonzero voxel count:", np.count_nonzero(t2))

# Extracts voxel spacing
pixel_spacing = dicom_struct.PixelSpacing
slice_thickness = dicom_struct.SliceThickness

dx = float(pixel_spacing[0])
dy = float(pixel_spacing[1])
dz = float(slice_thickness)

print("\nVoxel spacing")
print("-------------")
print("dx =", dx)
print("dy =", dy)
print("dz =", dz)

# Builds affine transformation matrix
# NOTE: This is very specific to my available Yucatan minipig ACL data,
    #   according to how the lab stores grayvalues and T2* data encodings in
    #   MATLAB.
    #   Adopting this pipeline for different data might require a different
    #   affine approach.
affine = np.array([
    [dx, 0.0, 0.0, 0.0],
    [0.0, dy, 0.0, 0.0],
    [0.0, 0.0, dz, 0.0],
    [0.0, 0.0, 0.0, 1.0]
], dtype=np.float32)

print("\nAffine")
print("------")
print(affine)

# Saves as NIfTI
nii = nib.Nifti1Image(t2, affine)
nib.save(nii, OUTPUT_NIFTI)

print("\nSaved NIfTI")
print("-----------")
print(OUTPUT_NIFTI)