# FILE: NN_map_t2star.py
# AUTHOR: Veronica Figueroa
# DATE: 
# DESCRIPTION: This script maps spatially heterogenous MRI-derived T2* values
# onto aligned finite element mesh centroids using a nearest neighbor (NN)
# approach.

# INPUT FILES:
    # ACL T2* map (nii.gz)
    # aligned element centroids (csv)
# OUTPUT FILES:
    # element-wise T2* NN mapping assignment (csv)

# Imports
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.spatial import cKDTree

# USER-DEFINED I/O (CHANGE DEPENDING ON SPECIFIC FILE)
NIFTI_FILE = "ACL_T2StarMap.nii.gz"
CENTROIDS_FILE = "element_centroids_aligned.csv"
OUTPUT_FILE = "element_t2star_nearest.csv"

# Chooses which centroid columns to use
# NOTE: should stay TRUE unless using misaligned version for whatever reason
IGNORE_ZERO_VOXELS = True
USE_ALIGNED_COORDS = True

# Loads NIfTI data
img = nib.load(NIFTI_FILE)
data = img.get_fdata()
affine = img.affine

# Builds voxel cloud
if IGNORE_ZERO_VOXELS:
    voxel_idx = np.argwhere(np.isfinite(data) & (data > 0))
else:
    voxel_idx = np.argwhere(np.isfinite(data))

if len(voxel_idx) == 0:
    raise ValueError("No valid voxels found in image.")

voxel_vals = data[voxel_idx[:, 0], voxel_idx[:, 1], voxel_idx[:, 2]]
voxel_world = nib.affines.apply_affine(affine, voxel_idx)

tree = cKDTree(voxel_world)

# Loads centoids
centroids = pd.read_csv(CENTROIDS_FILE)

if USE_ALIGNED_COORDS:
    coords_used = centroids[["aligned_x", "aligned_y", "aligned_z"]].values
else:
    coords_used = centroids[["x", "y", "z"]].values

# Clips to voxel bounds to ensure alignment (optional)
voxel_min = voxel_world.min(axis=0)
voxel_max = voxel_world.max(axis=0)

coords_used = np.clip(coords_used, voxel_min, voxel_max)

# NN mapping
mapped_values = np.full(len(coords_used), np.nan)

for i, pt in enumerate(coords_used):
    dist, idx = tree.query(pt, k=1)
    mapped_values[i] = voxel_vals[idx]

# Saves output
centroids["x_used"] = coords_used[:, 0]
centroids["y_used"] = coords_used[:, 1]
centroids["z_used"] = coords_used[:, 2]
centroids["T2star_nearest"] = mapped_values

centroids.to_csv(OUTPUT_FILE, index=False)

# Prints summary statistics to command line
valid = pd.Series(mapped_values).dropna()

print("\nNN Mapping complete.")
print("Output:", OUTPUT_FILE)
print("Elements:", len(mapped_values))

if len(valid) > 0:
    print("Min:", valid.min())
    print("Max:", valid.max())
    print("Mean:", valid.mean())
    print("Std:", valid.std())
    print("Median:", valid.median())
    print("NaN count:", np.isnan(mapped_values).sum())