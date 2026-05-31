# FILE: WA_map_t2star.py
# AUTHOR: Veronica Figueroa
# DATE: 
# DESCRIPTION: This script maps spatially heterogenous MRI-derived T2* values
# onto aligned finite element mesh centroids using an inverse-distance weighted
# average (WA) approach.

# INPUT FILES:
    # ACL T2* map (nii.gz)
    # aligned element centroids (csv)
# OUTPUT FILES:
    # element-wise T2* WA mapping assignment (csv)

# Imports
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.spatial import cKDTree

# USER-DEFINED I/O (CHANGE DEPENDING ON SPECIFIC INPUT FILES)
NIFTI_FILE = "ACL_T2StarMap.nii.gz"
CENTROIDS_FILE = "element_centroids_aligned.csv"
OUTPUT_FILE = "element_t2star_weighted.csv"

RADIUS_MM = 1.5
K_NEIGHBORS = 10
IGNORE_ZERO_VOXELS = True
EPS = 1e-6

# Chooses which centroid columns to use
# NOTE: should stay TRUE unless using misaligned version for whatever reason
USE_ALIGNED_COORDS = True


# Loads NIfTI data
img = nib.load(NIFTI_FILE)
data = img.get_fdata()
affine = img.affine

print("Loaded NIfTI:", NIFTI_FILE)
print("Shape:", data.shape)
print("Min/Max:", np.nanmin(data), "/", np.nanmax(data))
print("Affine:\n", affine)
print(
    "Voxel spacing approx:",
    np.linalg.norm(affine[:3, 0]),
    np.linalg.norm(affine[:3, 1]),
    np.linalg.norm(affine[:3, 2]),
)

# Builds voxel point cloud
if IGNORE_ZERO_VOXELS:
    voxel_idx = np.argwhere(np.isfinite(data) & (data > 0))
else:
    voxel_idx = np.argwhere(np.isfinite(data))

if len(voxel_idx) == 0:
    raise ValueError("No valid voxels found in image.")

voxel_vals = data[voxel_idx[:, 0], voxel_idx[:, 1], voxel_idx[:, 2]]
voxel_world = nib.affines.apply_affine(affine, voxel_idx)

tree = cKDTree(voxel_world)

print("\nVoxel cloud")
print("Nonzero voxels used:", len(voxel_idx))
print("Center:", voxel_world.mean(axis=0))
print("x:", voxel_world[:, 0].min(), "to", voxel_world[:, 0].max())
print("y:", voxel_world[:, 1].min(), "to", voxel_world[:, 1].max())
print("z:", voxel_world[:, 2].min(), "to", voxel_world[:, 2].max())

# Loads centroids
centroids = pd.read_csv(CENTROIDS_FILE)

if USE_ALIGNED_COORDS:
    required_cols = ["aligned_x", "aligned_y", "aligned_z"]
    if not all(col in centroids.columns for col in required_cols):
        raise ValueError(
            f"Expected aligned centroid columns {required_cols} in {CENTROIDS_FILE}"
        )
    coords_used = centroids[required_cols].values
    coord_label = "aligned centroids"
else:
    required_cols = ["x", "y", "z"]
    if not all(col in centroids.columns for col in required_cols):
        raise ValueError(
            f"Expected raw centroid columns {required_cols} in {CENTROIDS_FILE}"
        )
    coords_used = centroids[required_cols].values
    coord_label = "raw centroids"

print(f"\nLoaded {coord_label}:")
print("Count:", len(coords_used))
print("Center:", coords_used.mean(axis=0))
print("x:", coords_used[:, 0].min(), "to", coords_used[:, 0].max())
print("y:", coords_used[:, 1].min(), "to", coords_used[:, 1].max())
print("z:", coords_used[:, 2].min(), "to", coords_used[:, 2].max())

# Clips to voxel bounds to ensure alignment (optional)
voxel_min = voxel_world.min(axis=0)
voxel_max = voxel_world.max(axis=0)

coords_clipped = np.clip(coords_used, voxel_min, voxel_max)

n_clipped = np.sum(np.any(np.abs(coords_clipped - coords_used) > 0, axis=1))
if n_clipped > 0:
    print(f"\nClipped {n_clipped} centroids to voxel cloud bounds.")

coords_used = coords_clipped

# WA mapping
mapped_values = np.full(len(coords_used), np.nan)
neighbor_counts = np.zeros(len(coords_used), dtype=int)
used_fallback = np.zeros(len(coords_used), dtype=bool)
fallback_count = 0

for i, pt in enumerate(coords_used):
    idxs = tree.query_ball_point(pt, r=RADIUS_MM)

    if len(idxs) > 0:
        local_pts = voxel_world[idxs]
        local_vals = voxel_vals[idxs]

        dists = np.linalg.norm(local_pts - pt, axis=1)
        weights = 1.0 / (dists + EPS)

        mapped_values[i] = np.sum(weights * local_vals) / np.sum(weights)
        neighbor_counts[i] = len(idxs)

    else:
        dists, idxs_knn = tree.query(pt, k=min(K_NEIGHBORS, len(voxel_world)))

        if np.isscalar(dists):
            dists = np.array([dists])
            idxs_knn = np.array([idxs_knn])

        local_vals = voxel_vals[idxs_knn]
        weights = 1.0 / (dists + EPS)

        mapped_values[i] = np.sum(weights * local_vals) / np.sum(weights)
        neighbor_counts[i] = len(idxs_knn)
        used_fallback[i] = True
        fallback_count += 1

# Saves output
centroids["x_used"] = coords_used[:, 0]
centroids["y_used"] = coords_used[:, 1]
centroids["z_used"] = coords_used[:, 2]
centroids["T2star_weighted"] = mapped_values
centroids["n_neighbors"] = neighbor_counts
centroids["used_knn_fallback"] = used_fallback

centroids.to_csv(OUTPUT_FILE, index=False)

# Prints summary statistics to command line
valid = pd.Series(mapped_values).dropna()

print("\nMapping complete.")
print("Output file:", OUTPUT_FILE)
print("Elements mapped:", len(mapped_values))
print("Fallback count:", fallback_count)
print("Fallback fraction:", fallback_count / len(mapped_values))

if len(valid) > 0:
    print("\nMapped T2* stats")
    print("Min:", valid.min())
    print("Max:", valid.max())
    print("Mean:", valid.mean())
    print("Std:", valid.std())
    print("Median:", valid.median())
    print("NaN count:", np.isnan(mapped_values).sum())

if fallback_count / len(mapped_values) > 0.25:
    print("\nWARNING: High fallback usage — check radius and alignment.")
else:
    print("\nFallback usage looks acceptable.")