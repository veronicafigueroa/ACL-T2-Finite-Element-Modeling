# FILE: affine_pca.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script aligns the ACL finite elment mesh centroids and
# MRI-derived T2* image voxels in the same physical coordinate system using an
# affine transformation and PCA alignment.

# INPUT FILES:
    # ACL T2* map (nii.gz)
    # element centroids (csv)
# OUTPUT FILES:
    # aligned element centroids (csv)


# Imports
import numpy as np
import nibabel as nib
import pandas as pd
from sklearn.decomposition import PCA
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt

# USER-DEFINED I/O (CHANGE DEPENDING ON SPECIFIC INPUT FILES)
NIFTI_PATH = "ACL_T2StarMap.nii.gz"
CENTROIDS_CSV = "element_centroids.csv"

OUT_CSV = "element_centroids_aligned.csv"


# Loads NIfTI images and returns voxel-wise world coordinates
def load_voxel_world_coords(nifti_path, threshold=0):
    img = nib.load(nifti_path)
    data = img.get_fdata()
    affine = img.affine

    voxel_indices = np.argwhere(data > threshold)
    voxel_values = data[data > threshold]

    voxel_world = nib.affines.apply_affine(affine, voxel_indices)

    print(f"Loaded NIfTI: {nifti_path}")
    print(f"Shape: {data.shape}")
    print(f"Nonzero voxels used: {len(voxel_world)}")
    print(f"Voxel world x: {voxel_world[:,0].min():.3f} to {voxel_world[:,0].max():.3f}")
    print(f"Voxel world y: {voxel_world[:,1].min():.3f} to {voxel_world[:,1].max():.3f}")
    print(f"Voxel world z: {voxel_world[:,2].min():.3f} to {voxel_world[:,2].max():.3f}")

    return voxel_world, voxel_values, data, affine


# Loads mesh centroids
def load_centroids_csv(csv_path):
    df = pd.read_csv(csv_path)

    possible_cols = [c.lower() for c in df.columns]
    if all(col in possible_cols for col in ["x", "y", "z"]):
        col_map = {c.lower(): c for c in df.columns}
        coords = df[[col_map["x"], col_map["y"], col_map["z"]]].values
    else:
        coords = df.iloc[:, :3].values

    print(f"Loaded centroids: {csv_path}")
    print(f"Count: {len(coords)}")
    print(f"x: {coords[:,0].min():.3f} to {coords[:,0].max():.3f}")
    print(f"y: {coords[:,1].min():.3f} to {coords[:,1].max():.3f}")
    print(f"z: {coords[:,2].min():.3f} to {coords[:,2].max():.3f}")

    return df, coords


# Computes PCA frame for voxel point cloud
def compute_pca_frame(points):
    center = points.mean(axis=0)
    centered = points - center

    pca = PCA(n_components=3)
    pca.fit(centered)

    # convert to columns since sklearn returns components as rows
    axes = pca.components_.T

    return center, axes


# Aligns mesh centroids to target points uses PCA axes
def align_using_pca(mesh_points, target_points):
    mesh_center, mesh_axes = compute_pca_frame(mesh_points)
    target_center, target_axes = compute_pca_frame(target_points)

    mesh_centered = mesh_points - mesh_center

    # Basic Method:
        # Base rotation from mesh PCA frame to target PCA frame
        # mesh_local = mesh_centered @ mesh_axes
        # target_world = mesh_local @ target_axes.T
        # Combined:
        # aligned = mesh_centered @ mesh_axes @ target_axes.T
        
        # But because PCA axes can flip sign arbitrarily, test sign combinations
    flip_options = [
        np.diag([sx, sy, sz])
        for sx in [1, -1]
        for sy in [1, -1]
        for sz in [1, -1]
    ]

    target_tree = cKDTree(target_points)

    best_score = np.inf
    best_aligned = None
    best_flip = None
    best_rotation = None

    for flip in flip_options:
        R = mesh_axes @ flip @ target_axes.T
        aligned = mesh_centered @ R + target_center

        dists, _ = target_tree.query(aligned, k=1)
        score = np.mean(dists)

        if score < best_score:
            best_score = score
            best_aligned = aligned
            best_flip = flip
            best_rotation = R

    print("\nPCA alignment complete.")
    print(f"Best mean nearest-neighbor distance: {best_score:.4f}")
    print("Best axis flip:")
    print(best_flip)
    print("Best rotation matrix:")
    print(best_rotation)

    return best_aligned, best_rotation, best_flip, mesh_center, target_center


# Save aligned centroids
def save_aligned_centroids(original_df, aligned_coords, out_csv_path):
    """
    Save aligned centroids to CSV, preserving original columns and adding aligned_x/y/z.
    """
    out_df = original_df.copy()
    out_df["aligned_x"] = aligned_coords[:, 0]
    out_df["aligned_y"] = aligned_coords[:, 1]
    out_df["aligned_z"] = aligned_coords[:, 2]
    out_df.to_csv(out_csv_path, index=False)
    print(f"Saved aligned centroids to: {out_csv_path}")


# FOR IMAGES!!!

# Plots physical space before alignment
def plot_before(voxel_world, mesh_centroids, max_points=5000):
    rng = np.random.default_rng(42)

    voxel_sample = voxel_world[
        rng.choice(len(voxel_world), size=min(max_points, len(voxel_world)), replace=False)
    ]
    mesh_sample = mesh_centroids[
        rng.choice(len(mesh_centroids), size=min(max_points, len(mesh_centroids)), replace=False)
    ]

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        voxel_sample[:, 0], voxel_sample[:, 1], voxel_sample[:, 2],
        s=2, alpha=0.25, label="MRI T2* voxels"
    )
    ax.scatter(
        mesh_sample[:, 0], mesh_sample[:, 1], mesh_sample[:, 2],
        s=6, alpha=0.9, label="Original FE centroids"
    )

    ax.set_title("Before Alignment", fontsize=22, pad=20)

    ax.set_xlabel("X", fontsize=14)
    ax.set_ylabel("Y", fontsize=14)
    ax.set_zlabel("Z", fontsize=14)

    ax.tick_params(axis='both', labelsize=12)
    ax.tick_params(axis='z', labelsize=12)

    ax.legend(fontsize=14, markerscale=2)


# Plots physical space after alignment
def plot_after(voxel_world, aligned_centroids, max_points=5000):
    rng = np.random.default_rng(42)

    voxel_sample = voxel_world[
        rng.choice(len(voxel_world), size=min(max_points, len(voxel_world)), replace=False)
    ]
    aligned_sample = aligned_centroids[
        rng.choice(len(aligned_centroids), size=min(max_points, len(aligned_centroids)), replace=False)
    ]

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        voxel_sample[:, 0], voxel_sample[:, 1], voxel_sample[:, 2],
        s=2, alpha=0.25, label="MRI T2* voxels"
    )
    ax.scatter(
        aligned_sample[:, 0], aligned_sample[:, 1], aligned_sample[:, 2],
        s=6, alpha=0.9, label="Aligned FE centroids"
    )

    ax.set_title("After PCA-Based Alignment", fontsize=22, pad=20)
    ax.set_xlabel("X", fontsize=14)
    ax.set_ylabel("Y", fontsize=14)
    ax.set_zlabel("Z", fontsize=14)

    ax.tick_params(axis='both', labelsize=12)
    ax.tick_params(axis='z', labelsize=12)

    ax.legend(fontsize=14, markerscale=2)

    plt.tight_layout()
    plt.savefig("after_alignment.png", dpi=300, bbox_inches="tight")
    plt.show()


def sanity_report(points, name):
    print(f"\n{name}")
    print(f"Center: {points.mean(axis=0)}")
    print(f"x: {points[:,0].min():.3f} to {points[:,0].max():.3f}")
    print(f"y: {points[:,1].min():.3f} to {points[:,1].max():.3f}")
    print(f"z: {points[:,2].min():.3f} to {points[:,2].max():.3f}")


if __name__ == "__main__":
    # Loads data
    voxel_world, voxel_values, data, affine = load_voxel_world_coords(NIFTI_PATH, threshold=0)
    centroids_df, mesh_centroids = load_centroids_csv(CENTROIDS_CSV)

    sanity_report(voxel_world, "Voxel cloud")
    sanity_report(mesh_centroids, "Original mesh centroids")

    # Aligns centroids
    aligned_centroids, R, flip, mesh_center, voxel_center = align_using_pca(
        mesh_centroids,
        voxel_world
    )

    sanity_report(aligned_centroids, "Aligned mesh centroids")

    # Visualizes alignment
    plot_before(voxel_world, mesh_centroids)
    plot_after(voxel_world, aligned_centroids)
    
    # Saves aligned centroids
    save_aligned_centroids(centroids_df, aligned_centroids, OUT_CSV)