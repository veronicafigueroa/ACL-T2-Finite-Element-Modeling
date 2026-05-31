# FILE: NN_t2star_to_vtu.py
# AUTHOR: Veronica Figueroa
# DATE: 
# DESCRIPTION: This script writes the NN mapped element-wise T2* values to the 
# ACL mesh and saves it as a Paraview-compatible vtu file.

# INPUT FILES:
    # ACL mesh reoriented (vtu)
    # element-wise T2* NN mapping assignment (csv)
# OUTPUT FILES:
    # ACL mesh with element-wise T2* NN mapping assignment (vtu)

# Imports
import pyvista as pv
import pandas as pd
import numpy as np

# USER-DEFINED INPUT
mesh = pv.read("ACL_mesh_reoriented.vtu")

print("Original n_cells:", mesh.n_cells)
unique, counts = np.unique(mesh.celltypes, return_counts=True)
print("Cell type counts:")
for u, c in zip(unique, counts):
    print(f"  type {u}: {c}")

# Uses tetrahedral cells
tetra_mask = mesh.celltypes == pv.CellType.TETRA
tetra_mesh = mesh.extract_cells(tetra_mask)

print("Tetra-only n_cells:", tetra_mesh.n_cells)

df = pd.read_csv("element_t2star_nearest.csv")
print("CSV rows:", len(df))

if tetra_mesh.n_cells != len(df):
    raise ValueError(
        f"Mismatch remains: tetra mesh has {tetra_mesh.n_cells} cells but CSV has {len(df)} rows"
    )

tetra_mesh.cell_data["T2star"] = df["T2star_nearest"].values
tetra_mesh.save("mesh_with_t2star_nearest_tetra.vtu")

# Saves as vtu
print("Saved: mesh_with_t2star_nearest_tetra.vtu")