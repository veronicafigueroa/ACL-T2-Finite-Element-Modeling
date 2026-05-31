# FILE: c4_to_vtu.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script assigns element-wise c4 values to the ACL mesh and
# saves it as a Paraview-compatible vtu file.

# INPUT FILES:
    # ACL mesh reoriented (vtu)
    # element-wise c4 mapping assignment (csv)
# OUTPUT FILES:
    # ACL mesh with element-wise c4 values (vtp)

# Imports
import pyvista as pv
import pandas as pd
import numpy as np

# USER-DEINFED INPUT (CHANGE DEPENDING ON SPECIFIC FILE USED)
mesh = pv.read("ACL_mesh_reoriented.vtu")

print("Original n_cells:", mesh.n_cells)
unique, counts = np.unique(mesh.celltypes, return_counts=True)
print("Cell type counts:")
for u, c in zip(unique, counts):
    print(f"  type {u}: {c}")

# Uses only tetrahedral cells
tetra_mask = mesh.celltypes == pv.CellType.TETRA
tetra_mesh = mesh.extract_cells(tetra_mask)

print("Tetra-only n_cells:", tetra_mesh.n_cells)

# USER-DEFINED INPUT
df = pd.read_csv("element_t2star_with_c4.csv")
print("CSV rows:", len(df))

if tetra_mesh.n_cells != len(df):
    raise ValueError(
        f"Mismatch remains: tetra mesh has {tetra_mesh.n_cells} cells but CSV has {len(df)} rows"
    )

# Maps c4 values to cell data
tetra_mesh.cell_data["c4"] = df["c4"].values

# Saves as vtu
tetra_mesh.save("mesh_with_c4_tetra.vtu")

print("Saved: mesh_with_c4_tetra.vtu")