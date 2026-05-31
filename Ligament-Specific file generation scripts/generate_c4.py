# FILE: generate_c4.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script generates element-wise c4 values from element-wise
# T2* values using an inverse linear mapping approach

# INPUT FILES:
    # element-wise T2* mapping assignment [EITHER NN OR WA] (csv)
# OUTPUT FILES:
    # element-wise c4 mapping assignment (csv)
    # element-wise c4 mesh data (xml)

# Imports
import numpy as np
import pandas as pd

# USER-DEFINED INPUTS (CHANGE DEPENDING ON SPECIFIC FILES USED)
INPUT_T2_FILE = "element_t2star_nearest.csv"
OUTPUT_CSV = "element_t2star_with_c4.csv"
OUTPUT_XML = "acl_c4_values.xml"

# Current thesis baseline (from Cleveland Clinic paper cited)
C4_BASE = 116.22

# Scaling bounds
ALPHA = 0.8
BETA = 1.2

# Chooses which mapping data to use (NN or WA)
# NOTE: currently using NN (use "T2star_weighted" column if that is desired)
T2_COLUMN = "T2star_nearest"

# FEBio element set name
ELEM_SET_NAME = "ACL"

# Loading in element-wise T2* values
df = pd.read_csv(INPUT_T2_FILE)

if T2_COLUMN not in df.columns:
    raise KeyError(f"Input CSV must contain column '{T2_COLUMN}'.")

t2 = df[T2_COLUMN].astype(float)

if t2.isna().any():
    raise ValueError(f"Column '{T2_COLUMN}' contains NaN values.")

t2_min = t2.min()
t2_max = t2.max()

if np.isclose(t2_min, t2_max):
    raise ValueError("T2* values are constant; cannot perform linear scaling.")


# Maps T2* values to c4 values
# NOTE: inverse!!
    # lower T2* -> higher c4 (more stiffness)
    # higher T2* -> lower c4 (less stiffness)
c4_min = ALPHA * C4_BASE
c4_max = BETA * C4_BASE

normalized = (t2_max - t2) / (t2_max - t2_min)
df["c4"] = c4_min + normalized * (c4_max - c4_min)

df["t2star_normalized"] = normalized
df["c4_min_bound"] = c4_min
df["c4_max_bound"] = c4_max

# Saves as csv
df.to_csv(OUTPUT_CSV, index=False)

# Writing c4 data to FEBio mesh xml
with open(OUTPUT_XML, "w", encoding="utf-8") as f:
    f.write('<?xml version="1.0" encoding="utf-8"?>\n')
    f.write('<febio_spec version="4.0">\n')
    f.write('  <MeshData>\n')
    f.write(f'    <ElementData name="c4" elem_set="{ELEM_SET_NAME}">\n')

    for i, val in enumerate(df["c4"], start=1):
        f.write(f'      <elem lid="{i}">{val:.6f}</elem>\n')

    f.write('    </ElementData>\n')
    f.write('  </MeshData>\n')
    f.write('</febio_spec>\n')


# Prints summary statistics at command line
print("Generated CSV:", OUTPUT_CSV)
print("Generated XML:", OUTPUT_XML)
print("Element count:", len(df))

print("\nT2* stats")
print("T2* min:", t2_min)
print("T2* max:", t2_max)
print("T2* mean:", t2.mean())
print("T2* std:", t2.std())

print("\nc4 settings")
print("C4_BASE:", C4_BASE)
print("ALPHA:", ALPHA)
print("BETA:", BETA)
print("c4_min bound:", c4_min)
print("c4_max bound:", c4_max)

print("\nComputed c4 stats")
print("c4 min:", df["c4"].min())
print("c4 max:", df["c4"].max())
print("c4 mean:", df["c4"].mean())
print("c4 std:", df["c4"].std())