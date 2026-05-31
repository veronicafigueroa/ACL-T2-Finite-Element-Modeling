# FILE: histo_bins.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script plots histograms of T2* value density for the 
# original image voxels and WA and NN mapping approaches.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

# Loading in NN and WA data
nn_df = pd.read_csv("element_t2star_nearest.csv")
wa_df = pd.read_csv("element_t2star_weighted_ADAPTIVE.csv")

nn = nn_df["T2star_nearest"].values
wa = wa_df["T2star_weighted"].values

# Loading in original T2* data from .mat file
mat = sio.loadmat("S32_146L_JEB_ACL_grayvalues.mat")

acl_struct = mat["ACL"]
t2_data = np.array(acl_struct[0,0]["T2_ACL"])

orig = t2_data.flatten()
orig = orig[np.isfinite(orig)]
orig = orig[orig > 0]

# convert sec to ms
orig = orig * 1000

# printing stats in terminal
print("\n--- DATA STATS (ms) ---")
print(f"NN   → min: {nn.min():.2f}, max: {nn.max():.2f}")
print(f"WA   → min: {wa.min():.2f}, max: {wa.max():.2f}")
print(f"Orig → min: {orig.min():.2f}, max: {orig.max():.2f}")

# Plotting histograms using density to normalize
plt.figure(figsize=(8,6))

# making bins consistent bins across all datasets
bins = np.linspace(0, 50, 60)

plt.hist(nn, bins=bins, density=True,
         histtype='step', linewidth=2,
         label="Nearest Neighbor")

plt.hist(wa, bins=bins, density=True,
         histtype='step', linewidth=2,
         label="Weighted Average")

plt.hist(orig, bins=bins, density=True,
         histtype='step', linewidth=2,
         label="Original Voxels")

plt.xlabel("T2* (ms)")
plt.ylabel("Density")
plt.title("12-week ACL: Normalized T2* Distributions")

plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("t2star_distribution_outlined.png", dpi=300)

print("\nSaved figure as: t2star_distribution_outlined.png")

plt.show()