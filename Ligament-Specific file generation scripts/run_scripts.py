# FILE: run_scripts.py
# AUTHOR: Veronica Figueroa
# DATE: 
# DESCRIPTION: This script executes Python subprocesses of each of the named 17
# scripts in one command line call. It prints information to the terminal
# regarding the current subprocess status, failure messages, and completion 
# status.

# Imports
import subprocess

# All scripts needed for per-ligament file generation
scripts = [
    "med_to_xml.py",
    "tet_check.py",
    "flip_mesh_tets.py",
    "xml_to_vtu.py",
    "find_insertion_nodes.py",
    "append_nodesets_to_mesh.py",
    "compute_acl_long_axis.py",
    "compute_element_centroids.py",
    "mat_to_nii.py",
    "affine_pca.py",
    "WA_mapt2star.py",
    "WA_t2star_to_vtu.py"
    "NN_map_t2star.py",
    "NN_t2star_to_vtu.py",
    "generate_c4.py",
    "c4_to_vtu.py"
]

for script in scripts:
    print(f"\nRunning {script}...")
    result = subprocess.run(["python", script])

    if result.returncode != 0:
        print(f" {script} failed. Stopping pipeline.")
        break
    else:
        print(f" {script} completed.")