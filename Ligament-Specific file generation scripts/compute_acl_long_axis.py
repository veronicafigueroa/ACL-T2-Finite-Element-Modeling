# FILE: compute_acl_long_axis.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script calculates the ACL long axis direction from the
# tibial insertion centroid to the femoral insertion centroid and calculates the
# x, y, and z FEBio-compatible displacement coordinates.

# INPUT FILES:
    # ACL mesh reoriented (xml)
    # tibia insertion nodes (txt)
    # femur insertion nodes (txt)
# OUTPUT FILES:
    # ACL long axis summary (txt)

# Imports
import numpy as np
import xml.etree.ElementTree as ET

# USER-DEFINED I/O (CHANGE AS NEEDED FOR SPECIFIC FILES)
FEB_MESH_FILE = "ACL_mesh_reoriented.xml"
TIBIA_NODE_FILE = "tibia_insertion_nodes.txt"
FEMUR_NODE_FILE = "femur_insertion_nodes.txt"

# IMPORTANT NOTE: This distance is derived on a per-ligament basis, depending
# on the experimental ligament deformation. Change depending on specific input
# ligament file
# This current value is a 5.0 mm PLACEHOLDER!!!
DISPLACEMENT_MM = 5.0

OUTPUT_SUMMARY_FILE = "acl_long_axis_summary.txt"


# Loads ACL mesh nodes
def load_node_ids(filename):
    node_ids = []
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                node_ids.append(int(line))
    return node_ids


# Loads ACL mesh node coordinates
def load_febio_node_coordinates(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    node_coords = {}

    for node in root.iter("node"):
        nid = int(node.attrib["id"])
        xyz = np.array(list(map(float, node.text.replace(",", " ").split())))
        node_coords[nid] = xyz

    if len(node_coords) == 0:
        raise ValueError(f"No nodes found in mesh file: {xml_file}")

    return node_coords


node_coords = load_febio_node_coordinates(FEB_MESH_FILE)

tibial_nodes = load_node_ids(TIBIA_NODE_FILE)
femoral_nodes = load_node_ids(FEMUR_NODE_FILE)

if len(tibial_nodes) == 0:
    raise ValueError("Tibial insertion node list is empty.")
if len(femoral_nodes) == 0:
    raise ValueError("Femoral insertion node list is empty.")

missing_tibia = [n for n in tibial_nodes if n not in node_coords]
missing_femur = [n for n in femoral_nodes if n not in node_coords]

# Robustness checks if insertion sets are not found
if missing_tibia:
    raise ValueError(f"Some tibial node IDs were not found in mesh.xml: {missing_tibia[:10]}")
if missing_femur:
    raise ValueError(f"Some femoral node IDs were not found in mesh.xml: {missing_femur[:10]}")

tibial_coords = np.array([node_coords[n] for n in tibial_nodes])
femoral_coords = np.array([node_coords[n] for n in femoral_nodes])


# Computes insertion node set centroids
Ct = tibial_coords.mean(axis=0)
Cf = femoral_coords.mean(axis=0)

print("\nTibial centroid:", Ct)
print("Femoral centroid:", Cf)

# Computes ACL long axis vector
v = Cf - Ct
norm_v = np.linalg.norm(v)

if norm_v == 0:
    raise ValueError("Computed long-axis vector has zero length.")

# Computes unit vector
v_unit = v / norm_v

print("\nUnit long-axis vector:")
print("vx =", v_unit[0])
print("vy =", v_unit[1])
print("vz =", v_unit[2])

# Computes displacement components
ux = DISPLACEMENT_MM * v_unit[0]
uy = DISPLACEMENT_MM * v_unit[1]
uz = DISPLACEMENT_MM * v_unit[2]

print("\nDisplacement components for driver:")
print("ux =", ux)
print("uy =", uy)
print("uz =", uz)

print("\nCheck displacement magnitude:")
print(np.sqrt(ux**2 + uy**2 + uz**2))

# Saves outputs
with open(OUTPUT_SUMMARY_FILE, "w") as f:
    f.write("ACL Long Axis Summary\n")
    f.write("=====================\n\n")

    f.write(f"Tibial node count: {len(tibial_nodes)}\n")
    f.write(f"Femoral node count: {len(femoral_nodes)}\n\n")

    f.write(f"Tibial centroid: {Ct[0]}, {Ct[1]}, {Ct[2]}\n")
    f.write(f"Femoral centroid: {Cf[0]}, {Cf[1]}, {Cf[2]}\n\n")

    f.write(f"Unit vector: {v_unit[0]}, {v_unit[1]}, {v_unit[2]}\n\n")

    f.write(f"Displacement magnitude: {DISPLACEMENT_MM}\n")
    f.write(f"ux: {ux}\n")
    f.write(f"uy: {uy}\n")
    f.write(f"uz: {uz}\n")

print("\nSaved summary to:", OUTPUT_SUMMARY_FILE)