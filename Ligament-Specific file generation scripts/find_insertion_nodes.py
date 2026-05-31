# FILE: find_insertion_nodes.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script identifies femoral and tibial ACL insertion node by
# measuring the distance between all ACL mesh nodes and the femur and tibi stl
# surfaces. If a node distance is within the specified threshold, then that node
# is assigned to the femoral or tibial node set. There is a mutually exclusive
# clause to resolve node set overlap. It saves the two distinct resulting node
# sets as txt, csv, and FEBio-compatible xml files, and aslo saves them as a
# joint set Paraview-compatible vtp point cloud file.

# INPUT FILES:
    # ACL mesh file (xml)
    # femur file (stl)
    # tibia file (stl)
# OUTPUT FILES:
    # femur insertion nodes (txt)
	# tibia insertion nodes (txt)
	# femur insertion nodes (xml)
	# tibia insertion nodes (xml)
	# femur insertion nodes (csv)
	# tibia insertion nodes (csv)
    # joint insertion nodes (vtp)


# Imports
import csv
import xml.etree.ElementTree as ET
import numpy as np
import vtk
import pandas as pd
import pyvista as pv


# USER-DEFINED I/O (CHANGE THESE DEPENDING ON SPECIFIC FILES!!)
ACL_MESH_XML = "ACL_mesh_reoriented.xml"
FEMUR_STL_FILE = "femur.stl"
TIBIA_STL_FILE = "tibia.stl"

DISTANCE_THRESHOLD_MM = 0.1

FEMUR_NODESET_NAME = "femur_insertion"
TIBIA_NODESET_NAME = "tibia_insertion"

FEMUR_TXT_OUT = "femur_insertion_nodes.txt"
TIBIA_TXT_OUT = "tibia_insertion_nodes.txt"

FEMUR_XML_OUT = "femur_insertion_nodeset.xml"
TIBIA_XML_OUT = "tibia_insertion_nodeset.xml"

FEMUR_CSV_OUT = "femur_insertion_nodes.csv"
TIBIA_CSV_OUT = "tibia_insertion_nodes.csv"


# Loads bone stl polydata
def load_stl_polydata(filename: str) -> vtk.vtkPolyData:
    reader = vtk.vtkSTLReader()
    reader.SetFileName(filename)
    reader.Update()
    polydata = reader.GetOutput()

    if polydata is None or polydata.GetNumberOfPoints() == 0:
        raise ValueError(f"Failed to load STL or STL is empty: {filename}")

    return polydata


# Loads FEBio nodes and constituent coordinates from mesh xml file
def load_febio_nodes_from_xml(xml_file: str) -> tuple[np.ndarray, np.ndarray]:
    tree = ET.parse(xml_file)
    root = tree.getroot()

    nodes_elem = root.find(".//Nodes")
    if nodes_elem is None:
        raise ValueError(f"No <Nodes> block found in {xml_file}")

    node_ids = []
    coords = []

    for node in nodes_elem.findall("node"):
        node_id_str = node.get("id")
        if node_id_str is None:
            raise ValueError("Encountered <node> without an id attribute.")

        text = node.text
        if text is None:
            raise ValueError(f"Node {node_id_str} has no coordinate text.")

        parts = [p.strip() for p in text.split(",")]
        if len(parts) != 3:
            raise ValueError(
                f"Node {node_id_str} does not have 3 coordinates: '{text}'"
            )

        x, y, z = map(float, parts)
        node_ids.append(int(node_id_str))
        coords.append([x, y, z])

    if len(node_ids) == 0:
        raise ValueError(f"No nodes found in {xml_file}")

    return np.array(node_ids, dtype=int), np.array(coords, dtype=float)


# Uses vtk toolbox to compute absolute distance from each node to bone surface
def compute_distances_to_surface(
    points_xyz: np.ndarray,
    surface_polydata: vtk.vtkPolyData
) -> np.ndarray:
    implicit_distance = vtk.vtkImplicitPolyDataDistance()
    implicit_distance.SetInput(surface_polydata)

    distances = np.zeros(len(points_xyz), dtype=float)

    for i, p in enumerate(points_xyz):
        distances[i] = abs(implicit_distance.EvaluateFunction(p[0], p[1], p[2]))

    return distances


# Writes node sets to txt file
def write_node_ids_txt(node_ids: np.ndarray, filename: str) -> None:
    with open(filename, "w") as f:
        for nid in node_ids:
            f.write(f"{int(nid)}\n")


# Writes node sets to csv file
def write_nodes_csv(node_ids: np.ndarray, node_coords: np.ndarray, filename: str) -> None:
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "x", "y", "z"])
        for nid, xyz in zip(node_ids, node_coords):
            writer.writerow([int(nid), xyz[0], xyz[1], xyz[2]])


# Writes node sets to xml file
def write_nodeset_xml(node_ids: np.ndarray, nodeset_name: str, filename: str) -> None:
    with open(filename, "w") as f:
        f.write('<?xml version="1.0" encoding="utf-8"?>\n')
        f.write('<febio_spec version="4.0">\n')
        f.write('  <Mesh>\n')
        f.write(f'    <NodeSet name="{nodeset_name}">\n')

        for nid in node_ids:
            f.write(f'      <n id="{int(nid)}"/>\n')

        f.write('    </NodeSet>\n')
        f.write('  </Mesh>\n')
        f.write('</febio_spec>\n')

# Loads ACL mesh nodes from xml
node_ids, coords = load_febio_nodes_from_xml(ACL_MESH_XML)

print("Loaded ACL mesh XML:")
print("  File:", ACL_MESH_XML)
print("  Node count:", len(node_ids))
print("  Node ID range:", int(node_ids.min()), "to", int(node_ids.max()))
print("  x-range:", coords[:, 0].min(), "to", coords[:, 0].max())
print("  y-range:", coords[:, 1].min(), "to", coords[:, 1].max())
print("  z-range:", coords[:, 2].min(), "to", coords[:, 2].max())

# Loads bone surfaces from stls
femur_poly = load_stl_polydata(FEMUR_STL_FILE)
tibia_poly = load_stl_polydata(TIBIA_STL_FILE)

print("\nLoaded STLs:")
print("  Femur STL points:", femur_poly.GetNumberOfPoints())
print("  Tibia STL points:", tibia_poly.GetNumberOfPoints())

# Computing distances
print("\nComputing distances to femur surface...")
dist_to_femur = compute_distances_to_surface(coords, femur_poly)

print("Computing distances to tibia surface...")
dist_to_tibia = compute_distances_to_surface(coords, tibia_poly)

# Insertion node identification
femur_mask = dist_to_femur <= DISTANCE_THRESHOLD_MM
tibia_mask = dist_to_tibia <= DISTANCE_THRESHOLD_MM

initial_overlap_mask = femur_mask & tibia_mask
initial_overlap_count = int(np.sum(initial_overlap_mask))

# Makes node sets mutually exclusive (removing overlap, unique reassignment)
femur_wins = initial_overlap_mask & (dist_to_femur <= dist_to_tibia)
tibia_wins = initial_overlap_mask & (dist_to_tibia < dist_to_femur)

femur_mask[initial_overlap_mask] = False
tibia_mask[initial_overlap_mask] = False

femur_mask[femur_wins] = True
tibia_mask[tibia_wins] = True

femur_node_ids = node_ids[femur_mask]
tibia_node_ids = node_ids[tibia_mask]

femur_coords = coords[femur_mask]
tibia_coords = coords[tibia_mask]

print("\nInsertion node results:")
print(f"  Threshold: {DISTANCE_THRESHOLD_MM} mm")
print(f"  Initial overlap count: {initial_overlap_count}")
print(f"  Femur insertion node count: {len(femur_node_ids)}")
print(f"  Tibia insertion node count: {len(tibia_node_ids)}")

if len(femur_node_ids) == 0:
    print("WARNING: No femur insertion nodes found.")
if len(tibia_node_ids) == 0:
    print("WARNING: No tibia insertion nodes found.")

# additional overlap checks
final_overlap = np.intersect1d(femur_node_ids, tibia_node_ids)
print(f"  Final overlap count: {len(final_overlap)}")

if len(final_overlap) > 0:
    print("WARNING: Overlap still remains after cleanup.")

overlap = np.intersect1d(femur_node_ids, tibia_node_ids)
print(f"  Overlap count: {len(overlap)}")

if len(overlap) > 0:
    print("WARNING: Some nodes were classified as both femoral and tibial insertion nodes.")


# Saves outputs to appropriate files
write_node_ids_txt(femur_node_ids, FEMUR_TXT_OUT)
write_node_ids_txt(tibia_node_ids, TIBIA_TXT_OUT)

write_nodes_csv(femur_node_ids, femur_coords, FEMUR_CSV_OUT)
write_nodes_csv(tibia_node_ids, tibia_coords, TIBIA_CSV_OUT)

write_nodeset_xml(femur_node_ids, FEMUR_NODESET_NAME, FEMUR_XML_OUT)
write_nodeset_xml(tibia_node_ids, TIBIA_NODESET_NAME, TIBIA_XML_OUT)

print("\nSaved outputs:")
print(" ", FEMUR_TXT_OUT)
print(" ", TIBIA_TXT_OUT)
print(" ", FEMUR_CSV_OUT)
print(" ", TIBIA_CSV_OUT)
print(" ", FEMUR_XML_OUT)
print(" ", TIBIA_XML_OUT)


# Loads csvs
femur_nodes = pd.read_csv("femur_insertion_nodes.csv")
tibia_nodes = pd.read_csv("tibia_insertion_nodes.csv")


# Creates Paraview-compatible vtp point cloud files
def make_point_cloud(df, label):
    points = df[["x", "y", "z"]].values
    cloud = pv.PolyData(points)
    cloud["label"] = [label] * len(points)
    return cloud

femur_cloud = make_point_cloud(femur_nodes, 1)
tibia_cloud = make_point_cloud(tibia_nodes, 2)

combined = femur_cloud.merge(tibia_cloud)

combined.save("insertion_nodes.vtp")

print("Saved insertion_nodes.vtp")