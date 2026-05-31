# FILE: compute_element_centroids.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script computes the centroid of each ACL mesh element.

# INPUT FILES:
    # ACL mesh reoriented (xml)
# OUTPUT FILES:
    # element centroids (csv)

# Imports
import csv
import xml.etree.ElementTree as ET
import numpy as np

# USER-DEFINED I/O (CHANGE DEPENDING ON SPECIFIC FILE)
input_xml = "ACL_mesh_reoriented.xml"

output_csv = "element_centroids.csv"

tree = ET.parse(input_xml)
root = tree.getroot()

# Reads nodes
node_coords = {}
for node in root.findall(".//Nodes/node"):
    nid = int(node.attrib["id"])
    xyz = np.array(list(map(float, node.text.replace(",", " ").split())))
    node_coords[nid] = xyz

# Reads elements
elements = []
for elem in root.findall(".//Elements/elem"):
    eid = int(elem.attrib["id"])
    conn = list(map(int, elem.text.replace(",", " ").split()))
    if len(conn) != 4:
        raise ValueError(f"Element {eid} does not have 4 nodes.")
    elements.append((eid, conn))

print("Nodes:", len(node_coords))
print("Tetra elements:", len(elements))

# Computes element centroids
centroids = []

for eid, conn in elements:
    coords = np.array([node_coords[nid] for nid in conn])
    centroid = coords.mean(axis=0)
    centroids.append([eid, centroid[0], centroid[1], centroid[2]])

# Writes centroids to csv
with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["elem_id", "x", "y", "z"])
    writer.writerows(centroids)

print("Saved:", output_csv)