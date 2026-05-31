# FILE: xml_to_vtu.py
# AUTHOR: Veronica Figueroa
# DATE: 
# DESCRIPTION: This script converts ACL mesh representation from xml format to
# Paraview-compatible vtu format.

# INPUT FILES:
    # ACL mesh reoriented (xml)
# OUTPUT FILES:
    # ACL mesh reoriented (vtu)

import xml.etree.ElementTree as ET
import numpy as np
import meshio

# USER-DEFINED I/O
INPUT_XML = "ACL_mesh_reoriented.xml"
OUTPUT_VTU = "ACL_mesh_reoriented.vtu"

# Parses ACL mesh xml file for conversion
def parse_xml_mesh(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    mesh = root.find("Mesh")
    if mesh is None:
        raise ValueError("No <Mesh> section found.")

    nodes_block = mesh.find("Nodes")
    elems_block = mesh.find("Elements")

    if nodes_block is None or elems_block is None:
        raise ValueError("Missing <Nodes> or <Elements> block.")

    # Parses nodes
    nodes = {}
    for node in nodes_block.findall("node"):
        nid = int(node.attrib["id"])
        xyz = list(map(float, node.text.replace(",", " ").split()))
        nodes[nid] = xyz

    # Convert to ordered array sorted by ID
    node_ids = sorted(nodes.keys())
    id_to_index = {nid: i for i, nid in enumerate(node_ids)}
    points = np.array([nodes[nid] for nid in node_ids])

    # Parses tetrahedral elements
    tets = []
    for elem in elems_block.findall("elem"):
        conn = list(map(int, elem.text.replace(",", " ").split()))
        if len(conn) != 4:
            raise ValueError(f"Non-tet element found: {conn}")

        # Converts node IDs to zero-based indices
        tet = [id_to_index[nid] for nid in conn]
        tets.append(tet)

    cells = [("tetra", np.array(tets))]

    return points, cells

points, cells = parse_xml_mesh(INPUT_XML)

mesh = meshio.Mesh(points=points, cells=cells)
meshio.write(OUTPUT_VTU, mesh)

print("VTU written to:", OUTPUT_VTU)
print("Points:", len(points))
print("Tets:", len(cells[0][1]))