# FILE: tet_check.py
# AUTHOR: Veronica Figueroa
# DATE: 
# DESCRIPTION: This script indicates whether the ACL mesh tetrahedral elements
# written to xml have an incorrect orientation. Typically, the mesh med to xml
# conversion results in elements with negative volumes which will caiuse the
# mesh to fail within FE analysis. This script will print information in the
# terminal incating whether the elements have negative volumes.

# INPUT FILES:
    # ACL mesh (xml)
# OUTPUT FILES:
    # N/A (printed summary in terminal indicating prescence/absence of
    #      negative element volumes)


# Imports
import xml.etree.ElementTree as ET
import numpy as np

# USER-DEFINED INPUT
MESH_XML = "ACL_mesh.xml"

TOL = 1e-12


# Parses xml ACL mesh
def parse_mesh(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    mesh = root.find("Mesh")
    if mesh is None:
        raise ValueError("No <Mesh> section found.")

    nodes_block = mesh.find("Nodes")
    elems_block = mesh.find("Elements")

    if nodes_block is None:
        raise ValueError("No <Nodes> block found.")
    if elems_block is None:
        raise ValueError("No <Elements> block found.")

    nodes = {}
    for node in nodes_block.findall("node"):
        nid = int(node.attrib["id"])
        xyz = np.array(list(map(float, node.text.replace(",", " ").split())))
        nodes[nid] = xyz

    elems = []
    for elem in elems_block.findall("elem"):
        eid = int(elem.attrib["id"])
        conn = list(map(int, elem.text.replace(",", " ").split()))
        if len(conn) != 4:
            raise ValueError(f"Element {eid} does not have 4 nodes: {conn}")
        elems.append((eid, conn))

    return nodes, elems


# Finds element volume (negative/positive)
def signed_tet_volume(a, b, c, d):
    mat = np.column_stack((b - a, c - a, d - a))
    return np.linalg.det(mat) / 6.0

nodes, elems = parse_mesh(MESH_XML)

volumes = []
negative = []
near_zero = []

for eid, conn in elems:
    a, b, c, d = [nodes[n] for n in conn]
    vol = signed_tet_volume(a, b, c, d)
    volumes.append(vol)

    if vol < -TOL:
        negative.append((eid, conn, vol))
    elif abs(vol) <= TOL:
        near_zero.append((eid, conn, vol))

volumes = np.array(volumes)

# Prints information regarding prescence/absence of negative element volumes
print("Mesh file:", MESH_XML)
print("Element count:", len(elems))
print("Node count:", len(nodes))
print("Signed volume min:", volumes.min())
print("Signed volume max:", volumes.max())
print("Signed volume mean:", volumes.mean())
print("Negative-volume elements:", len(negative))
print("Near-zero-volume elements:", len(near_zero))

if negative:
    print("\nFirst 10 negative-volume elements:")
    for eid, conn, vol in negative[:10]:
        print(f"  elem {eid}: nodes {conn}, signed volume = {vol}")

if near_zero:
    print("\nFirst 10 near-zero-volume elements:")
    for eid, conn, vol in near_zero[:10]:
        print(f"  elem {eid}: nodes {conn}, signed volume = {vol}")