# FILE: flip_mesh_tets.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script swaps nodes 2 and 3 of each ACL mesh tetrahedral
# element to flip the orientation and fix the negative element volume occurence.
    # NOTE: This script is ONLY needed when "tet_check.py" indicates that the
    # mesh elements have negative volumes.

    # NOTE: This current pipeline assumes that this script was run, using
    # "acl_mesh_reoriented.xml" from here on out as the default ACL mesh.
    # If this script was NOT run (i.e., "tet_check.py" indicates no problems
    # with the elements), then replace all future uses of
    # "ACL_mesh_reoriented.xml" with "acl_mesh.xml"

# INPUT FILES:
    # ACL mesh (xml)
# OUTPUT FILES:
    # ACL mesh reoriented (xml)

# Imports
import xml.etree.ElementTree as ET

# USER-DEFINED I/O (CHANGE DEPENDING ON SPECIFIC INPUTS!!)
INPUT_XML = "ACL_mesh.xml"
OUTPUT_XML = "ACL_mesh_reoriented.xml"

tree = ET.parse(INPUT_XML)
root = tree.getroot()

mesh = root.find("Mesh")
if mesh is None:
    raise ValueError("No <Mesh> section found.")

elements_block = mesh.find("Elements")
if elements_block is None:
    raise ValueError("No <Elements> block found.")

count = 0

for elem in elements_block.findall("elem"):
    conn = list(map(int, elem.text.replace(",", " ").split()))
    if len(conn) != 4:
        raise ValueError(f"Element {elem.attrib.get('id')} is not tet4: {conn}")

    # SwapS nodes 2 and 3 to flip element orientation
    conn[1], conn[2] = conn[2], conn[1]

    elem.text = f"{conn[0]}, {conn[1]}, {conn[2]}, {conn[3]}"
    count += 1

tree.write(OUTPUT_XML, encoding="utf-8", xml_declaration=True)

print("Saved:", OUTPUT_XML)
print("Reoriented elements:", count)