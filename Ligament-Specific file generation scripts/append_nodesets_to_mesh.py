# FILE: append_nodesets_to_mesh.py
# AUTHOR: Veronica Figueroa
# DESCRIPTION: This script inserts the identified femoral and tibial insertion
# node sets directly into the ACL mesh xml file in an FEBio-compatible manner.

# INPUT FILES:
    # ACL mesh reoriented (xml)
    # femur insertion nodes (txt)
    # tibia insertion nodes (txt)
# OUTPUT FILES:
    # ACL mesh with nodesets (xml)

# Imports
import xml.etree.ElementTree as ET

# USER-DEFINED I/O (CHANGE ACCORDING TO SPECIFIC FILES USED)
MESH_XML = "ACL_mesh_reoriented.xml"
FEMUR_TXT = "femur_insertion_nodes.txt"
TIBIA_TXT = "tibia_insertion_nodes.txt"

OUTPUT_XML = "ACL_mesh_with_nodesets.xml"

# Loads mesh nodes
def load_node_ids(txt_file):
    node_ids = []
    with open(txt_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                node_ids.append(int(line))
    return node_ids

# Loads insertion nodes
def format_nodeset_text(node_ids, per_line=20):
    lines = []
    for i in range(0, len(node_ids), per_line):
        chunk = node_ids[i:i+per_line]
        lines.append(",".join(str(n) for n in chunk))
    return "\n" + "\n".join(lines) + "\n"

femur_ids = load_node_ids(FEMUR_TXT)
tibia_ids = load_node_ids(TIBIA_TXT)

tree = ET.parse(MESH_XML)
root = tree.getroot()

mesh = root.find("Mesh")
if mesh is None:
    raise ValueError("No <Mesh> section found in XML.")

# Removes any existing nodesets in mesh (robust check)
for old_ns in mesh.findall("NodeSet"):
    name = old_ns.attrib.get("name", "")
    if name in ["femur_insertion", "tibia_insertion"]:
        mesh.remove(old_ns)

# Adds nodesets to ACL mesh in FEBio-compatible manner
femur_ns = ET.Element("NodeSet", name="femur_insertion")
femur_ns.text = format_nodeset_text(femur_ids)

tibia_ns = ET.Element("NodeSet", name="tibia_insertion")
tibia_ns.text = format_nodeset_text(tibia_ids)

mesh.append(femur_ns)
mesh.append(tibia_ns)


# Organizes FEBio-compatible indentation and formtting
def indent(elem, level=0):
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for child in elem:
            indent(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = i
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i

indent(root)

# Saves output
tree.write(OUTPUT_XML, encoding="utf-8", xml_declaration=True)

print("Saved:", OUTPUT_XML)
print("Femur nodes:", len(femur_ids))
print("Tibia nodes:", len(tibia_ids))