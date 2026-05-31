# FILE: med_to_xml.py
# AUTHOR: Veronica Figueroa
# DATE: 
# DESCRIPTION: This script converts the ACL mesh from med format to 
# FEBio-compatible xml format.

# INPUT FILES:
    # ACL mesh (med)
# OUTPUT FILES:
    # ACL mesh (xml)

# Imports
import meshio

# USER INPUTS/OUTPUTS (CHANGE THESE DEPENDING ON SPECIFIC FILES!!)
input_mesh = "ACL_mesh.med"
output_xml = "ACL_mesh.xml"

# Loads med mesh
mesh = meshio.read(input_mesh)

points = mesh.points
cells = mesh.cells_dict["tetra"]

print("Nodes:", len(points))
print("Tetra elements:", len(cells))

# Writes to xml in FEBio-compatible manner
with open(output_xml, "w") as f:

    f.write('<?xml version="1.0" encoding="utf-8"?>\n')
    f.write('<febio_spec version="4.0">\n')
    f.write('<Mesh>\n')

    f.write('<Nodes name="ACL">\n')
    for i, p in enumerate(points, start=1):
        x, y, z = p
        f.write(f'    <node id="{i}">{x}, {y}, {z}</node>\n')

    f.write('</Nodes>\n')
    f.write('<Elements type="tet4" mat="1" name="ACL">\n')

    for i, elem in enumerate(cells, start=1):

        # add offset since med uses 0-based indexing
        n1, n2, n3, n4 = elem + 1

        f.write(f'    <elem id="{i}">{n1}, {n2}, {n3}, {n4}</elem>\n')

    f.write('</Elements>\n')

    f.write('</Mesh>\n')
    f.write('</febio_spec>\n')

print("FEBio mesh written to:", output_xml)