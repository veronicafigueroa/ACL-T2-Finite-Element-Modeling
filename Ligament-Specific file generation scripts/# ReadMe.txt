# ReadMe

Ligament-Specific file generation scripts

Each file has header comments that explain its purpose, its required input, and associated output. Code is also thoroughly commented to explain associated functions.

The purpose of each script is to generate all required files for eventual ligament stiffness optimization. It is ORDER-DEPENDENT, so it is first recommended to run each of the 17 python scripts individually, in the order described below, to understand and debug. 

There is also an 18th batch script that runs all 17 scripts in one process. If this produces errors with your input data, then run each individually to debug.

Several scripts have input values that must be hardcoded, depending on your specific input data. These areas are clearly defined in file header comments as well as clearly marked in the code, so follow instructions.

Run in this order:

**1.) affine_pca.py:** This script aligns the ACL finite element mesh centroids and MRI-derived T2* image voxels in the same physical coordinate system using an affine transformation and PCA alignment.

**2.) tet_check.py:** This script indicates whether the ACL mesh tetrahedral elements written to xml have an incorrect orientation. Typically, the mesh med to xml conversion results in elements with negative volumes which will cause the mesh to fail within FE analysis. This script will print information in the terminal indicating whether the elements have negative volumes.

**3.) flip_mesh_tets.py:** This script swaps nodes 2 and 3 of each ACL mesh tetrahedral element to flip the orientation and fix the negative element volume occurrence.
NOTE: This script is ONLY needed when "tet_check.py" indicates that the mesh elements have negative volumes.
NOTE: This current pipeline assumes that this script was run, using "acl_mesh_reoriented.xml" from here on out as the default ACL mesh. If this script was NOT run (i.e., "tet_check.py" indicates no problems with the elements), then replace all future uses of "ACL_mesh_reoriented.xml" with "acl_mesh.xml"

**4.) xml_to_vtu.py:** This script converts ACL mesh representation from xml format to Paraview-compatible vtu format.

**5.) find_insertion_nodes.py:** This script identifies femoral and tibial ACL insertion node by measuring the distance between all ACL mesh nodes and the femur and tibia stl surfaces. If a node distance is within the specified threshold, then that node is assigned to the femoral or tibial node set. There is a mutually exclusive clause to resolve node set overlap. It saves the two distinct resulting node sets as txt, csv, and FEBio-compatible xml files, and also saves them as a joint set Paraview-compatible vtp point cloud file.

**6.) append_nodesets_to_mesh.py:** This script inserts the identified femoral and tibial insertion node sets directly into the ACL mesh xml file in an FEBio-compatible manner.

**7.) compute_acl_long_axis.py:** This script calculates the ACL long axis direction from the tibial insertion centroid to the femoral insertion centroid and calculates the x, y, and z FEBio-compatible displacement coordinates.

**8.) compute_element_centroids.py:** This script computes the centroid of each ACL mesh element.

**9.) mat_to_nii.py:** This script converts ACL T2* relaxometry data from mat format into NIfTI (nii.gz) image format and constructs an affine matrix encoding voxel dimensions.

**10.) affine_pca.py:** This script aligns the ACL finite elment mesh centroids and MRI-derived T2* image voxels in the same physical coordinate system using an affine transformation and PCA alignment.

**11.) WA_map_t2star.py:** This script maps spatially heterogenous MRI-derived T2* values onto aligned finite element mesh centroids using an inverse-distance weighted average (WA) approach.

**12.) WA_t2star_to_vtu.py:** This script writes the WA mapped element-wise T2* values to the ACL mesh and saves it as a Paraview-compatible vtu file.

**13.) NN_map_t2star.py:** This script maps spatially heterogenous MRI-derived T2* value onto aligned finite element mesh centroids using a nearest neighbor (NN) approach.

**14.) NN_t2star_to_vtu.py:** This script writes the NN mapped element-wise T2* values to the ACL mesh and saves it as a Paraview-compatible vtu file.

**15.) generate_c4.py:** This script generates element-wise c4 values from element-wise T2* values using an inverse linear mapping approach.

**16.) c4_to_vtu.py:** This script assigns element-wise c4 values to the ACL mesh and saves it as a Paraview-compatible vtu file.

**17.) histo_bins.py:** This script plots histograms of T2* value density for the original image voxels and WA and NN mapping approaches.

To run all 17 together;

**run_scripts.py:** This script executes Python subprocesses of each of the named 17 scripts in one command line call. It prints information to the terminal regarding the current subprocess status, failure messages, and completion status.