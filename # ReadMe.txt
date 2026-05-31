# ReadMe

# MRI-T2star-Informed-Finite-Element-Modeling-of-ACL-Healing-and-Stiffness

Author: Veronica Figueroa

For this project's midterm submission, we created a Random Forest model to process the tabular data, a fully-connected CNN model to process the image data, and then implemented late fusion to combine predictions from both modalities into a final classification.

Folder Descriptions:

Each folder contains its own ReadMe. It is recommended to evaluate the files in the following order:

1.) Ligament-Specific file generation scripts: Contains 18 python scripts used to generate all required ligament files for optimization. Look at its associated ReadMe to understand the required input, output, and purpose of each script.

2.) Ligament-Specific file results: Contains the 18 python scripts from “Ligament-Specific file generation” as well as the associated ligament files and results used for this thesis. Split into 3 subfolders: 6, 12, and 24 week healing ligaments, each of which has 4 healing ligament-specific subfolders. Look at its associated ReadMe for deeper clarification.

3.) Optimization Scripts: contains 2 python scripts that control the optimization of the training test and the evaluation of the test set. Look at its associated ReasMe to understand the required input, output, and purpose of each script.

4.)Full Optimization Pipeline: Contains the 2 python scripts from “Optimization Scripts” as well as the associated ligament files and results used for this thesis. Look at its associated ReadMe for deeper clarification.