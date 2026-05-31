# ReadMe

# Full Optimization Pipeline

Each file has header comments that explain its purpose, its required input, and associated output. Code is also thoroughly commented to explain associated functions.

The purpose of the scripts in this folder is to optimize the training  set to ligament stiffness and to evaluate mapping generalizability with the test set,

Several scripts have input values that must be hardcoded, depending on your specific input data. These areas are clearly defined in file header comments as well as clearly marked in the code, so follow instructions.

Run in this order:

optimize_c4_batch: optimizes over all ligaments defined in the "training_ligaments_csv" file. Outputs the optimized stiffness mapping parameter, training accuracy, and all experimental stiffness values/percent errors for training ligaments using the optimized parameter. 
NOTE: this takes several hours. Faster on Linux server, but still doable on Windows.

evaluate_best_c4.py: evaluates the outputted mapping parameter from "optimize_c4_batch" on the test set, all ligaments defined in the "test_ligaments_csv" file. Outputs test accuracy and all experimental stiffness values/percent errors for test ligaments using the optimized parameter. 