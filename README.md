# CSC4025Z Artificial Intelligence Assignment 2: Neural Networks

Neural network model dedicated to the classification of cancer types a patient is likely to have.

## Requirements

- Python (tested with version 3.13.7)
- torch (tested with version 2.9.0)
- pandas
- scikit-learn (tested with version 1.7.2)
- tqdm
- matplotlib (for plot-results.py)
- seaborn (for plot-results.py)

Note: Please ensure `bash` shell is used. All above listed requirements will be automatically installed when using `./install.sh`.

## Usage

1. Run `./scripts/install.sh`. This will create the `venv` for you and install all dependencies.
2. Run `./scripts/run-baseline.sh`. This will run `./kmeans.py` and `./knn.py` for you and execute the baseline programs.
3. Run `./scripts/run-main.sh`. This will run `./main.py` for you and execute the neural network program with optimal hyper-parameters.
4. Run `./scripts/automate-tuning.sh`. This will run `./main.py --hyperparameter_search` for you and execute the neural network program with the automated hyperparameter search. This might take a while depending on your device's performance. Output is written to results-tuning.csv
5. Run `./scripts/plot-results.sh`. This will run `./plot_results.py` for you and generate plots.

Run `./scripts/cleanup.sh` when complete to remove generated files such as the virtual environment and caches.

Optional arguments can be given to `./scripts/run-main.sh`. To see all available options, run `./scripts/run-main.sh --help`.

Note: Python virtual environment setup varies by operating system environment. Please manually set up the virtual environment and install the dependencies listed above if automated creation from the below steps fails. You can then manually invoke the Python scripts (such as main.py) instead of using the venv helper scripts. Using accelerator devices such as GPUs may also require manual setup to install the required libraries, such as ROCm for AMD GPUs or CUDA for NVIDIA GPUs.

## Authors and acknowledgment

- Unays Bhad (BHDUNA001)
- Channing Bellamy (BLLCHA013)
- Raaziq Parkar (PRKRAA002)

## GitLab Repository

https://gitlab.cs.uct.ac.za/bllcha013/csc4025za2
