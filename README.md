# Cuckoo Optimization and Neural Control for a Distillation Column

This project applies the cuckoo optimization algorithm (COA), a modified version (MCOA), and gradient-based training to the weights of neural models of a distillation column. It also explores neural-model-based control of top and bottom temperatures through condenser and reboiler duties. Dynamic data were generated using Aspen Plus Dynamics coupled with MATLAB/Simulink.

## Approach

1. Generate process data through a dynamic Aspen–Simulink model.
2. Fit neural models using gradient training, COA, modified COA, and a combined COA–gradient approach.
3. Evaluate neural-model-based temperature control for multiple top and bottom setpoints.

### Dynamic data collection

![Aspen and Simulink data collection interface](figures/data-collection.png)

The supplied Simulink interface applies inputs to the Aspen model and records its outputs. The dataset is provided as `Data.xlsx`.

### Neural-model training

![Gradient training loss](figures/gradient-training.png)

This example from the report shows the training mean-squared error decreasing over the displayed epochs for the Adam-based model. Other training methods are implemented in the code.

### Bottom-temperature control

![Bottom-temperature control responses](figures/bottom-temperature.png)

The plotted responses approach the displayed setpoints for several simulated cases, with transient overshoot or oscillation in some cases.

### Top-temperature control

![Top-temperature control responses](figures/top-temperature.png)

The cases show different behaviors: several responses settle near their targets, while others retain offset or oscillate. These are project simulation results for the displayed settings, not independent validation.

## Repository contents

| Path | Purpose |
| --- | --- |
| `code/coa.py`, `code/mcoa.py` | COA and modified-COA implementations. |
| `code/Gradient_Neural.py`, `code/COA_Neural.py`, `code/Modified_COA_Neural.py` | Neural-model training experiments. |
| `code/Top_Temperature_Control.py`, `code/Bottom_Temperature_Control.py` | Temperature-control experiments. |
| `Data.xlsx` | Supplied process dataset. |
| `Data Gathering/` | Aspen Dynamics, Simulink, and MATLAB interface files. |
| `figures/` | Figures extracted from the project report. |
| `presentation/` | Supplied project presentation. |

Python scripts import NumPy, pandas, PyTorch, scikit-learn, and Matplotlib; reading Excel also requires a suitable pandas Excel engine such as openpyxl. MATLAB/Simulink and Aspen Plus Dynamics are needed for the data-gathering workflow. Inspect scripts for local paths and configuration before running. The supplied simulations have not been independently rerun for this README.

Author: Amir Hajibeygi. Course instructor: Dr. Mahmoudreza Pishvaie, Sharif University of Technology.
