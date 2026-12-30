# Cuckoo Optimization and Neural Control for a Distillation Column

**OPTIMIZATION · NEURAL CONTROL**  
[Research portfolio](https://github.com/AmirHajibeygi) · [All projects](https://github.com/AmirHajibeygi?tab=repositories)

---

<div align="center">

<img src="figures/coa-search.gif" alt="Illustrative COA search adapted from the project presentation; not a recorded optimization run." width="680">

<sub>Illustrative COA search adapted from the project presentation; not a recorded optimization run.</sub>

</div>

## Project at a glance

| | |
| --- | --- |
| **Problem** | Can cuckoo-inspired population search help develop neural models and controllers for distillation? |
| **Method** | Compare gradient-based and cuckoo-based model training and investigate surrogate-based temperature control. |
| **Result and scope** | The supplied simulation cases show mixed tracking behavior, including a large offset in one top-temperature case. |

**Contents:** [Project objective](#project-objective) · [The project at a glance](#the-project-at-a-glance) · [Process and data collection](#process-and-data-collection) · [Dynamic neural model](#dynamic-neural-model) · [Optimization approaches](#optimization-approaches) · [Temperature-control design](#temperature-control-design) · [Files](#files) · [Requirements and running](#requirements-and-running) · [Interpretation and limitations](#interpretation-and-limitations)

**Related projects:** [LSTM distillation control](https://github.com/AmirHajibeygi/Methyl-Formate-Distillation-LSTM-Control) · [fuzzy valve-tray simulation](https://github.com/AmirHajibeygi/Fuzzy-Valve-Tray-Dynamic-Simulation)

---

> **Python setup:** Install the project dependencies with `python -m pip install -r requirements.txt`. Versions are unpinned; see the setup and limitations below for external software and configuration.

## Project objective

This project investigates whether a population-based optimization method can help develop neural models and controllers for a distillation column. It combines three pieces: a dynamic column simulation, data-driven neural models of the column, and temperature-control experiments using a learned surrogate.

The report compares gradient-based training, the cuckoo optimization algorithm (COA), a modified COA (MCOA), and a combined COA–gradient approach. The control examples then use an optimized neural-controller design for top or bottom temperature. All results are based on the supplied data and simulations, not a physical column experiment.

## The project at a glance

| Stage | What happens | Why it matters |
| --- | --- | --- |
| **Simulate and collect** | Excite a dynamic distillation column in Aspen Plus Dynamics through Simulink. | Build examples of how process outputs respond to operating changes. |
| **Learn the dynamics** | Train neural models using recent process inputs. | Approximate column responses for prediction and controller development. |
| **Optimize** | Compare gradient training with cuckoo-inspired population search and a combined approach. | Explore different ways to choose neural-network parameters. |
| **Control temperature** | Tune and test neural controllers using a learned plant surrogate. | Examine top- and bottom-temperature tracking in simulated scenarios. |

## Process and data collection

The case study concerns separation of benzene from a mixture that includes toluene, water, carbon monoxide, and ethylene. A distillation column separates components by contacting rising vapor and descending liquid. Its temperatures, pressure, composition, and liquid inventories respond dynamically to changes in the feed and operating inputs. In this project, the column is simulated in Aspen Plus Dynamics and linked to MATLAB/Simulink to apply input excitations and record outputs.

![Aspen and Simulink data collection interface](figures/data-collection.png)

*The report's data-gathering interface. Simulink supplies excitation signals to the Aspen model and records model outputs.*

The supplied workbook is `Data.xlsx`. The neural-model scripts search sheet headers for input features such as feed and product-valve signals, feed temperature, condenser and reboiler duties, and reflux rate. They search output features such as top temperature, bottom temperature, composition, and top pressure. The exact columns used are the common matching columns found across sheets; inspect the printed column lists and the workbook before interpreting a run.

## Dynamic neural model

The neural model learns a mapping from a window of preceding inputs to the current process outputs:

```text
recent process inputs → neural model → estimated column outputs
```

In the gradient example, the default window is five samples and the hidden layer has 16 ReLU neurons. Similar network architectures are used in the optimization comparisons so that the training approach, rather than a completely different model family, is the main subject of comparison. The script constructs lagged samples, trains on the first 80%, and evaluates on the remaining 20%.

There are important qualifications. In the supplied gradient script, standardization is fitted to the combined data before the train/test split, which can leak test-set statistics. Sheets are concatenated before lag windows are created, so windows may cross trajectory boundaries. For a stronger comparison, split independent trajectories first, fit the scaler only on training data, and create windows separately within each trajectory. A one-step model evaluation should also be complemented by multi-step rollout tests.

## Optimization approaches

### Gradient baseline

The gradient script trains the network with Adam by minimizing a prediction loss. Backpropagation computes how the loss changes with each parameter, then updates the weights iteratively. This provides a computational baseline for the population-based methods.

![Gradient training convergence](figures/gradient-training.png)

*The report's Adam training curve. The declining curve describes training loss for that run; it does not on its own establish generalization to unseen trajectories.*

### Cuckoo optimization algorithm

COA represents each candidate solution as a location, called a habitat. In the neural-weight experiment, a candidate vector is decoded into the model's weights and biases and scored by its prediction loss. The implementation initializes a population, samples new candidates around existing ones, retains stronger candidates, clusters candidate habitats, and moves members toward a promising group. It records the best objective over iterations.

The standalone `coa.py` and the neural-model script implement the algorithm; `mcoa.py` and `Modified_COA_Neural.py` provide the modified variant. The combined approach uses both population search and gradient optimization in the project study. Computational budgets, random seeds, and the dimensionality of the weight vector matter when comparing the methods; lower training loss alone is not sufficient to conclude that one method is universally better.

### Watch the search unfold

The following sequences are adapted from the presentation's click-through animations. They illustrate the ideas; they are not recordings of an optimization run or evidence of convergence to a global optimum.

![Animated illustration of candidate habitats, egg laying and migration in cuckoo optimization](figures/coa-search.gif)

*COA: habitats represent candidate solutions; eggs represent new candidates sampled in their neighborhood. The search evaluates candidates and moves the population toward promising regions.*

For neural-network training, a habitat is a vector containing weights and biases. Its cost measures prediction error; a lower cost corresponds to a more desirable solution. The **egg-laying radius** determines the scale of local exploration, while migration helps direct the search toward promising habitats. These two mechanisms balance exploration of new solutions with refinement of existing ones.

![Animated illustration of the presentation's modified cuckoo search](figures/mcoa-search.gif)

*The presentation illustrates a modified search with ranked egg allocation and a shrinking search radius. Its numerical labels and movements are conceptual.*

### How the modified implementation works

The standalone `code/mcoa.py` implements its own variant: it randomly assigns egg counts, reduces the egg-laying radius over iterations, discards some eggs through a detection probability, and moves candidates toward randomly selected elite habitats with decreasing noise. It retains the best solutions when limiting population size. **This differs from the ranked egg allocation and specific update schedule depicted in the presentation animation.** The visual is useful for understanding adaptive exploration, but the code is the authoritative description of the implemented procedure.

A smaller search radius can focus exploration later in a run, but it does not guarantee faster convergence or a better result. Meaningful comparisons require repeated runs under comparable evaluation budgets and a separate test set.

## Temperature-control design

The supplied top and bottom control scripts first train a neural plant surrogate from the dataset. A neural controller is then evaluated in rollouts through that surrogate. It uses tracking information and a bounded action to adjust condenser and reboiler duties. The controller objective combines tracking performance with terms associated with accumulated error, control change, and effort.

The scripts also use a COA search for controller hyperparameters. For example, the top-temperature script searches hidden-layer size, learning rate, and three loss weights using short proxy training episodes, and then performs a longer training run with the selected settings. This controller-hyperparameter search is distinct from using COA directly to optimize the plant-model weights.

### Bottom-temperature cases

![Bottom-temperature control responses](figures/bottom-temperature.png)

The figure shows the simulated bottom temperature and setpoint for six test cases. Several displayed responses approach their targets after a transient, with overshoot or oscillation in some cases. These traces should be interpreted with the initial conditions, controller settings, and surrogate used for the figure.

### Top-temperature cases

![Top-temperature control responses](figures/top-temperature.png)

The top-temperature cases are not uniformly successful: the displayed 49 °C case retains a large offset and the 54 °C case shows sustained oscillation, while several other cases settle near their targets. These outcomes illustrate the importance of testing across the operating range rather than relying on a single favorable run.

The control plots are generated in the neural-model workflow. Performance on a learned surrogate does not by itself establish the same performance on Aspen Dynamics or on an industrial column.

## Files

| Path | Description |
| --- | --- |
| `code/coa.py`, `code/mcoa.py` | Standalone COA and modified-COA implementations. |
| `code/Gradient_Neural.py` | Gradient-based neural-model training example. |
| `code/COA_Neural.py`, `code/Modified_COA_Neural.py` | Population-based neural-model training experiments. |
| `code/Top_Temperature_Control.py`, `code/Bottom_Temperature_Control.py` | Surrogate training, controller tuning, and temperature-control evaluations. |
| `Data.xlsx` | Supplied process data. |
| `Data Gathering/` | Aspen Dynamics file, Simulink model, and MATLAB interface. |
| `figures/` | Project figures and animated COA/MCOA illustrations adapted from the presentation. |
| `presentation/` | Supplied project presentation. |

## Requirements and running

The Python scripts import NumPy, pandas, PyTorch, scikit-learn, and Matplotlib. Excel input also needs a pandas-compatible engine such as openpyxl. MATLAB, Simulink, and Aspen Plus Dynamics are needed to reproduce the data-collection workflow.

Run the Python scripts from a working directory containing `Data.xlsx`, or update their `file_path` values. Check the detected sheet columns and output paths before running. The optimization scripts can be computationally expensive and may save or overwrite model files. The repository does not pin package versions, and the supplied simulations and performance figures were not independently regenerated during this documentation update.

## Interpretation and limitations

- COA/MCOA outcomes depend on population size, search bounds, initialization, stopping conditions, and random seed.
- Standardizing before splitting and mixing trajectory boundaries can bias evaluation; correct these before drawing quantitative comparisons.
- The reported controller tests depend on the surrogate model and its training range. Independent closed-loop evaluation and actuator constraints are needed before considering a real process.
- The curves report the scenarios shown in the original project; they do not prove global stability, universal superiority, or industrial readiness.

**Author:** Amir Hajibeygi, Sharif University of Technology. Course instructor: Dr. Mahmoudreza Pishvaie.
