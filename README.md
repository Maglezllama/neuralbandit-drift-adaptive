# NeuralBandit Drift Adaptive

Implementation and evaluation of Neural Bandit algorithms in stationary and non-stationary environments, including adaptation mechanisms for concept drift and comparison against baseline methods.

This project reproduces *A Neural Networks Committee for the Contextual Bandit Problem* (Allesiardo, Féraud and Bouneffouf, ICONIP 2014, LNCS 8834, pp. 374–381) on the Forest Cover Type dataset, and extends it with importance-weight clipping, Hedge-based model selection and a drift-adaptive learning rate.

## Project structure

```text
neuralbandit-drift-adaptive/
│
├── data/               # Datasets (created by Notebook 01)
├── notebooks/          # Experiments and analysis
├── results/            # Results and metrics
├── src/                # Algorithms and environment implementations
│
├── Makefile
├── pyproject.toml
├── requirements.txt
├── run_pipeline.sh
└── README.md
```

## Where to find each component

| Component | Location |
|---|---|
| Source code | `src/` |
| Data preparation | `notebooks/01_data_exploration.ipynb` |
| Bandit environment (including drift) | `src/environment.py`, `notebooks/02_contextual_bandit_environment.ipynb` |
| Original NeuralBandit algorithms | `src/neuralbandit1.py`, `src/neuralbandit2.py`, `src/neuralbandit3.py`, `src/exp3.py`, Notebooks 03–05 |
| Proposed method (clipping, Hedge, drift-adaptive learning rate) | `src/adaptive_learning_rate.py`, Notebooks 06 and 08–10 |
| Baselines (LinUCB, CTS, Banditron) | `src/baselines.py`, Notebook 11 |
| Experiment configurations | Configuration cell at the top of each notebook |
| Results, plots and tables | `results/` and the outputs of each notebook; final comparison in Notebook 12 |
| Environment specification | `requirements.txt`, `Makefile`, `pyproject.toml`, `run_pipeline.sh` |

## Requirements

- Python 3.12
- Git
- Conda (optional)

## Environment setup

The environment can be configured using Conda and the `Makefile`, or alternatively using Python's built-in `venv`, without requiring Conda.

### Option 1: Conda + Makefile (Recommended)

From the project root directory, run:

```bash
make install
```

This command automatically:

1. Creates the Conda environment `neuralbandit-drift` with Python 3.12.
2. Installs the dependencies listed in `requirements.txt`.
3. Installs `ipykernel`.
4. Configures the project path through a `.pth` file, allowing Python to import modules from `src/` directly from the notebooks.
5. Registers the Jupyter kernel as `Python (NeuralBandit Drift)`.

To manually activate the environment:

```bash
conda activate neuralbandit-drift
```

### Option 2: Python venv (Without Conda)

If you prefer not to use Conda, you can create a virtual environment using Python's built-in `venv` module.

Run the following commands from the project root directory.

**1. Create the environment**

```bash
python3.12 -m venv .venv
```

**2. Activate the environment**

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
pip install ipykernel
```

**4. Configure the project path**

This step allows Python to recognize the `src/` modules from any notebook without manually modifying `sys.path`.

```bash
python -c "import site; from pathlib import Path; Path(site.getsitepackages()[0], 'neuralbandit_drift.pth').write_text(str(Path.cwd().resolve()) + '\n')"
```

**5. Register the Jupyter kernel**

```bash
python -m ipykernel install --user --name neuralbandit-drift --display-name "Python (NeuralBandit Drift)"
```

In the notebooks, select the kernel **Python (NeuralBandit Drift)**.

## Data

The dataset is not stored in the repository. `01_data_exploration.ipynb` downloads the Forest Cover Type dataset with scikit-learn (an internet connection is required the first time), discretizes the numerical features and saves `data/X_processed.npy` and `data/y.npy`. **Run Notebook 01 before any other notebook.**

## Experimental workflow

After setting up the environment, execute the notebooks in numerical order, starting with `01` and ending with `12`. You can open them one by one, or run the whole sequence from the terminal (see [Running all notebooks from the terminal](#running-all-notebooks-from-the-terminal)).

The notebooks follow a sequential workflow: they introduce the data and experimental environment, implement the algorithms, evaluate adaptive approaches, and finally compare their performance. Notebooks 09 and 10 load the runs of the original algorithms saved by Notebooks 04–07, and Notebook 12 only loads the results of the other notebooks, so it must be run last.

| Notebook | Description | Approx. time (full protocol) |
|---|---|---|
| `01_data_exploration.ipynb` | Explores and analyzes the dataset used in the experiments. | 2 min |
| `02_contextual_bandit_environment.ipynb` | Introduces and tests the contextual bandit environment. | < 1 min |
| `03_neuralbandit1_stationary.ipynb` | Implements and evaluates the NeuralBandit 1 algorithm. | 15 min |
| `04_neuralbandit2_stationary.ipynb` | Implements and evaluates the NeuralBandit 2 algorithm. | 3 h |
| `05_neuralbandit3_original_stationary.ipynb` | Implements and evaluates the NeuralBandit 3 algorithm. | 2.5 h |
| `06_neuralbandit3_modified_stationary.ipynb` | Evaluates a modified version of NeuralBandit 3. | 3.5 h |
| `07_nonstationary.ipynb` | Introduces non-stationary settings into the experimental analysis. | 8.5 h |
| `08_neuralbandit1_adaptive.ipynb` | Evaluates an adaptive version of NeuralBandit 1. | 2 h |
| `09_neuralbandit2_adaptive.ipynb` | Evaluates an adaptive version of NeuralBandit 2. | 12 h |
| `10_neuralbandit3_adaptive.ipynb` | Evaluates an adaptive version of NeuralBandit 3. | 6.5 h |
| `11_baselines.ipynb` | Implements and evaluates baseline methods for comparison. | 1 h |
| `12_comparison.ipynb` | Compares the experimental approaches and summarizes their results. | 1 min |

Times are approximate, measured on a laptop with one notebook running at a time. All experiments use 10 runs of 2,500,000 interactions with seeds 710–719.

### Running all notebooks from the terminal

Instead of opening each notebook manually, you can run the full sequence (`01` to `12`, in order) with a single command. Run it from the project root. If a notebook fails, execution stops.

**Option 1: Makefile**

```bash
make run
```

This runs `run_pipeline.sh` using the `neuralbandit-drift` Conda environment created by `make install`. You do not need to activate the environment first. By default, the script executes temporary copies of the notebooks, so the original `.ipynb` files are **not modified** (see [Saving outputs in the notebooks](#saving-outputs-in-the-notebooks)).

**Option 2: Shell script (no `make` required)**

The script does not activate the environment by itself, so activate it first (in the same terminal), depending on how you set it up:

```bash
conda activate neuralbandit-drift      # Conda
source .venv/bin/activate              # venv (macOS / Linux)
```

Then launch the script in either of these ways:

```bash
# A) make it executable (first time only) and run it
chmod +x run_pipeline.sh
./run_pipeline.sh

# B) or run it through bash, without chmod
bash run_pipeline.sh
```

By default, the executed copies are written to a temporary directory that is deleted when the script ends, so the original `.ipynb` files are **not modified**. Anything the notebooks save by themselves (`data/`, `results/`) is still generated normally.

#### Saving outputs in the notebooks

To overwrite the notebooks with their executed outputs (plots, tables, prints), set `INPLACE=1`:

```bash
make run INPLACE=1
# or
INPLACE=1 bash run_pipeline.sh
```

This is recommended only for the final run with the full protocol. Test runs with reduced parameters (for example `N_RUNS = 1`) should use the default mode, so that their outputs are not saved in the notebooks and the git diffs stay small.

The execution order is defined in the `NOTEBOOKS` list in `run_pipeline.sh`. To skip a notebook, remove or comment out its line there.

> **Note:** the full protocol takes roughly 40 hours in total (see the table above). Because Notebooks 04–11 reuse the `.npz` files already saved in `results/`, you can safely stop and rerun the pipeline: finished runs are loaded instead of recomputed. For a quick check, set `N_RUNS = 1` as described in [Quick test](#quick-test) before launching.

### Saved runs

Notebooks 04–11 save each run as an `.npz` file in `results/` and load it if it already exists, instead of running it again. To rerun an experiment from scratch, delete its `.npz` files. The `.npz` files are not stored in the repository; the per-run summaries (`run_summaries.csv`) are.

### Quick test

To check that the code runs without waiting for the full protocol, set `N_RUNS = 1` in the configuration cell of each notebook (and also `N_STATIONARY_RUNS = 1` in Notebooks 09 and 10). With the same seeds, the results of each run are identical to those of the full protocol; only the averages over runs change.

**Results and visualizations:** The results tables, performance metrics, and plots generated during each experiment can be found in their corresponding notebooks. Each notebook contains the outputs and visualizations associated with the algorithm or experimental setting being evaluated when it is run interactively. By default, running the pipeline from the terminal does not store outputs inside the notebooks; only the files that the notebooks save by themselves (`results/`, `data/`) are kept. Use `INPLACE=1` to save the outputs in the notebooks (see [Saving outputs in the notebooks](#saving-outputs-in-the-notebooks)).

## Reference

R. Allesiardo, R. Féraud and D. Bouneffouf. *A Neural Networks Committee for the Contextual Bandit Problem.* In Neural Information Processing (ICONIP 2014), Lecture Notes in Computer Science, vol. 8834, pp. 374–381. Springer, 2014. doi:10.1007/978-3-319-12637-1_47
