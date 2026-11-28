# NeuralBandit Drift Adaptive

Implementation and evaluation of Neural Bandit algorithms in stationary and non-stationary environments, including adaptation mechanisms for concept drift and comparison against baseline methods.

## Project Structure

```text
neuralbandit-drift-adaptive/
│
├── data/               # Datasets
├── notebooks/          # Experiments and analysis
├── results/            # Results and metrics
├── src/                # Algorithms and environment implementations
│
├── Makefile
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.12
- Git
- Conda (optional)

## Environment Setup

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

## Experimental Workflow

After setting up the environment, execute the notebooks in numerical order, starting with `01` and ending with `12`.

The notebooks follow a sequential workflow: they introduce the data and experimental environment, implement the algorithms, evaluate adaptive approaches, and finally compare their performance.

| Notebook | Description |
|---|---|
| `01_data_exploration.ipynb` | Explores and analyzes the dataset used in the experiments. |
| `02_contextual_bandit_environment.ipynb` | Introduces and tests the contextual bandit environment. |
| `03_neuralbandit1.ipynb` | Implements and evaluates the NeuralBandit 1 algorithm. |
| `04_neuralbandit2.ipynb` | Implements and evaluates the NeuralBandit 2 algorithm. |
| `05_neuralbandit3.ipynb` | Implements and evaluates the NeuralBandit 3 algorithm. |
| `06_neuralbandit3_modified.ipynb` | Evaluates a modified version of NeuralBandit 3. |
| `07_nonstationary.ipynb` | Introduces non-stationary settings into the experimental analysis. |
| `08_neuralbandit1_adaptive.ipynb` | Evaluates an adaptive version of NeuralBandit 1. |
| `09_neuralbandit2_adaptive.ipynb` | Evaluates an adaptive version of NeuralBandit 2. |
| `10_neuralbandit3_adaptive.ipynb` | Evaluates an adaptive version of NeuralBandit 3. |
| `11_baselines.ipynb` | Implements and evaluates baseline methods for comparison. |
| `12_comparison.ipynb` | Compares the experimental approaches and summarizes their results. |

**Results and Visualizations:** The results tables, performance metrics, and plots generated during each experiment can be found in their corresponding notebooks. Each notebook contains the outputs and visualizations associated with the algorithm or experimental setting being evaluated.

**Important:** Run the notebooks in the specified order to reproduce the complete experimental workflow and obtain the final comparison results. Execute all cells in each notebook before moving to the next one.

## Using the Project

Once the environment is configured, open Jupyter Notebook or JupyterLab and select the following kernel:

```text
Python (NeuralBandit Drift)
```

Modules from `src/` can now be imported directly into the notebooks.

For example:

```python
from src.environment import ContextualBanditEnvironment
from src.neuralbandit2 import NeuralBandit2
```

There is no need to manually add `sys.path` or define the project root in each notebook.

## Important Notes

- Run the installation commands from the repository root directory.

- If the project is moved to another location, update the `.pth` file from the new project root directory.

  **For Conda:**

  ```bash
  conda activate neuralbandit-drift

  python -c "import site; from pathlib import Path; Path(site.getsitepackages()[0], 'neuralbandit_drift.pth').write_text(str(Path.cwd().resolve()) + '\n')"
  ```

  **For Python venv:**

  macOS / Linux:

  ```bash
  source .venv/bin/activate

  python -c "import site; from pathlib import Path; Path(site.getsitepackages()[0], 'neuralbandit_drift.pth').write_text(str(Path.cwd().resolve()) + '\n')"
  ```

  Windows:

  ```powershell
  .venv\Scripts\activate

  python -c "import site; from pathlib import Path; Path(site.getsitepackages()[0], 'neuralbandit_drift.pth').write_text(str(Path.cwd().resolve()) + '\n')"
  ```

- If new dependencies are added, include them in `requirements.txt` and install them in the active environment.

- Make sure to select the `Python (NeuralBandit Drift)` kernel before running the notebooks.
