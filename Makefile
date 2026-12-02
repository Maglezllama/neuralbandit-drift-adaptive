ENV_NAME = neuralbandit-drift
PYTHON_VERSION = 3.12

SHELL = /bin/bash
# Python of the Conda environment (used directly, so that no other Python on the system is used by mistake)
ENV_PYTHON = $$(conda info --base)/envs/$(ENV_NAME)/bin/python

NOTEBOOKS = \
	01_data_exploration \
	02_contextual_bandit_environment \
	03_neuralbandit1_stationary \
	04_neuralbandit2_stationary \
	05_neuralbandit3_original_stationary \
	06_neuralbandit3_modified_stationary \
	07_nonstationary \
	08_neuralbandit1_adaptive \
	09_neuralbandit2_adaptive \
	10_neuralbandit3_adaptive \
	11_baselines \
	12_comparison

.PHONY: install

install:
	conda env remove --name $(ENV_NAME) --all -y || true
	conda create --name $(ENV_NAME) -y python=$(PYTHON_VERSION)
	$(ENV_PYTHON) -m pip install -r requirements.txt
	$(ENV_PYTHON) -m pip install ipykernel
	$(ENV_PYTHON) -c "import site; from pathlib import Path; Path(site.getsitepackages()[0], 'neuralbandit_drift.pth').write_text('$(CURDIR)\n')"
	$(ENV_PYTHON) -m ipykernel install --user --name $(ENV_NAME) --display-name "Python (NeuralBandit Drift)"

run:
	@for nb in $(NOTEBOOKS); do \
		echo "▶ $$nb"; \
		$(ENV_PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/$$nb.ipynb \
			--ExecutePreprocessor.kernel_name=$(ENV_NAME) \
			--ExecutePreprocessor.timeout=-1 || exit 1; \
	done