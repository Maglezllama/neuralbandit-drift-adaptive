ENV_NAME = neuralbandit-drift
PYTHON_VERSION = 3.12

SHELL = /bin/bash
CONDA_ACTIVATE = source $$(conda info --base)/etc/profile.d/conda.sh ; conda activate ; conda activate

install:
	conda create --name $(ENV_NAME) -y python=$(PYTHON_VERSION) --force
	$(CONDA_ACTIVATE) $(ENV_NAME) && \
	pip install -r requirements.txt && \
	pip install ipykernel && \
	python -c "import site; from pathlib import Path; Path(site.getsitepackages()[0], 'neuralbandit_drift.pth').write_text('$(CURDIR)\n')" && \
	python -m ipykernel install --user --name $(ENV_NAME) --display-name "Python (NeuralBandit Drift)"