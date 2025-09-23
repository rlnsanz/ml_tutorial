.PHONY: install clean train

VENV_NAME := .venv
PYTHON := $(VENV_NAME)/bin/python3
PIP := $(VENV_NAME)/bin/pip3

install: $(VENV_NAME)/bin/activate
	$(PIP) install -r requirements.txt

$(VENV_NAME)/bin/activate:
	python3 -m venv $(VENV_NAME)
	$(PIP) install --upgrade pip

train: $(VENV_NAME)/bin/activate train.py
	$(PYTHON) train.py

clean:
	rm -rf $(VENV_NAME)
	find . -type f -name '*.pyc' -delete
	find . -type d -name '__pycache__' -delete