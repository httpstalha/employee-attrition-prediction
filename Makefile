.PHONY: all setup notebook run clean help

VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

# Default target — runs the full pipeline
all: setup notebook run

# Create virtual environment and install dependencies
setup:
	@echo "===================================="
	@echo "  Setting up virtual environment..."
	@echo "===================================="
	@test -d $(VENV) || python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "✓ Setup complete."

# Generate Jupyter Notebook
notebook:
	@echo "===================================="
	@echo "  Generating Jupyter Notebook..."
	@echo "===================================="
	$(PYTHON) src/create_notebook.py
	@echo "✓ Notebook generated."

# Run the full ML pipeline with verification
run:
	@echo "===================================="
	@echo "  Running ML Pipeline..."
	@echo "===================================="
	$(PYTHON) src/verify.py
	@echo "✓ Pipeline completed successfully."

# Remove all generated outputs (keeps source code intact)
clean:
	@echo "===================================="
	@echo "  Cleaning generated outputs..."
	@echo "===================================="
	rm -rf data/raw/*.csv
	rm -rf data/processed/*.pkl
	rm -rf models/*.pkl
	rm -rf reports/figures/*.png
	rm -f reports/Employee_Attrition_Report.pdf
	rm -f reports/Employee_Attrition_Report.md
	rm -f notebooks/attrition_pipeline.ipynb
	@echo "✓ Clean complete."

# Show available commands
help:
	@echo ""
	@echo "  Employee Attrition Prediction — Makefile Commands"
	@echo "  ================================================="
	@echo ""
	@echo "  make          — Run full pipeline (setup + notebook + run)"
	@echo "  make setup    — Create venv and install dependencies"
	@echo "  make notebook — Generate Jupyter Notebook"
	@echo "  make run      — Execute the ML pipeline verification"
	@echo "  make clean    — Remove all generated outputs"
	@echo "  make help     — Show this help message"
	@echo ""
