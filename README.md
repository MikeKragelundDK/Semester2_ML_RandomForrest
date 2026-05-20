# Machine Learning Mini Project

This repository contains a Jupyter Notebook for the Spring 2026 machine learning mini project.

The project uses the shuffled UCI Secondary Mushroom dataset for binary classification:

- `edible`
- `poisonous`

It compares two fundamental machine learning model architectures from the assignment:

- Random Forest
- Histogram-Based Gradient Boosting

The notebook covers data preparation, preprocessing inside scikit-learn pipelines, training, hyperparameter tuning, evaluation, model comparison, cross-validation plots, and permutation-importance plots.

## Files

- `notebooks/mushroom_random_forest_hgb.ipynb` - the main Jupyter Notebook
- `scripts/mushroom_helpers.py` - helper functions imported by the notebook
- `README.md` - setup and run instructions

## Dependencies

The notebook uses:

- `numpy` - numerical arrays and helper calculations
- `pandas` - loading, cleaning, and summarising tabular data
- `scikit-learn` - preprocessing pipelines, model training, cross-validation, evaluation, and permutation importance
- `matplotlib` - plots saved and displayed by the notebook
- `ipykernel` - Jupyter kernel support for the virtual environment
- `nbconvert` - optional command-line notebook execution
- `jupyterlab` - browser-based notebook interface

## Run Locally

From this folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy pandas scikit-learn matplotlib ipykernel nbconvert jupyterlab
.\.venv\Scripts\python -m ipykernel install --user --name mushroom-mini-project --display-name "Python (mushroom-mini-project)"
jupyter lab notebooks\mushroom_random_forest_hgb.ipynb
```

Then run all notebook cells from top to bottom.

The notebook downloads `SecondaryData/secondary_data_shuffled.csv` from the dataset authors' official GitHub release if `data/secondary_mushroom.csv` is missing. During execution it creates local outputs in:

- `data/`
- `results/`
- `figures/`

These folders are runtime artefacts.
