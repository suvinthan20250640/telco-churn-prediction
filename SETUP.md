# Setup and Run Instructions

These steps are for Windows PowerShell.

## 1. Python requirements

- You need Python 3.12 or newer. The package versions in `requirements.txt` need it (numpy 2.5.4 needs Python 3.12 or newer).
- The versions in `requirements.txt` were tested with Python 3.14.
- Check your Python version in PowerShell:

```
python --version
```

If `python` is not found, install Python from python.org. Tick the box "Add Python to PATH" during the installation. Then close and open PowerShell again.

You also need Git to clone the repository.

## 2. Clone the GitHub repository

```
git clone <your-github-repository-url>
cd telco-churn-prediction
```

Use your own repository link instead of `<your-github-repository-url>`. All the next commands must be run inside this project folder (the folder that has `main.py`).

## 3. Create a virtual environment

```
python -m venv .venv
```

## 4. Activate the virtual environment

```
.venv\Scripts\Activate.ps1
```

You should see `(.venv)` at the start of the PowerShell line.

If PowerShell says "running scripts is disabled on this system", run this command once and try again:

```
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

## 5. Install the packages

```
python -m pip install -r requirements.txt
```

This installs pandas, numpy, scikit-learn, matplotlib, seaborn and jupyter.

## 6. Dataset

The original dataset is already in the repository at this path:

```
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

You do not need to download it. If the file is missing, download "Telco Customer Churn" from Kaggle and save it with this exact name in the `data/raw` folder.

## 7. Run main.py

```
python main.py
```

What it does:

- cleans the data and saves `data/processed/telco_clean.csv`
- trains the default models and the tuned models
- prints the test results, the best tuned model and the fairness check
- saves the files in the `results` and `graphs` folders

The grid search can take a few minutes. At the end you should see the message "Results saved in the results/ and graphs/ folders."

The output files are listed in `README.md`.

## 8. Run the EDA notebook (optional)

```
cd notebooks
jupyter notebook
```

Open `01_eda.ipynb` in the browser and run all the cells. The notebook must be run from the `notebooks` folder because it uses paths that start with `../`. The graphs are saved in the `graphs` folder.

## Common errors and simple solutions

| Error | Simple solution |
|---|---|
| `python` is not recognized | Install Python and tick "Add Python to PATH". Then open a new PowerShell window. |
| Running scripts is disabled (when activating the virtual environment) | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` and activate again. |
| `No matching distribution found` for numpy or pandas | Your Python version is too old. Install Python 3.12 or newer. |
| `ModuleNotFoundError: No module named 'pandas'` (or sklearn, matplotlib) | The virtual environment is not active, or the packages are not installed. Activate it and run `python -m pip install -r requirements.txt` again. |
| `ModuleNotFoundError: No module named 'src'` | Run `python main.py` from the project folder. Do not run it from inside the `src` folder. |
| `Dataset not found at data/raw/...` | Check that the csv file is in `data/raw` with the correct name. Also check that you are in the project folder. |
| `TotalCharges is missing for ... customer(s) with tenure > 0` | The dataset file was changed or is not the original one. Use the original dataset file. |
| The notebook gives `FileNotFoundError` for `../data/raw/...` | Start Jupyter from the `notebooks` folder (see step 8). |
| The results are slightly different from my results | Check your package versions with `pip list`. Use the versions in `requirements.txt`. |