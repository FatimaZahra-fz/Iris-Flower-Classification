# Iris Flower Classification using Random Forest

A polished Streamlit dashboard that classifies Iris flowers from sepal and petal measurements. It uses scikit-learn's built-in Iris dataset and a reproducible 100-tree Random Forest classifier.

## Features

- Dashboard with dataset and model KPIs, species distribution, and measurement visualizations.
- Flower prediction with synchronized sliders and numeric fields, probability scores, and consistent iris photography.
- Dataset explorer with species filtering, measurement filtering, descriptive statistics, and interactive Plotly charts.
- Model performance page with accuracy, classification metrics, a confusion-matrix heatmap, and feature importance.
- About page describing the data and modeling workflow.
- Locally bundled iris photography and SVG assets; no external image or dataset download is required.

## Project layout

```text
iris_project/
├── app.py
├── data.py
├── model.py
├── requirements.txt
├── README.md
├── assets/
│   ├── iris_banner.jpg
│   ├── iris_banner.svg
│   ├── logo.svg
│   ├── setosa.svg
│   ├── versicolor.svg
│   └── virginica.svg
└── .streamlit/
    └── config.toml
```

## Setup and run in VS Code

1. Open the `iris_project` folder in VS Code.
2. Open **Terminal → New Terminal** and create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

3. Activate it in Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt instead:

   ```bat
   .venv\Scripts\activate.bat
   ```

4. Install the project dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

5. Launch Streamlit from the project directory:

   ```powershell
   streamlit run app.py
   ```

   Streamlit opens the dashboard in your browser. Stop it with **Ctrl+C** in the terminal.

## How the model works

The app loads all 150 samples from `sklearn.datasets.load_iris`, uses the four measurements as features and species as the target, then makes an 80/20 stratified train/test split with `random_state=42`. A `RandomForestClassifier` with 100 estimators is trained and its performance is evaluated on the held-out test set. The model is cached for the Streamlit session so it is not retrained on every interaction.

## Troubleshooting

- **`python` is not recognized:** install Python 3.9 or newer, enable **Add Python to PATH** in the installer, then restart VS Code.
- **`streamlit` is not recognized:** activate `.venv` and run `python -m pip install -r requirements.txt`; then launch with `python -m streamlit run app.py`.
- **PowerShell activation is blocked:** use the Command Prompt activation command above, or select the `.venv` interpreter in VS Code with **Python: Select Interpreter**.
- **Wrong folder or missing `app.py`:** make sure the terminal is open in `iris_project` before running the Streamlit command.
- **Port 8501 is already in use:** run `streamlit run app.py --server.port 8502`.
- **App loads but buttons do not respond:** activate the project environment and run `python -m pip install -r requirements.txt` to install the compatible Streamlit WebSocket dependency.

The Iris dataset is bundled with scikit-learn, so no separate CSV file is needed.
