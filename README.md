# Linear Regression Data Science Project

This repository contains a complete structured **linear regression** workflow with:
- data loading and cleaning
- missing value handling for numerical and categorical columns
- duplicate row removal
- outlier analysis and treatment
- feature correlation heatmap and high-correlation reduction
- preprocessing, model training, and evaluation
- interactive Streamlit application

## Project structure

- `main.py` - orchestrates the full pipeline using the raw dataset found in `data/raw/`
- `src/` - reusable modules for cleaning, preprocessing, EDA, training, and evaluation
- `streamlit_app/app.py` - interactive Streamlit dashboard for the workflow
- `requirements.txt` - Python dependencies

## Data folders

- `data/raw/` — place raw input CSV files here; the app and pipeline auto-load the first CSV found here
- `data/cleaned/` — save cleaned/preprocessed datasets here (e.g. `cleaned_ola.csv`)

## Setup

1. Create a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the sample pipeline:

```bash
python main.py
```

4. Start the Streamlit app:

```bash
streamlit run streamlit_app/app.py
```

## Notes

- The sample pipeline uses the built-in California housing dataset.
- You can upload your own CSV file through the Streamlit sidebar.
- The app includes EDA, data cleaning, correlation heatmap, outlier treatment, and model evaluation.
