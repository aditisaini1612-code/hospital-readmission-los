# CarePath Analytics: Readmission & Length-of-Stay Prototype

A local Streamlit portfolio project using Python, pandas, NumPy, scikit-learn, SQLite/SQL, Matplotlib, and seaborn. It contains two retrospective ML tasks:

1. Estimate probability of readmission within 30 days, scored at discharge.
2. Estimate length of stay in days, scored at admission.

## Important limits

This is an educational prototype, not a clinical tool. The public UCI dataset represents diabetes encounters from 130 U.S. hospitals during 1999–2008. Results may not transfer to a different patient group, hospital, or country. Do not upload identifiable patient data or use model results to direct care.

The overview contains no invented sample predictions. Before data are uploaded it shows setup guidance; before model training, predictions are marked as unavailable.

## Dataset setup

1. Download the UCI **Diabetes 130-US Hospitals for Years 1999–2008** dataset from <https://archive.ics.uci.edu/dataset/296/diabetes%2B130-us+hospitals+for+years+1999-2008>.
2. Extract `diabetic_data.csv` (and keep the ID mapping file for reference).
3. Launch the app and upload `diabetic_data.csv` from the sidebar.

The expected columns include `patient_nbr`, `encounter_id`, `readmitted`, and `time_in_hospital`.

## Run on Windows

1. Install Python 3.11 or newer.
2. Double-click `run_app.bat`. It creates `.venv`, installs the listed packages, and starts Streamlit.
3. Upload the dataset CSV in the left sidebar.
4. Open **Model evaluation** and select **Train models**.
5. Review one held-out encounter in **Encounter review**.

## Model design

- Readmission target: `readmitted == '<30'` becomes 1; `>30` and `NO` become 0.
- LOS target: `time_in_hospital` (days).
- Split: 80/20 GroupShuffleSplit by `patient_nbr` to keep each patient's encounters in one side.
- Readmission baseline: prior-probability dummy model; first ML model: balanced Logistic Regression.
- LOS baseline: training median; first ML model: Random Forest Regressor.
- Readmission metrics: PR-AUC, ROC-AUC, precision, recall, Brier score, confusion matrix.
- LOS metrics: MAE, RMSE, and R².
- Preprocessing is inside scikit-learn Pipelines so imputers and encoders are fitted on training data only.

## SQL

The app creates `data/hospital_outcomes.sqlite3` locally. It stores an `encounters` table and a `model_runs` table. The database is ignored by Git and can be removed to clear the local copy.

## Power BI

On **Model evaluation**, download the held-out predictions CSV. On **Data & privacy**, prepare a cohort summary CSV. Import either into Power BI Desktop. Keep readmission probability, predicted LOS, and actual outcome fields visibly distinct.

## Project structure

```text
app.py              Streamlit pages and user interface
src/data.py         CSV loading, validation, and targets
src/modeling.py     preprocessing, patient split, model fitting, metrics
src/database.py     SQLite repository class and SQL persistence
src/project.py      object-oriented project coordinator
src/charts.py       seaborn and Matplotlib charts
```

## Modeling caveats

The readmission model is evaluated at discharge and uses encounter-summary information available by then. The LOS model is intended for admission-time use and therefore uses a smaller admission/prior-history feature set. The dataset does not provide rich feature timestamps; this is still a retrospective approximation. The fixed 0.50 classification cutoff is a demonstration setting, not a clinical threshold. Assess subgroup performance and calibration before making claims about utility.
