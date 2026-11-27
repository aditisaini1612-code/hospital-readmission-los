# hospital-readmission-los
A Streamlit dashboard that analyzes a public, de-identified hospital dataset to estimate 30-day readmission probability and length of stay. Includes data visualizations, model evaluation, local SQLite storage, and Power BI CSV exports. Educational project only—not for clinical decisions.
# CarePath Analytics: Hospital Readmission & Length-of-Stay Predictor

CarePath Analytics is an educational data science project that explores two questions using historical hospital encounter records:

1. Can a model estimate whether a patient was readmitted within 30 days?
2. Can a model estimate how many days a hospital encounter lasted?

The project provides a Streamlit dashboard for exploring the dataset, viewing model evaluation results, reviewing retrospective test examples, and exporting summary data for Power BI. It uses the public, de-identified **Diabetes 130-US Hospitals for Years 1999–2008** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes%2B130-us+hospitals+for+years+1999-2008).

> **Educational use only:** This project is a retrospective prototype. It is not a medical device, diagnosis tool, or source of care recommendations. Its results must not be used to make decisions about real patients.

## Project features

- **Hospital outcomes overview:** Summarizes the uploaded cohort and visualizes readmission outcomes, length of stay, and readmission patterns by age band.
- **Readmission model:** Estimates the probability that an encounter in the held-out test set was followed by a readmission within 30 days.
- **Length-of-stay model:** Estimates length of stay in days using a separate regression model.
- **Encounter review:** Displays selected details and model outputs for historical encounters held aside during evaluation.
- **Model evaluation:** Reports classification and regression metrics so model performance can be reviewed beyond a single accuracy score.
- **SQLite storage:** Saves the de-identified encounter table and model-run summaries in a SQLite database.
- **Power BI exports:** Downloads held-out predictions and cohort summaries as CSV files.
- **Data and privacy page:** Shows dataset checks and explains the project’s data-use limits.

## How the project works

1. Download and extract the UCI dataset.
2. Upload `diabetic_data.csv` using the app’s sidebar.
3. The app validates and prepares the data for analysis.
4. Choose **Train models** on the Model evaluation page.
5. The app separates training and evaluation records by patient ID, trains the models, and reports their performance on held-out records.
6. Review the charts, evaluation metrics, and retrospective encounter examples.
7. Download CSV summaries for further analysis in Power BI.

The test examples come from historical records, so their actual outcomes are already known. They demonstrate how model outputs can be reviewed; they are not live predictions for current patients.

## Models and evaluation

The readmission task is a binary classification problem. The target is based on the dataset’s `readmitted` field: `<30` is treated as readmission within 30 days, while `>30` and `NO` are treated as no readmission within 30 days.

The length-of-stay task is a regression problem. Its target is the number of days recorded in `time_in_hospital`.

The project uses a patient-separated 80/20 holdout split to reduce the chance that encounters from the same patient appear in both training and test groups. Preprocessing is performed within scikit-learn pipelines so transformations are learned from training data.

Reported readmission metrics include:

- **PR-AUC:** Summarizes precision and recall across classification thresholds. It is useful when the classes are imbalanced.
- **Recall:** The share of actual positive cases the model flags.
- **Precision:** The share of model-flagged positive cases that are positive in the test data.
- **Brier score:** Measures the accuracy of predicted probabilities; lower is generally better.
- **Confusion matrix:** Shows correct and incorrect predictions at the displayed cutoff.

Reported length-of-stay metrics include:

- **MAE:** Average absolute prediction error, in days.
- **RMSE:** Prediction error that gives larger errors more weight, in days.
- **R²:** A measure of how much variation the model explains relative to a simple baseline.

The displayed 0.50 classification cutoff is a demonstration setting, not a clinically selected threshold. Model performance on this historical dataset does not establish that the models would work for another hospital or patient population.

## Technology

- Python
- Streamlit
- pandas and NumPy
- scikit-learn
- Matplotlib and seaborn
- SQLite and SQL
- Power BI for optional exploration of downloaded CSV files

## Dataset and limitations

The dataset contains historical diabetes-related encounters from 130 U.S. hospitals during 1999–2008. It is not recent, and it may not represent current care, other hospitals, or populations outside the dataset.

Use only the public, de-identified dataset for this project. Do not upload identifiable patient information or other private health data. The dataset and project are for learning and retrospective analysis only.

## Run locally on Windows

1. Install Python 3.11 or newer.
2. Download and extract the UCI dataset.
3. Open this project folder in VS Code.
4. Double-click `run_app.bat`, or run it from PowerShell:

   ```powershell
   .\run_app.bat
