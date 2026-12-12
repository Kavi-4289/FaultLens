# FaultLens

## Offline Network Intrusion Detection Dashboard

FaultLens is a machine learning-based network intrusion detection
dashboard that analyzes network traffic records and identifies
BENIGN, FTP-Patator, and SSH-Patator traffic.

## Features

- Random Forest classification
- Network traffic analysis
- Attack prediction and severity categorization
- Risk score visualization
- Global and individual SHAP explanations
- Confusion matrix and evaluation metrics
- CSV detection results export
- Streamlit dashboard

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- SHAP
- Joblib

## Run the Project

Install dependencies:

    python -m pip install -r requirements.txt

Start the dashboard from the project root:

    python -m streamlit run dashboard/app.py

## Dataset

The project uses network traffic records based on CICIDS2017,
with BENIGN, FTP-Patator, and SSH-Patator classes.

## Project Scope

FaultLens performs offline analysis of CSV network traffic data.
It is not a live network monitoring system.