import os

# Limit numerical-library threads before importing NumPy.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import gc
import csv
from pathlib import Path
from collections import Counter, defaultdict

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FaultLens | AI Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)

st.html("""
<style>

/* ===== GLOBAL THEME ===== */

/* ===== GLOBAL PROFESSIONAL THEME ===== */

.stApp {
    background:
        radial-gradient(
            circle at 85% 5%,
            rgba(20, 184, 166, 0.08),
            transparent 28%
        ),
        linear-gradient(
            135deg,
            #070D18 0%,
            #0B1424 55%,
            #0A1928 100%
        );
    color: #E5EAF3;
    font-family: "Segoe UI", Arial, sans-serif;
}

.block-container {
    max-width: 1700px;
    padding: 2rem 2.8rem 3.5rem 2.8rem;
}

/* Main content spacing */
[data-testid="stMainBlockContainer"] {
    padding-top: 1.5rem;
}

/* Smooth page appearance */
[data-testid="stAppViewContainer"] {
    background: transparent;
}


/* ===== SIDEBAR ===== */
[data-testid="stSidebar"] {
    background: #0B1424;
    border-right: 1px solid #1E3048;
}

[data-testid="stSidebar"] > div {
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] p {
    color: #A8B5C8;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #F1F5F9 !important;
}

/* ===== HEADINGS ===== */
h1, h2, h3, h4 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
    letter-spacing: -0.3px;
}

h1 {
    font-size: 2.2rem !important;
}

h2 {
    font-size: 1.65rem !important;
}

h3 {
    font-size: 1.2rem !important;
}

/* ===== BODY TEXT ===== */
p, label, li, .stMarkdown {
    color: #C4CEDD;
}

/* ===== METRIC CARDS ===== */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #14243A, #101B2D);
    border: 1px solid #263C57;
    border-radius: 14px;
    padding: 20px 22px;
    min-height: 120px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.22);
}

[data-testid="stMetricLabel"] {
    color: #9AAAC0 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #5EEAD4 !important;
    font-size: 27px !important;
    font-weight: 800 !important;
}

[data-testid="stMetricDelta"] {
    color: #5EEAD4 !important;
}

/* ===== BUTTONS ===== */
.stButton > button {
    background: linear-gradient(110deg, #087F8C, #0D9488);
    color: white;
    border: 1px solid #2DD4BF;
    border-radius: 9px;
    min-height: 43px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #0F766E;
    border-color: #5EEAD4;
    color: white;
}

/* ===== DOWNLOAD BUTTONS ===== */
.stDownloadButton > button {
    background: #173B70;
    color: white;
    border: 1px solid #3B82F6;
    border-radius: 9px;
    min-height: 43px;
    font-weight: 600;
}

.stDownloadButton > button:hover {
    background: #1D4ED8;
    color: white;
}

/* ===== INPUTS ===== */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #14243A !important;
    color: #F8FAFC !important;
    border: 1px solid #344B67 !important;
    border-radius: 8px !important;
}

[data-baseweb="select"] {
    background: #14243A !important;
    border-radius: 8px !important;
}

/* ===== DATA TABLES ===== */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid #263C57;
    border-radius: 10px;
    overflow: hidden;
}

/* ===== EXPANDERS ===== */
[data-testid="stExpander"] {
    background: #111E31;
    border: 1px solid #263C57;
    border-radius: 10px;
}

/* ===== ALERTS ===== */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* ===== DIVIDERS ===== */
hr {
    border-color: #263C57;
    opacity: 0.8;
}

/* ===== CHART CONTAINERS ===== */
[data-testid="stPlotlyChart"],
.stPyplot {
    background: #101B2D;
    border: 1px solid #263C57;
    border-radius: 12px;
    padding: 10px;
}

/* ===== PROGRESS BAR ===== */
[data-testid="stProgressBar"] > div > div {
    background: #2DD4BF;
}

/* ===== CAPTIONS ===== */
[data-testid="stCaptionContainer"] {
    color: #8292A8;
    font-size: 12px;
}

/* ===== FILE UPLOADER ===== */
[data-testid="stFileUploader"] {
    background: #101B2D;
    border: 1px dashed #34516F;
    border-radius: 12px;
    padding: 12px;
}

/* ===== SCROLLBAR ===== */
::-webkit-scrollbar {
    width: 7px;
}

::-webkit-scrollbar-track {
    background: #080D19;
}

::-webkit-scrollbar-thumb {
    background: #344B67;
    border-radius: 10px;
}

/* ===== PROFESSIONAL SIDEBAR ===== */

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
    color: #5EEAD4 !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    margin-top: 18px;
}

[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: linear-gradient(135deg, #14243A, #102033);
    border: 1px solid #263D52;
    border-radius: 10px;
    padding: 12px;
    min-height: auto;
}

[data-testid="stSidebar"] [data-testid="stAlert"] {
    border-radius: 9px;
    font-size: 12px;
}

[data-testid="stSidebar"] hr {
    border-color: #263D52;
    margin: 18px 0;
}
/* ===== SIDEBAR NAVIGATION POLISH ===== */

[data-testid="stSidebar"] a[href^="#"] {
    display: flex !important;
    align-items: center;
    min-height: 42px;
    line-height: 1.4;
    letter-spacing: 0.2px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] a[href^="#"]:focus {
    outline: 2px solid #5EEAD4;
    outline-offset: 2px;
}

.main-header {
    background:
        radial-gradient(
            circle at 90% 10%,
            rgba(45, 212, 191, 0.10),
            transparent 35%
        ),
        linear-gradient(
            115deg,
            #0B1728,
            #102B40 55%,
            #123C4A
        );
    padding: 38px 40px;
    border-radius: 16px;
    border: 1px solid #24566A;
    margin-bottom: 24px;
    box-shadow:
        0 10px 35px rgba(0, 0, 0, 0.28),
        0 0 18px rgba(45, 212, 191, 0.07);
    position: relative;
    overflow: hidden;
}


.header-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}

.header-tag {
    color: #5EEAD4;
    background: rgba(94,234,212,0.10);
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.4px;
}

.header-status {
    display: inline-flex;
    align-items: center;
    color: #FBBF24;
    background: rgba(251,191,36,0.08);
    border: 1px solid rgba(251,191,36,0.35);
    padding: 8px 14px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
}

.status-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    background: #FBBF24;
    border-radius: 50%;
    margin-right: 8px;
    box-shadow: 0 0 8px rgba(251,191,36,0.6);
}

.main-header h1 {
    color: #F8FAFC !important;
    font-size: 50px;
    font-weight: 800;
    margin: 24px 0 7px 0;
    letter-spacing: 1.2px;
    text-shadow: 0 3px 14px rgba(45, 212, 191, 0.12);
}

.header-subtitle {
    color: #5EEAD4;
    font-size: 20px;
    font-weight: 600;
    margin: 0 0 12px 0;
    letter-spacing: 0.3px;
    line-height: 1.5;
}

.header-description {
    color: #CBD5E1;
    font-size: 14px;
    line-height: 1.9;
    max-width: 850px;
    margin: 12px 0 0 0;
    letter-spacing: 0.2px;
}

.header-footer {
    border-top: 1px solid #345267;
    margin-top: 22px;
    padding-top: 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 18px 28px;
    color: #94A3B8;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1px;
}

.header-footer span {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    transition: color 0.2s ease;
}

.header-footer span:hover {
    color: #5EEAD4;
}

/* ===== DASHBOARD SECTION HEADINGS ===== */

.section-heading {
    margin: 30px 0 24px 0;
    padding: 8px 0 17px 17px;
    border-left: 3px solid #2DD4BF;
    position: relative;
}

.section-heading::after {
    content: "";
    display: block;
    width: 65px;
    height: 2px;
    background: linear-gradient(90deg, #2DD4BF, transparent);
    margin-top: 13px;
}

.section-number {
    color: #5EEAD4;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
}

.section-heading h2 {
    color: #F8FAFC !important;
    font-size: 25px !important;
    margin: 0 0 7px 0;
}

.section-heading p {
    color: #94A3B8;
    font-size: 13px;
    margin: 0;
}
/* ===== DASHBOARD SUBSECTION HEADINGS ===== */

.subsection-heading {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 28px 0 17px 0;
    padding-bottom: 12px;
    border-bottom: 1px solid #263C57;
}

.subsection-heading span {
    color: #5EEAD4;
    background: rgba(45,212,191,0.10);
    border: 1px solid #24566A;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 10px;
    font-weight: 700;
}

.subsection-heading h3 {
    color: #F1F5F9 !important;
    font-size: 17px !important;
    margin: 0;
}
/* Active Sidebar Navigation */
body:has(#dataset-selection:target) section[data-testid="stSidebar"] a[href="#dataset-selection"],
body:has(#dataset-preview:target) section[data-testid="stSidebar"] a[href="#dataset-preview"],
body:has(#intrusion-detection:target) section[data-testid="stSidebar"] a[href="#intrusion-detection"],
body:has(#network-security-overview:target) section[data-testid="stSidebar"] a[href="#network-security-overview"],
body:has(#prediction-distribution:target) section[data-testid="stSidebar"] a[href="#prediction-distribution"],
body:has(#attack-severity-analysis:target) section[data-testid="stSidebar"] a[href="#attack-severity-analysis"],
body:has(#detection-results:target) section[data-testid="stSidebar"] a[href="#detection-results"],
body:has(#model-evaluation:target) section[data-testid="stSidebar"] a[href="#model-evaluation"],
body:has(#false-positive-negative:target) section[data-testid="stSidebar"] a[href="#false-positive-negative"],
body:has(#classification-errors:target) section[data-testid="stSidebar"] a[href="#classification-errors"],
body:has(#risk-analysis:target) section[data-testid="stSidebar"] a[href="#risk-analysis"],
body:has(#feature-importance:target) section[data-testid="stSidebar"] a[href="#feature-importance"],
body:has(#faultlens-summary:target) section[data-testid="stSidebar"] a[href="#faultlens-summary"],
body:has(#global-shap:target) section[data-testid="stSidebar"] a[href="#global-shap"],
body:has(#individual-traffic:target) section[data-testid="stSidebar"] a[href="#individual-traffic"],
body:has(#individual-shap:target) section[data-testid="stSidebar"] a[href="#individual-shap"] {
    background: linear-gradient(100deg, #164E63, #123047) !important;
    color: #5EEAD4 !important;
    border: 1px solid #2DD4BF !important;
    border-left: 4px solid #2DD4BF !important;
    box-shadow: 0 0 12px rgba(45, 212, 191, 0.15);
}
/* Sidebar Navigation Hover Effect */
section[data-testid="stSidebar"] a[href^="#"]:hover {
    background: linear-gradient(100deg, #193B52, #153047) !important;
    color: #5EEAD4 !important;
    border-color: #2DD4BF !important;
    border-left: 4px solid #5EEAD4 !important;
    box-shadow: 0 0 12px rgba(45, 212, 191, 0.12);
    transform: translateX(3px);
}

/* Smooth Navigation Transition */
section[data-testid="stSidebar"] a[href^="#"] {
    transition: all 0.2s ease-in-out;
}
/* Responsive FaultLens Header */
@media (max-width: 768px) {
    .main-header {
        padding: 24px 20px;
    }

    .main-header h1 {
        font-size: 36px;
    }

    .header-subtitle {
        font-size: 16px;
    }

    .header-description {
        font-size: 13px;
    }

    .header-footer {
        gap: 12px 18px;
    }
}
</style>
""")

# --------------------------------------------------
# LOAD FINAL FAULTLENS MODEL
# --------------------------------------------------

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

@st.cache_resource
def load_faultlens_model():

    model = joblib.load(MODEL_DIR / "faultlens_rf_model.pkl")
    imputer = joblib.load(MODEL_DIR / "faultlens_imputer.pkl")
    scaler = joblib.load(MODEL_DIR / "faultlens_scaler.pkl")
    feature_names = joblib.load(MODEL_DIR / "faultlens_feature_names.pkl")

    return model, imputer, scaler, feature_names


rf_model, imputer, scaler, feature_names = load_faultlens_model()


# --------------------------------------------------
# 3. PROJECT PATHS AND MODEL LOADING
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "faultlens_independent_rf_threshold025.pkl"
)

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = OUTPUT_DIR / "faultlens_detection_results.csv"
INCORRECT_PATH = OUTPUT_DIR / "incorrect_predictions.csv"

# Increased from 50 to reduce the number of batches.
BATCH_SIZE = 500


@st.cache_resource
def load_model():

    artifact = joblib.load(MODEL_PATH)

    loaded_model = artifact["model"]

    threshold = float(
        artifact.get("threshold", 0.25)
    )

    feature_columns = list(
        artifact["feature_columns"]
    )

    return loaded_model, threshold, feature_columns


try:

    model, ATTACK_THRESHOLD, FEATURE_COLUMNS = load_model()

    MODEL_LOADED = True
    MODEL_ERROR = None

except Exception as e:

    MODEL_LOADED = False
    MODEL_ERROR = str(e)

if not MODEL_LOADED:
    st.error(f"Model loading failed: {MODEL_ERROR}")
    st.stop()


# --------------------------------------------------
# 4. HELPER FUNCTIONS
# --------------------------------------------------

def normalize_column_name(name):

    return (
        str(name)
        .replace("\ufeff", "")
        .strip()
        .lower()
        .replace(" ", "")
    )


def clean_column_names(dataframe):

    dataframe.columns = [
        str(col).replace("\ufeff", "").strip()
        for col in dataframe.columns
    ]

    return dataframe


def read_csv_batches(file_path, batch_size=500):
    """
    Read CSV in small batches using Python's CSV reader.

    Duplicate headers are renamed using Pandas-style
    suffixes: Feature, Feature.1, Feature.2, etc.
    """

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        csv_reader = csv.reader(file)

        try:
            original_headers = next(csv_reader)

        except StopIteration:
            raise ValueError("The CSV file is empty.")

        original_headers = [
            str(col).strip().replace("\ufeff", "")
            for col in original_headers
        ]

        if not original_headers:
            raise ValueError("CSV column headers are missing.")

        # Identify original duplicate headers.
        original_counts = Counter(original_headers)

        duplicate_headers = [
            name
            for name, count in original_counts.items()
            if count > 1
        ]

        if duplicate_headers:
            print(
                "Duplicate CSV headers:",
                duplicate_headers
            )

        # Rename duplicate headers.
        headers = []
        used_names = set()
        header_counts = Counter()

        for header in original_headers:

            count = header_counts[header]

            if count == 0:
                candidate = header

            else:
                candidate = f"{header}.{count}"

            # Avoid collisions with existing names.
            while candidate in used_names:

                count += 1
                candidate = f"{header}.{count}"

            headers.append(candidate)
            used_names.add(candidate)

            header_counts[header] = count + 1

        print("Total CSV columns:", len(headers))

        print(
            "Fwd Header Length columns:",
            [
                (i, name)
                for i, name in enumerate(headers)
                if "Fwd Header Length" in name
            ]
        )

        rows = []
        row_number = 1

        for row in csv_reader:

            row_number += 1

            # Skip empty rows.
            if not row or all(
                str(value).strip() == ""
                for value in row
            ):
                continue

            if len(row) != len(headers):

                raise ValueError(
                    f"CSV structure problem at row {row_number}. "
                    f"Expected {len(headers)} columns, "
                    f"but found {len(row)}."
                )

            rows.append(row)

            if len(rows) >= batch_size:

                batch = pd.DataFrame(
                    rows,
                    columns=headers
                )

                yield batch

                rows = []
                del batch

        # Process final incomplete batch.
        if rows:

            batch = pd.DataFrame(
                rows,
                columns=headers
            )

            yield batch


def match_model_features(feature_dataframe, required_features):
    """
    Match CSV columns to model features.

    Stops if a feature is missing or if multiple CSV
    columns match the same normalized model feature.
    """

    csv_column_map = defaultdict(list)

    for column in feature_dataframe.columns:

        normalized = normalize_column_name(column)

        csv_column_map[normalized].append(column)

    matched_columns = []
    missing_features = []
    ambiguous_features = []

    for feature in required_features:

        normalized_feature = normalize_column_name(feature)

        candidates = csv_column_map.get(
            normalized_feature,
            []
        )

        if len(candidates) == 0:

            missing_features.append(feature)

        elif len(candidates) > 1:

            ambiguous_features.append(
                f"{feature}: {candidates}"
            )

        else:

            matched_columns.append(candidates[0])

    if missing_features:

        raise ValueError(
            "Missing model features: "
            + ", ".join(missing_features[:20])
        )

    if ambiguous_features:

        raise ValueError(
            "Ambiguous CSV feature mapping. "
            "More than one CSV column matches a model feature: "
            + "; ".join(ambiguous_features[:10])
        )

    if len(matched_columns) != len(required_features):

        raise ValueError(
            "The matched feature count does not match "
            "the trained model feature count."
        )

    X = feature_dataframe[
        matched_columns
    ].copy()

    # Restore exact training feature names and order.
    X.columns = required_features

    return X


def get_prediction_outputs(X):

    probabilities = rf_model.predict_proba(X.to_numpy())

    classes = list(rf_model.classes_)

    benign_index = None

    for i, class_name in enumerate(classes):

        if str(class_name).strip().upper() == "BENIGN":

            benign_index = i
            break

    if benign_index is None:

        raise ValueError(
            "The trained model does not contain a BENIGN class."
        )

    attack_indices = [
        i
        for i in range(len(classes))
        if i != benign_index
    ]

    if not attack_indices:

        raise ValueError(
            "No attack classes found in the model."
        )

    attack_probabilities = probabilities[
        :,
        attack_indices
    ]

    max_attack_probability = np.max(
        attack_probabilities,
        axis=1
    )

    best_attack_position = np.argmax(
        attack_probabilities,
        axis=1
    )

    best_attack_indices = np.array(
        attack_indices
    )[best_attack_position]

    attack_labels = np.array(
        classes,
        dtype=object
    )[best_attack_indices]

    detected = (
        max_attack_probability >= ATTACK_THRESHOLD
    )

    predictions = np.where(
        detected,
        attack_labels,
        "BENIGN"
    )

    prediction_confidence = (
        np.max(probabilities, axis=1) * 100
    )

    risk_score = np.where(
        detected,
        max_attack_probability * 100,
        0.0
    )

    severity = np.select(
        [
            risk_score >= 90,
            risk_score >= 70,
            risk_score >= 50,
            risk_score >= 25
        ],
        [
            "CRITICAL",
            "HIGH",
            "MEDIUM",
            "LOW"
        ],
        default="BENIGN"
    )

    return (
        predictions,
        prediction_confidence,
        risk_score,
        severity,
        detected
    )


def calculate_evaluation(confusion_counts):

    labels = sorted({
        label
        for pair in confusion_counts
        for label in pair
    })

    if not labels:
        return None

    label_index = {
        label: index
        for index, label in enumerate(labels)
    }

    cm = np.zeros(
        (len(labels), len(labels)),
        dtype=np.int64
    )

    for (actual, predicted), count in confusion_counts.items():

        cm[
            label_index[actual],
            label_index[predicted]
        ] += count

    total = int(cm.sum())

    correct = int(np.trace(cm))

    accuracy = correct / total if total else 0

    row_totals = cm.sum(axis=1)
    column_totals = cm.sum(axis=0)

    true_positives = np.diag(cm)

    report_rows = []

    weighted_precision = 0.0
    weighted_recall = 0.0
    weighted_f1 = 0.0

    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0

    for i, label in enumerate(labels):

        tp = int(true_positives[i])

        support = int(row_totals[i])

        predicted_count = int(column_totals[i])

        precision = (
            tp / predicted_count
            if predicted_count > 0
            else 0
        )

        recall = (
            tp / support
            if support > 0
            else 0
        )

        f1 = (
            2 * precision * recall /
            (precision + recall)
            if precision + recall > 0
            else 0
        )

        weight = support / total if total else 0

        weighted_precision += precision * weight
        weighted_recall += recall * weight
        weighted_f1 += f1 * weight

        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1

        report_rows.append({
            "Class": label,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "Support": support
        })

    number_of_classes = len(labels)

    macro_precision /= number_of_classes
    macro_recall /= number_of_classes
    macro_f1 /= number_of_classes

    report_rows.append({
        "Class": "macro avg",
        "Precision": macro_precision,
        "Recall": macro_recall,
        "F1-score": macro_f1,
        "Support": total
    })

    report_rows.append({
        "Class": "weighted avg",
        "Precision": weighted_precision,
        "Recall": weighted_recall,
        "F1-score": weighted_f1,
        "Support": total
    })

    return {
        "labels": labels,
        "confusion_matrix": cm,
        "accuracy": accuracy,
        "precision": weighted_precision,
        "recall": weighted_recall,
        "f1": weighted_f1,
        "report": pd.DataFrame(report_rows)
    }



# --------------------------------------------------
# 5. PROFESSIONAL FAULTLENS HEADER
# --------------------------------------------------
st.html("""
<div class="main-header">

    <div class="header-top">
        <span class="header-tag">
            AI • MACHINE LEARNING • CYBERSECURITY
        </span>

        <span class="header-status">
            <span class="status-dot"></span>
            OFFLINE ANALYSIS MODE
        </span>
    </div>
    <div style="padding: 18px 0 8px 0;">
        <h1 style="
            font-size: 46px;
            font-weight: 800;
            letter-spacing: -1.5px;
            margin: 0;
        ">
            🛡️ FaultLens
        </h1>
        <p style="
            color: #CBD5E1;
            font-size: 19px;
            font-weight: 600;
            margin: 8px 0 14px 0;
        ">
            AI-Powered Network Intrusion Detection System
        </p>
    </div>
    <div style="
        display: inline-block;
        padding: 8px 13px;
        border: 1px solid rgba(94, 234, 212, 0.25);
        border-radius: 8px;
        background: rgba(20, 184, 166, 0.07);
        color: #5EEAD4;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.3px;
        margin-bottom: 14px;
    ">
        CICIDS2017 DATASET  •  RANDOM FOREST  •  SHAP EXPLAINABILITY
    </div>
    <p class="header-description">
        Analyze network traffic, identify suspicious activities,
        classify potential attacks, evaluate detection performance,
        and interpret model predictions using Explainable AI (SHAP).
    </p>

    <div class="header-footer">
        <span>NETWORK TRAFFIC ANALYSIS</span>
        <span>ATTACK CLASSIFICATION</span>
        <span>MODEL EVALUATION</span>
        <span>EXPLAINABLE AI</span>
    </div>

</div>
""")

st.divider()



# --------------------------------------------------
# 6. PROFESSIONAL SIDEBAR
# --------------------------------------------------


st.sidebar.html("""
<div style="
    padding: 22px 12px;
    background: linear-gradient(135deg, #102B40, #0B1728);
    border: 1px solid #24566A;
    border-radius: 14px;
    text-align: center;
    box-shadow: 0 5px 18px rgba(0,0,0,0.20);
">
    <div style="font-size: 30px; margin-bottom: 5px;">
        🛡️
    </div>


    <div style="
        margin-top: 14px;
        padding: 6px;
        background: rgba(45,212,191,0.08);
        border-radius: 7px;
        color: #5EEAD4;
        font-size: 10px;
        letter-spacing: 1px;
    ">
        SECURITY ANALYTICS PLATFORM
    </div>
</div>
""")


st.sidebar.divider()

# SYSTEM STATUS
st.sidebar.markdown("### 🖥️ System Status")

if MODEL_LOADED:
    st.sidebar.html("""
    <div style="
        background: rgba(34,197,94,0.08);
        border: 1px solid #166534;
        border-radius: 8px;
        padding: 11px;
        color: #86EFAC;
        font-size: 12px;
        font-weight: 600;
    ">
        🟢 RANDOM FOREST MODEL LOADED
    </div>
    """)

else:
    st.sidebar.html("""
    <div style="
        background: rgba(239,68,68,0.08);
        border: 1px solid #7F1D1D;
        border-radius: 8px;
        padding: 11px;
        color: #FCA5A5;
        font-size: 12px;
        font-weight: 600;
    ">
        🔴 MODEL LOADING FAILED
    </div>
    """)

    st.sidebar.error(MODEL_ERROR)

# MODEL INFORMATION
st.sidebar.html("""
<div style="
    color: #5EEAD4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    padding: 5px 0 12px 0;
">
    ⚙️ MODEL INFORMATION
</div>
""")

st.sidebar.html("""
<div style="
    background: linear-gradient(135deg, #142A40, #102033);
    border: 1px solid #263D52;
    border-left: 3px solid #60A5FA;
    padding: 14px;
    border-radius: 10px;
    margin-bottom: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
">
    <p style="
        color:#94A3B8;
        font-size:10px;
        font-weight:700;
        letter-spacing:1px;
        margin:0;
    ">
        ALGORITHM
    </p>

    <p style="
        color:#F8FAFC;
        font-size:15px;
        font-weight:700;
        margin:7px 0 0 0;
    ">
        Random Forest Classifier
    </p>
</div>
""")

if MODEL_LOADED:
    st.sidebar.html(f"""
<div style="
    background: linear-gradient(135deg, #142A40, #102033);
    border: 1px solid #263D52;
    border-left: 3px solid #2DD4BF;
    padding: 14px;
    border-radius: 10px;
    margin-bottom: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
">
    <p style="
        color:#94A3B8;
        font-size:10px;
        font-weight:700;
        letter-spacing:1px;
        margin:0;
    ">
        ATTACK DETECTION THRESHOLD
    </p>

    <p style="
        color:#5EEAD4;
        font-size:25px;
        font-weight:800;
        margin:7px 0 0 0;
    ">
        {ATTACK_THRESHOLD * 100:.0f}%
    </p>

    <p style="
        color:#94A3B8;
        font-size:10px;
        margin:5px 0 0 0;
    ">
        Configured attack classification threshold
    </p>
</div>
""")

st.sidebar.divider()

# ANALYSIS MODULES
st.sidebar.html("""
<div style="
    display: flex;
    align-items: center;
    gap: 9px;
    color: #5EEAD4;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.2px;
    padding: 10px 0 13px 0;
    border-bottom: 1px solid #263D52;
    margin-bottom: 12px;
">
    <span style="font-size:15px;">📊</span>
    ANALYSIS MODULES
</div>
""")

navigation_modules = [
    ("01", "Dataset Selection", "dataset-selection"),
    ("02", "Dataset Preview", "dataset-preview"),
    ("03", "Intrusion Detection", "intrusion-detection"),
    ("04", "Network Security Overview", "network-security-overview"),
    ("05", "Prediction Distribution", "prediction-distribution"),
    ("06", "Attack Severity Analysis", "attack-severity-analysis"),
    ("07", "Detection Results", "detection-results"),
    ("08", "Model Evaluation", "model-evaluation"),
    ("09", "False Positive / False Negative", "false-positive-negative"),
    ("10", "Attack Classification Errors", "classification-errors"),
    ("11", "Risk Analysis", "risk-analysis"),
    ("12", "Global Feature Importance", "feature-importance"),
    ("13", "FaultLens Summary", "faultlens-summary"),
    ("14", "Global SHAP Explanation", "global-shap"),
    ("15", "Individual Traffic Analysis", "individual-traffic"),
    ("16", "Individual Record SHAP", "individual-shap")
]

for number, title, anchor in navigation_modules:
    st.sidebar.html(
        f"""
        <a href="#{anchor}" style="
            display:block;
            background:#122238;
            color:#DCE6F2;
            border:1px solid #263D52;
            border-left:3px solid #2DD4BF;
            border-radius:7px;
            padding:10px 12px;
            margin:6px 0;
            text-decoration:none;
            font-size:12px;
            font-weight:600;
        ">
            {number} &nbsp; {title}
        </a>
        """
    )


st.sidebar.divider()

# ANALYSIS MODE
st.sidebar.html("""
<div style="
    display: flex;
    align-items: center;
    gap: 9px;
    color: #5EEAD4;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.2px;
    padding: 10px 0 13px 0;
    border-bottom: 1px solid #263D52;
    margin-bottom: 12px;
">
    <span style="font-size:15px;">🔍</span>
    ANALYSIS MODE
</div>

<div style="
    background: linear-gradient(135deg, #142A40, #102033);
    border: 1px solid #263D52;
    border-left: 3px solid #60A5FA;
    border-radius: 9px;
    padding: 13px;
    margin-bottom: 10px;
">
    <p style="color:#F1F5F9; font-size:12px; font-weight:700; margin:0;">
        CSV-BASED ANALYSIS
    </p>
    <p style="color:#94A3B8; font-size:11px; margin:6px 0 0 0;">
        Network traffic dataset processing
    </p>
</div>

<div style="
    background: rgba(245,158,11,0.07);
    border: 1px solid #854D0E;
    border-left: 3px solid #FBBF24;
    border-radius: 9px;
    padding: 13px;
">
    <p style="color:#FCD34D; font-size:11px; font-weight:700; margin:0;">
        ⚠ OFFLINE MODE
    </p>
    <p style="color:#CBD5E1; font-size:11px; line-height:1.6; margin:6px 0 0 0;">
        Live network monitoring is not currently supported.
    </p>
</div>
""")

st.sidebar.html("""
<div style="
    text-align: center;
    padding: 20px 10px 12px 10px;
    margin-top: 16px;
    border-top: 1px solid #263D52;
">
    <div style="
        color: #5EEAD4;
        font-size: 15px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 7px;
    ">
        🛡️ FAULTLENS
    </div>

    <p style="
        color: #94A3B8;
        font-size: 10px;
        margin: 0;
        letter-spacing: 0.8px;
    ">
        AI & CYBERSECURITY PROJECT
    </p>

    <p style="
        color: #64748B;
        font-size: 9px;
        margin: 9px 0 0 0;
        letter-spacing: 0.5px;
    ">
        NETWORK SECURITY ANALYTICS
    </p>

    <div style="
        width: 35px;
        height: 2px;
        background: #2DD4BF;
        margin: 13px auto 0 auto;
        border-radius: 2px;
    "></div>
</div>
""")



# --------------------------------------------------
# 7. DATASET SELECTION
# --------------------------------------------------

st.html('<div id="dataset-selection"></div>')

st.html("""
<div class="section-heading">
    <div class="section-number">00 / DATA SOURCE</div>
    <h2>Dataset Selection</h2>
    <p>Select and verify the CICIDS2017 network traffic dataset before analysis.</p>
</div>
""")

DATASET_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "Tuesday-WorkingHours.pcap_ISCX.csv"
)

if not DATASET_PATH.exists():

    st.error(
        f"Dataset file not found: {DATASET_PATH}"
    )

    st.stop()


st.html("""
<div style="
    display:flex;
    align-items:center;
    gap:12px;
    background:rgba(34,197,94,0.08);
    border:1px solid #166534;
    border-left:4px solid #22C55E;
    border-radius:10px;
    padding:14px 17px;
    margin:15px 0;
">
    <span style="font-size:20px;">✓</span>
    <div>
        <p style="
            color:#86EFAC;
            font-size:12px;
            font-weight:700;
            margin:0;
        ">DATASET VERIFIED</p>
        <p style="
            color:#CBD5E1;
            font-size:12px;
            margin:4px 0 0 0;
        ">CICIDS2017 dataset successfully located.</p>
    </div>
</div>
""")

st.html(f"""
<div style="
    background:linear-gradient(135deg, #142A40, #102033);
    border:1px solid #263D52;
    border-left:3px solid #60A5FA;
    border-radius:10px;
    padding:15px 18px;
    margin:12px 0 18px 0;
">
    <p style="
        color:#94A3B8;
        font-size:10px;
        font-weight:700;
        letter-spacing:1px;
        margin:0 0 7px 0;
    ">SELECTED DATASET FILE</p>

    <p style="
        color:#F1F5F9;
        font-size:13px;
        font-weight:600;
        margin:0;
        word-break:break-word;
    ">📄 {DATASET_PATH.name}</p>
</div>
""")

if st.button(
    "🛡️  Load CICIDS2017 Dataset",
    width="stretch",
    type="primary",
    key="load_cicids2017_dataset"
):

    st.session_state["dataset_path"] = str(DATASET_PATH)

    st.session_state["detection_complete"] = False

    st.session_state.pop("shap_sample", None)


if "dataset_path" not in st.session_state:

    st.html("""
<div style="
    background:rgba(96,165,250,0.07);
    border:1px solid #294766;
    border-left:3px solid #60A5FA;
    border-radius:9px;
    padding:13px 16px;
    margin:12px 0;
">
    <p style="
        color:#93C5FD;
        font-size:11px;
        font-weight:700;
        letter-spacing:0.7px;
        margin:0 0 5px 0;
    ">ACTION REQUIRED</p>
    <p style="
        color:#CBD5E1;
        font-size:12px;
        margin:0;
        line-height:1.6;
    ">
        Select the Load CICIDS2017 Dataset button above to initialize
        the dataset and continue with network traffic analysis.
    </p>
</div>
""")

    st.stop()


dataset_path = Path(
    st.session_state["dataset_path"]
)

if not dataset_path.exists():

    st.html("""
    <div style="
        background:rgba(239,68,68,0.08);
        border:1px solid #7F1D1D;
        border-left:4px solid #EF4444;
        border-radius:10px;
        padding:15px 18px;
        margin:12px 0;
    ">
        <p style="
            color:#FCA5A5;
            font-size:12px;
            font-weight:700;
            margin:0 0 6px 0;
        ">⚠ DATASET PATH ERROR</p>

        <p style="
            color:#CBD5E1;
            font-size:12px;
            margin:0;
        ">
            The selected dataset file could not be found.
            Please verify the dataset location.
        </p>
    </div>
    """)

    st.stop()


# --------------------------------------------------
# 8. DATASET PREVIEW
# --------------------------------------------------
st.html(
    '<div id="dataset-preview"></div>'
)
st.html("""
<div class="section-heading">
    <div class="section-number">00 / DATA INSPECTION</div>
    <h2>Dataset Preview</h2>
    <p>Inspect the dataset structure, column names and target label before model analysis.</p>
</div>
""")

try:

    preview_df = pd.read_csv(
        dataset_path,
        nrows=5,
        engine="python",
        encoding="utf-8-sig"
    )

    preview_df = clean_column_names(preview_df)
    st.dataframe(
        preview_df,
        hide_index=True,
        width="stretch"
    )

    st.html("""
<div class="subsection-heading">
    <span>01</span>
    <h3>Dataset Column Information</h3>
</div>
""")

    st.write(preview_df.columns.tolist())

    label_columns = [
        col
        for col in preview_df.columns
        if col.lower() == "label"
    ]

    st.html("""
<div class="subsection-heading">
    <span>02</span>
    <h3>Target Label Verification</h3>
</div>
""")

    st.write(label_columns)

    st.html("""
<div class="subsection-heading">
    <span>03</span>
    <h3>Network Traffic Data Preview</h3>
</div>
""")

except Exception as e:
    st.error(f"Unable to read CSV preview: {e}")



# --------------------------------------------------
# 9. INTRUSION DETECTION
# --------------------------------------------------

st.html(
    '<div id="intrusion-detection"></div>'
)

st.html("""
<div class="section-heading">
    <div class="section-number">00 / THREAT DETECTION ENGINE</div>
    <h2>Intrusion Detection</h2>
    <p>Analyze network traffic using the trained Random Forest model to identify potential malicious activity.</p>
</div>
""")

st.html("""
<div class="subsection-heading">
    <span>01</span>
    <h3>Detection Engine Initialization</h3>
</div>
""")

if "detection_complete" not in st.session_state:
    st.session_state["detection_complete"] = False

st.html("""
<div class="subsection-heading">
    <span>02</span>
    <h3>Network Traffic Processing Status</h3>
</div>
""")

progress_bar = st.progress(0)

status_text = st.empty()


start_detection = st.button(
    "🛡️ Start Intrusion Detection",
    width="stretch",
    type="primary",
    key="start_intrusion_detection"
)

total_records = 0
total_attacks = 0
total_benign = 0

correct_predictions = 0
incorrect_predictions = 0

severity_counts = {
    "BENIGN": 0,
    "LOW": 0,
    "MEDIUM": 0,
    "HIGH": 0,
    "CRITICAL": 0
}

risk_score_sum = 0.0
detected_risk_count = 0

prediction_counts = Counter()

preview_results = []
preview_count = 0

shap_sample = pd.DataFrame(
    columns=FEATURE_COLUMNS
)

shap_class_counts = Counter()

confusion_counts = Counter()

results_written = False
incorrect_written = False

incorrect_count = 0

if start_detection:

    try:

        # Remove previous results.
        for old_file in [
            RESULTS_PATH,
            INCORRECT_PATH
        ]:

            if old_file.exists():
                old_file.unlink()

        # Process CSV in batches.
        for batch_number, chunk in enumerate(
            read_csv_batches(
                dataset_path,
                BATCH_SIZE
            ),
            start=1
        ):

            # --------------------------------------
            # 9.1 ACTUAL LABELS
            # --------------------------------------

            label_column = next(
                (
                    col
                    for col in chunk.columns
                    if col.lower() == "label"
                ),
                None
            )

            actual_labels = None

            if label_column is not None:
                actual_labels = (
                    chunk[label_column]
                    .astype(str)
                    .str.strip()
                    .to_numpy()
                )

            # --------------------------------------
            # 9.2 FEATURE SELECTION
            # --------------------------------------

            feature_chunk = chunk.drop(
                columns=[label_column]
                if label_column is not None
                else [],
                errors="ignore"
            )

            X = match_model_features(
                feature_chunk,
                FEATURE_COLUMNS
            )

            for column in FEATURE_COLUMNS:
                X[column] = pd.to_numeric(
                    X[column],
                    errors="coerce"
                )

            X.replace(
                [np.inf, -np.inf],
                np.nan,
                inplace=True
            )
            # --------------------------------------
            # 9.3 MODEL PREPROCESSING
            # --------------------------------------

            X_model = imputer.transform(X)

            X_model = scaler.transform(X_model)

            X_model = pd.DataFrame(
                X_model,
                columns=FEATURE_COLUMNS,
                index=X.index
            )

            # --------------------------------------
            # 9.4 MODEL PREDICTION
            # --------------------------------------

            (
                predictions,
                prediction_confidence,
                risk_score,
                severity,
                detected
            ) = get_prediction_outputs(X_model)

            print(
                f"Batch {batch_number}: "
                f"Input={len(X)}, "
                f"Predictions={len(predictions)}, "
                f"Confidence={len(prediction_confidence)}, "
                f"Risk={len(risk_score)}, "
                f"Severity={len(severity)}, "
                f"Detected={len(detected)}"
            )

            # --------------------------------------
            # 9.5 SAVE BALANCED SHAP SAMPLE
            # --------------------------------------

            prediction_classes = np.asarray(
                predictions
            ).astype(str)

            for class_name in np.unique(prediction_classes):

                remaining = 10 - shap_class_counts[class_name]

                if remaining > 0:

                    class_indices = np.where(
                        prediction_classes == class_name
                    )[0][:remaining]

                    if len(class_indices) > 0:

                        class_sample = X.iloc[class_indices].copy()

                        class_sample["_faultlens_predicted_class"] = class_name

                        shap_sample = pd.concat(
                            [shap_sample, class_sample],
                            ignore_index=True
                        )

                        shap_class_counts[class_name] += len(
                            class_indices
                        )

            # --------------------------------------
            # 9.6 BATCH COUNTS
            # --------------------------------------

            batch_total = len(X)
            batch_attacks = int(detected.sum())
            batch_benign = batch_total - batch_attacks

            total_records += batch_total
            total_attacks += batch_attacks
            total_benign += batch_benign

            # --------------------------------------
            # 9.7 PREDICTION COUNTS
            # --------------------------------------

            prediction_counts.update(
                str(value)
                for value in predictions
            )

            # --------------------------------------
            # 9.8 SEVERITY COUNTS
            # --------------------------------------

            for level in severity_counts:

                severity_counts[level] += int(
                    np.count_nonzero(
                        severity == level
                    )
                )

            # --------------------------------------
            # 9.9 RISK SCORE
            # --------------------------------------

            risk_score_sum += float(
                risk_score[detected].sum()
            )

            detected_risk_count += batch_attacks

            # --------------------------------------
            # 9.10 BUILD RESULT DATAFRAME
            # --------------------------------------

            result_chunk = chunk.copy()

            result_chunk["Predicted Label"] = predictions

            result_chunk["Prediction Confidence"] = np.round(
                prediction_confidence,
                2
            )

            result_chunk["Risk Score"] = np.round(
                risk_score,
                2
            )

            result_chunk["Severity"] = severity

            
            remaining_preview = 100 - preview_count

            if remaining_preview > 0:

                attack_preview = result_chunk[
                    result_chunk["Predicted Label"] != "BENIGN"
                ]

                preview_part = attack_preview.head(
                    remaining_preview
                ).copy()

                if not preview_part.empty:

                    preview_results.append(preview_part)

                    preview_count += len(preview_part)


            # --------------------------------------
            # 9.11 SAVE RESULTS
            # --------------------------------------

            result_chunk.to_csv(
                RESULTS_PATH,
                mode="a" if results_written else "w",
                header=not results_written,
                index=False
            )

            results_written = True

            # --------------------------------------
            # 9.12 EVALUATION COUNTS
            # --------------------------------------

            if actual_labels is not None:

                predictions_text = np.asarray(
                    predictions,
                    dtype=str
                )

                matches = (
                    actual_labels == predictions_text
                )

                correct_predictions += int(
                    matches.sum()
                )

                incorrect_predictions += int(
                    (~matches).sum()
                )

                batch_pairs = Counter(
                    zip(
                        actual_labels.tolist(),
                        predictions_text.tolist()
                    )
                )

                confusion_counts.update(batch_pairs)

                if np.any(~matches):

                    incorrect_batch = result_chunk.loc[
                        ~matches
                    ]

                    incorrect_batch.to_csv(
                        INCORRECT_PATH,
                        mode="a" if incorrect_written else "w",
                        header=not incorrect_written,
                        index=False
                    )

                    incorrect_written = True

                    incorrect_count += len(
                        incorrect_batch
                    )

            # --------------------------------------
            # 9.13 PROGRESS AND STATUS
            # --------------------------------------

            status_text.text(
                f"Processed {total_records:,} records "
                f"| Batch {batch_number:,}"
            )

            # --------------------------------------
            # 9.14 RELEASE MEMORY
            # --------------------------------------

            del (
                chunk,
                feature_chunk,
                X,
                result_chunk,
                predictions,
                prediction_confidence,
                risk_score,
                severity,
                detected
            )

            if actual_labels is not None:
                del actual_labels

            if batch_number % 10 == 0:
                gc.collect()

        # ------------------------------------------
        # 9.15 CHECK OUTPUT
        # ------------------------------------------

        if not results_written:
            raise ValueError(
                "No records were processed."
            )

        # ------------------------------------------
        # 9.16 EMPTY INCORRECT PREDICTIONS FILE
        # ------------------------------------------

        if not incorrect_written:

            empty_df = pd.read_csv(
                RESULTS_PATH,
                nrows=0
            )

            empty_df.to_csv(
                INCORRECT_PATH,
                index=False
            )

            del empty_df

        # ------------------------------------------
        # 9.17 AVERAGE RISK SCORE
        # ------------------------------------------

        average_attack_risk = (
            risk_score_sum / detected_risk_count
            if detected_risk_count > 0
            else 0
        )

        # ------------------------------------------
        # 9.18 RESULTS PREVIEW
        # ------------------------------------------

        
        preview_results_df = (
            pd.concat(
                preview_results,
                ignore_index=True
            )
            if preview_results
            else pd.DataFrame()
        )

        # Keep only the first 100 detected attack records
        if not preview_results_df.empty:
            preview_results_df = preview_results_df[
                preview_results_df["Predicted Label"] != "BENIGN"
            ].head(100)


        # ------------------------------------------
        # 9.19 EVALUATION
        # ------------------------------------------

        evaluation_data = calculate_evaluation(
            confusion_counts
        )

        # ------------------------------------------
        # DISPLAY EVALUATION CONFUSION COUNTS
        # ------------------------------------------

        st.html("""
<div class="subsection-heading">
    <span>03</span>
    <h3>Evaluation Confusion Counts</h3>
</div>
""")

        confusion_display = [
            {
                "Actual Class": actual,
                "Predicted Class": predicted,
                "Count": count
            }
            for (actual, predicted), count
            in confusion_counts.items()
        ]

        if confusion_display:

            st.dataframe(
                pd.DataFrame(confusion_display),
                hide_index=True,
                width="stretch"
            )

        else:
            st.info(
                "Actual labels are not available for evaluation."
            )

        # ------------------------------------------
        # 9.20 SAVE SESSION STATE
        # ------------------------------------------

        st.session_state["preview_results"] = (
            preview_results_df
        )

        st.session_state["severity_counts"] = (
            severity_counts
        )

        st.session_state["prediction_counts"] = (
            dict(prediction_counts)
        )

        st.session_state["total_records"] = total_records
        st.session_state["total_attacks"] = total_attacks
        st.session_state["total_benign"] = total_benign

        st.session_state["average_attack_risk"] = (
            average_attack_risk
        )

        st.session_state["correct_predictions"] = (
            correct_predictions
        )

        st.session_state["incorrect_predictions"] = (
            incorrect_predictions
        )

        st.session_state["incorrect_count"] = (
            incorrect_count
        )

        st.session_state["has_labels"] = (
            bool(confusion_counts)
        )

        st.session_state["evaluation_data"] = (
            evaluation_data
        )

        st.session_state["shap_sample"] = shap_sample
        st.session_state["shap_class_counts"] = dict(
        shap_class_counts
    )

        st.session_state["detection_complete"] = True

        progress_bar.progress(1.0)

        status_text.html(f"""
<div style="
    background:rgba(34,197,94,0.08);
    border:1px solid #166534;
    border-left:4px solid #22C55E;
    border-radius:10px;
    padding:15px 18px;
    margin-top:12px;
">
    <p style="
        color:#86EFAC;
        font-size:12px;
        font-weight:700;
        margin:0 0 6px 0;
    ">✓ INTRUSION DETECTION COMPLETED</p>

    <p style="
        color:#CBD5E1;
        font-size:13px;
        margin:0;
    ">
        Successfully processed {total_records:,} network traffic records.
    </p>
</div>
""")

    except Exception as e:

        st.session_state["detection_complete"] = False

        st.error(
            f"Detection failed: {str(e)}"
        )

        st.exception(e)

    finally:

        gc.collect()

# ----------------------------------------------
# 10. DISPLAY RESULTS
# ----------------------------------------------

if st.session_state.get("detection_complete", False):

    # ------------------------------------------
    # LOAD RESULTS FROM SESSION STATE
    # ------------------------------------------

    preview_results = st.session_state.get(
        "preview_results", pd.DataFrame()
    )

    severity_counts = st.session_state.get(
        "severity_counts", {}
    )

    prediction_counts = st.session_state.get(
        "prediction_counts", {}
    )

    total_records = st.session_state.get("total_records", 0)
    total_attacks = st.session_state.get("total_attacks", 0)
    total_benign = st.session_state.get("total_benign", 0)

    average_attack_risk = st.session_state.get(
        "average_attack_risk", 0.0
    )

   
    # ------------------------------------------
    # 4. DETECTION OVERVIEW
    # ------------------------------------------

    st.divider()
    st.html(
    '<div id="network-security-overview"></div>'
)
    st.html("""
<div class="section-heading">
    <div class="section-number">01 / SECURITY MONITORING</div>
    <h2>Network Security Overview</h2>
    <p>Monitor analyzed traffic, detected threats and benign network activity.</p>
</div>
""")

    predicted_attack_rate = (
        total_attacks / total_records * 100
        if total_records > 0 else 0
    )

    st.html("""
    <div class="subsection-heading">
        <span>01</span>
        <h3>Security Monitoring Summary</h3>
    </div>
    """)

   
    col1, col2, col3, col4 = st.columns(4)

    overview_cards = [
        ("TOTAL TRAFFIC RECORDS", total_records, "#60A5FA"),
        ("DETECTED ATTACKS", total_attacks, "#F87171"),
        ("BENIGN TRAFFIC", total_benign, "#22C55E"),
        ("ATTACK DETECTION RATE", f"{predicted_attack_rate:.2f}%", "#FBBF24")
    ]

    for col, (label, value, color) in zip(
        [col1, col2, col3, col4],
        overview_cards
    ):
        with col:
            display_value = (
                f"{value:,}" if isinstance(value, int) else value
            )

            st.html(f"""
            <div style="
                background: linear-gradient(145deg, #142A40, #0D1B2D);
                border: 1px solid #263D52;
                border-top: 3px solid {color};
                border-radius: 12px;
                padding: 20px 14px;
                min-height: 120px;
                box-shadow: 0 5px 18px rgba(0,0,0,0.20);
            ">
                <p style="
                    color: #94A3B8;
                    font-size: 11px;
                    font-weight: 700;
                    margin: 0;
                    letter-spacing: 0.5px;
                ">{label}</p>

                <h2 style="
                    color: {color};
                    font-size: 27px;
                    font-weight: 800;
                    margin: 12px 0 0 0;
                ">{display_value}</h2>
            </div>
            """)


    st.caption(
        "Results are based on the selected dataset and configured "
        "detection threshold. The detection rate is not a measure "
        "of model accuracy."
    )

    
    # ------------------------------------------
    # 5. PREDICTION DISTRIBUTION
    # ------------------------------------------

    st.divider()
    st.html(
    '<div id="prediction-distribution"></div>'
)
    st.html("""
    <div class="section-heading">
        <div class="section-number">02 / TRAFFIC INTELLIGENCE</div>
        <h2>Prediction Distribution</h2>
        <p>Analyze how network traffic records are classified across predicted attack categories.</p>
    </div>
    """)
    prediction_series = pd.Series(
        prediction_counts,
        dtype="int64"
    ).sort_values(ascending=False)

    # Professional cybersecurity chart colors
    chart_colors = [
        "#2DD4BF",
        "#F87171",
        "#FBBF24",
        "#60A5FA",
        "#A78BFA",
        "#FB923C",
        "#4ADE80",
        "#E879F9"
    ]

    class_colors = {
        label: chart_colors[i % len(chart_colors)]
        for i, label in enumerate(prediction_series.index)
    }

    total_predictions = int(prediction_series.sum())
    if total_predictions != total_records:
        st.warning(
            f"Record count mismatch: "
            f"{total_predictions:,} predictions vs "
            f"{total_records:,} processed records."
        )

    if not prediction_series.empty:

        st.html("""
        <div class="subsection-heading">
            <span>01</span>
            <h3>Classified Traffic Breakdown</h3>
        </div>
        """)

        col1, col2 = st.columns(2)

        with col1:

            st.html("""
            <div class="subsection-heading">
                <span>02</span>
                <h3>Attack Classification Count</h3>
            </div>
            """)

            fig, ax = plt.subplots(figsize=(8, 5.5), dpi=120)

            fig.patch.set_facecolor("#101D30")
            ax.set_facecolor("#101D30")

            prediction_series.plot(
                kind="bar",
                ax=ax,
                edgecolor="#0B1728",
                linewidth=1,
                color=[
                    class_colors[label]
                    for label in prediction_series.index
                ],
                width=0.65
            )

            ax.set_title(
                "Records by Predicted Class",
                fontsize=14,
                fontweight="bold",
                color="#F8FAFC",
                pad=18
            )

            ax.set_xlabel(
                "Predicted Class",
                color="#CBD5E1",
                fontsize=10
            )

            ax.set_ylabel(
                "Number of Records",
                color="#CBD5E1",
                fontsize=10
            )

            ax.tick_params(
                axis="x",
                colors="#CBD5E1",
                rotation=30,
                labelsize=9
            )

            ax.tick_params(
                axis="y",
                colors="#CBD5E1",
                labelsize=9
            )

            ax.grid(
                axis="y",
                linestyle=":",
                linewidth=0.8,
                color="#94A3B8",
                alpha=0.22
            )

            ax.set_axisbelow(True)

            for spine in ax.spines.values():
                spine.set_color("#345267")

            for container in ax.containers:
                ax.bar_label(
                    container,
                    fmt="%.0f",
                    padding=4,
                    color="#F8FAFC",
                    fontsize=9,
                    fontweight="bold"
                )

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col2:

            st.html("""
                <div class="subsection-heading">
                    <span>03</span>
                    <h3>Traffic Classification Percentage</h3>
                </div>
                """)

            fig, ax = plt.subplots(figsize=(7, 5.5), dpi=120)

            fig.patch.set_facecolor("#101D30")
            ax.set_facecolor("#101D30")

            prediction_series.plot(
                kind="pie",
                autopct="%1.1f%%",
                colors=[
                    class_colors[label]
                    for label in prediction_series.index
                ],
                startangle=90,
                ax=ax,
                wedgeprops={
                    "edgecolor": "#101D30",
                    "linewidth": 2
                },
                textprops={
                    "color": "#F8FAFC",
                    "fontsize": 9,
                    "fontweight": "bold"
                }
            )

            ax.set_title(
                "Traffic Distribution",
                fontsize=14,
                fontweight="bold",
                color="#F8FAFC",
                pad=18
            )

            ax.set_ylabel("")

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.html(f"""
            <div style="
                background: linear-gradient(145deg, #142A40, #0D1B2D);
                border: 1px solid #263D52;
                border-left: 3px solid #2DD4BF;
                border-radius: 12px;
                padding: 17px 20px;
                margin-top: 15px;
                box-shadow: 0 5px 18px rgba(0,0,0,0.20);
            ">
                <p style="
                    color:#94A3B8;
                    font-size:11px;
                    font-weight:700;
                    letter-spacing:0.7px;
                    margin:0;
                ">
                    TOTAL CLASSIFIED RECORDS
                </p>
                <h2 style="
                    color:#5EEAD4;
                    font-size:27px;
                    font-weight:800;
                    margin:7px 0 0 0;
                ">
                    {total_predictions:,}
                </h2>
                <p style="
                    color:#94A3B8;
                    font-size:11px;
                    margin:5px 0 0 0;
                ">
                    Network traffic records classified by the model
                </p>
            </div>
            """)

    else:
        st.html(f"""
    <div style="
        background:rgba(251,191,36,0.07);
        border:1px solid #854D0E;
        border-left:4px solid #FBBF24;
        border-radius:10px;
        padding:16px 18px;
        margin:15px 0;
    ">
        <p style="
            color:#FCD34D;
            font-size:12px;
            font-weight:700;
            margin:0 0 6px 0;
        ">⚠ PREDICTION DATA UNAVAILABLE</p>

        <p style="
            color:#CBD5E1;
            font-size:12px;
            margin:0;
        ">
            No prediction records are available to generate
            the traffic distribution charts. Run intrusion
            detection first.
        </p>
    </div>
    """)

    
    # ------------------------------------------
    # 6. ATTACK SEVERITY ANALYSIS
    # ------------------------------------------

    st.divider()
    st.html(
    '<div id="attack-severity-analysis"></div>'
)
    st.html("""
    <div class="section-heading">
        <div class="section-number">03 / THREAT ASSESSMENT</div>
        <h2>Attack Severity Analysis</h2>
        <p>Examine the distribution of detected attacks across different severity levels.</p>
    </div>
    """)

    st.html("""
    <div style="
        background: linear-gradient(145deg, #172A40, #102033);
        border: 1px solid #594A2B;
        border-left: 4px solid #FBBF24;
        padding: 16px 19px;
        border-radius: 10px;
        margin: 12px 0 22px 0;
        box-shadow: 0 4px 14px rgba(0,0,0,0.15);
    ">
        <p style="
            color:#FBBF24;
            font-size:11px;
            font-weight:700;
            letter-spacing:0.8px;
            margin:0 0 7px 0;
        ">
            <span>⚠</span> SEVERITY CLASSIFICATION NOTE
        </p>
        <p style="
            color:#CBD5E1;
            font-size:13px;
            line-height:1.7;
            margin:0;
        ">
            Severity levels are assigned using the model's maximum
            predicted attack-class probability. The LOW, MEDIUM,
            HIGH and CRITICAL categories use project-defined
            confidence thresholds and do not represent verified
            real-world attack impact.
        </p>
    </div>
    """)

    low_count = severity_counts.get("LOW", 0)
    medium_count = severity_counts.get("MEDIUM", 0)
    high_count = severity_counts.get("HIGH", 0)
    critical_count = severity_counts.get("CRITICAL", 0)
    benign_count = severity_counts.get("BENIGN", 0)

    
    # SEVERITY KPI CARDS
    st.html("""
        <div class="subsection-heading">
            <span>00</span>
            <h3>Severity Level Summary</h3>
        </div>
        """)
    col1, col2, col3, col4 = st.columns(4)

    severity_cards = [
        ("LOW SEVERITY", low_count, "#22C55E"),
        ("MEDIUM SEVERITY", medium_count, "#EAB308"),
        ("HIGH SEVERITY", high_count, "#F97316"),
        ("CRITICAL SEVERITY", critical_count, "#EF4444")
    ]

    for col, (label, count, color) in zip(
        [col1, col2, col3, col4],
        severity_cards
    ):
        with col:
            st.html(f"""
            <div style="
                background: linear-gradient(145deg, #142A40, #0D1B2D);
                border: 1px solid #263D52;
                border-top: 3px solid {color};
                border-radius: 12px;
                padding: 20px 14px;
                min-height: 115px;
                box-shadow: 0 5px 18px rgba(0,0,0,0.20);
            ">
                <p style="
                    color: #94A3B8;
                    font-size: 11px;
                    font-weight: 700;
                    margin: 0;
                    letter-spacing: 0.7px;
                ">{label}</p>

                <h2 style="
                color: {color};
                font-size: 27px;
                font-weight: 800;
                margin: 12px 0 0 0;
            ">{count:,}</h2>

            <p style="
                color:#94A3B8;
                font-size:10px;
                margin:5px 0 0 0;
            ">
                Classified network records
            </p>
            </div>
            """)

    # SEVERITY DATAFRAME

    severity_df = pd.DataFrame({
        "Severity": [
            "BENIGN", "LOW", "MEDIUM", "HIGH", "CRITICAL"
        ],
        "Records": [
            benign_count,
            low_count,
            medium_count,
            high_count,
            critical_count
        ]
    })

    severity_total = int(severity_df["Records"].sum())
    if severity_total != total_records:
        st.warning(
            f"Severity count mismatch: {severity_total:,} "
            f"severity records vs {total_records:,} processed records."
        )

    if severity_total > 0:
        severity_df["Percentage"] = (
        severity_df["Records"] / severity_total * 100
    )
    else:
        severity_df["Percentage"] = 0.0

    st.html("""
<div class="subsection-heading">
    <span>01</span>
    <h3>Severity Distribution</h3>
</div>
""")

    st.caption(
        "Record counts and percentages across BENIGN, LOW, "
        "MEDIUM, HIGH and CRITICAL classifications."
    )

    severity_display = severity_df.style.format({
        "Records": "{:,.0f}",
        "Percentage": "{:.2f}%"
    }).set_properties(**{
        "background-color": "#142A40",
        "color": "#E2E8F0",
        "border-color": "#263D52",
        "text-align": "center"
    }).set_table_styles([
        {
            "selector": "th",
            "props": [
                ("background-color", "#1E3A52"),
                ("color", "#5EEAD4"),
                ("font-weight", "bold"),
                ("text-align", "center")
            ]
        },
        {
            "selector": "td",
            "props": [
                ("padding", "12px")
            ]
        }
    ])

    st.dataframe(
        severity_display,
        width="stretch",
        hide_index=True
    )
    # SEVERITY CHART

    st.html("""
<div class="subsection-heading">
    <span>02</span>
    <h3>Attack Severity Visualization</h3>
</div>
""")

    fig, ax = plt.subplots(figsize=(11, 5.5))

    fig.patch.set_facecolor("#101D30")
    ax.set_facecolor("#101D30")

    severity_colors = [
        "#64748B",
        "#22C55E",
        "#EAB308",
        "#F97316",
        "#EF4444"
    ]

    bars = ax.bar(
        severity_df["Severity"],
        severity_df["Records"],
        color=severity_colors,
        edgecolor="#101D30",
        linewidth=1,
        width=0.58
    )

    ax.set_title(
        "Attack Severity Distribution",
        fontsize=15,
        fontweight="bold",
        color="#F8FAFC",
        pad=18
    )

    ax.set_xlabel(
        "Severity Level",
        color="#CBD5E1"
    )

    ax.set_ylabel(
        "Number of Records",
        color="#CBD5E1"
    )
    ax.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, _: f"{int(x):,}")
)

    ax.tick_params(
        axis="both",
        colors="#CBD5E1"
    )

    ax.grid(
    axis="y",
    linestyle=":",
    linewidth=0.8,
    color="#64748B",
    alpha=0.30
    )
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color("#345267")

    for bar in bars:
        height = bar.get_height()

        ax.annotate(
            f"{int(height):,}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                height
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color="#F8FAFC",
            fontsize=9,
            fontweight="bold"
        )

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # RISK SUMMARY

    st.html("""
    <div class="subsection-heading">
        <span>03</span>
        <h3>Security Risk Intelligence</h3>
    </div>
    """)

    col1, col2 = st.columns(2)

    risk_summary_cards = [
    (
        "AVERAGE ATTACK RISK SCORE",
        f"{average_attack_risk:.2f}/100",
        "#FBBF24",
        "Average model-derived attack confidence"
    ),
    (
        "CRITICAL SEVERITY RECORDS",
        f"{critical_count:,}",
        "#EF4444",
        "Records classified in the critical band"
    )
]

    for col, (label, value, color, description) in zip(
    [col1, col2],
    risk_summary_cards
):
        with col:
            st.html(f"""
            <div style="
                background: linear-gradient(145deg, #142A40, #0D1B2D);
                border: 1px solid #263D52;
                border-top: 3px solid {color};
                border-radius: 12px;
                padding: 20px;
                min-height: 115px;
                box-shadow: 0 5px 18px rgba(0,0,0,0.20);
            ">
                <p style="
                    color: #94A3B8;
                    font-size: 11px;
                    font-weight: 700;
                    margin: 0;
                    letter-spacing: 0.7px;
                ">{label}</p>

                <h2 style="
                    color: {color};
                    font-size: 27px;
                    font-weight: 800;
                    margin: 12px 0 0 0;
                ">{value}</h2>
                <p style="
                    color:#94A3B8;
                    font-size:10px;
                    margin:5px 0 0 0;
                ">
                    {description}
                </p>
            </div>
            """)

    st.caption(
        "Risk scores represent model-derived confidence, "
        "not independently validated real-world attack severity."
    )

    # ------------------------------------------
    # 7. DETECTION RESULTS
    # ------------------------------------------

    st.divider()
    st.html(
    '<div id="detection-results"></div>'
)
    st.html("""
    <div class="section-heading">
        <div class="section-number">04 / DETECTION RESULTS</div>
        <h2>Network Traffic Detection Results</h2>
        <p>Review the outcomes of the network traffic analysis and model classifications.</p>
    </div>
    """)

    st.html("""
    <div class="subsection-heading">
        <span>00</span>
        <h3>Detection Report Overview</h3>
    </div>
    """)
    st.html("""
    <div class="subsection-heading">
        <span>01</span>
        <h3>Analyzed Network Traffic Records</h3>
    </div>
    """)

    if not preview_results.empty:

        st.html(f"""
        <div style="
            background: linear-gradient(145deg, #142A40, #0D1B2D);
            border: 1px solid #263D52;
            border-left: 3px solid #2DD4BF;
            border-radius: 12px;
            padding: 17px 20px;
            margin-bottom: 15px;
            box-shadow: 0 5px 18px rgba(0,0,0,0.20);
        ">
            <p style="
                color:#94A3B8;
                font-size:11px;
                font-weight:700;
                letter-spacing:0.7px;
                margin:0;
            ">
                RECORDS DISPLAYED IN PREVIEW
            </p>
            <h2 style="
                color:#5EEAD4;
                font-size:27px;
                font-weight:800;
                margin:7px 0 0 0;
            ">
                {len(preview_results):,}
            </h2>
        </div>
        """)

        detection_display = preview_results.style.set_properties(**{
            "background-color": "#142A40",
            "color": "#E2E8F0",
            "border-color": "#263D52",
            "text-align": "center"
        }).set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#1E3A52"),
                    ("color", "#5EEAD4"),
                    ("font-weight", "bold"),
                    ("text-align", "center"),
                    ("padding", "12px")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "10px")
                ]
            }
        ])

        st.dataframe(
            detection_display,
            width="stretch",
            hide_index=True,
            height=450
        )

    else:
        st.html("""
<div style="
    background: rgba(251,191,36,0.07);
    border: 1px solid rgba(251,191,36,0.30);
    border-left: 4px solid #FBBF24;
    border-radius: 10px;
    padding: 16px;
    color: #FDE68A;
    font-size: 13px;
">
    <strong>⚠ NO DETECTION RESULTS AVAILABLE</strong>
    <p style="color:#CBD5E1; margin:8px 0 0 0;">
        Run the intrusion detection process to generate network traffic results.
    </p>
</div>
""")

    # ------------------------------------------
    # 7.1 DOWNLOAD RESULTS
    # ------------------------------------------

    st.html("""
    <div class="subsection-heading">
        <span>02</span>
        <h3>Export Detection Reports</h3>
    </div>
    """)

    st.html("""
    <p style="
        color:#94A3B8;
        font-size:13px;
        line-height:1.7;
        margin-bottom:18px;
    ">
        Download the complete network traffic classification report
        or export misclassified records for further investigation
        and model performance review.
    </p>
    """)

    incorrect_count = st.session_state.get(
        "incorrect_count", 0
    )

    col1, col2 = st.columns(2)

    with col1:

        if RESULTS_PATH.exists():

            st.download_button(
                "📥  Download Complete Detection Report",
                data=RESULTS_PATH.read_bytes(),
                file_name="faultlens_detection_results.csv",
                mime="text/csv",
                width="stretch",
                key="complete_detection_results_download"
            )

        else:
            st.caption(
            "Complete detection report is currently unavailable. "
            "Run intrusion detection first."
        )

    with col2:

        if incorrect_count > 0 and INCORRECT_PATH.exists():

            st.download_button(
                "📥  Download Incorrect Predictions Report",
                data=INCORRECT_PATH.read_bytes(),
                file_name="incorrect_predictions.csv",
                mime="text/csv",
                width="stretch",
                key="incorrect_predictions_download"
            )

        else:

            st.caption(
            "No incorrect predictions are available for export."
        )

    st.caption(
        "Exported reports are generated from the current detection analysis."
    )


    
    # ------------------------------------------
    # 8. MODEL EVALUATION
    # ------------------------------------------

    st.divider()
    st.html(
    '<div id="model-evaluation"></div>'
)
    st.html("""
<div class="section-heading">
    <div class="section-number">05 / MODEL PERFORMANCE</div>
    <h2>Model Evaluation</h2>
    <p>Evaluate the intrusion detection model using classification metrics and a confusion matrix.</p>
</div>
""")

    if st.session_state.get("has_labels", False):

        evaluation = st.session_state["evaluation_data"]

        labels = evaluation["labels"]
        cm = evaluation["confusion_matrix"]

        accuracy = evaluation["accuracy"]
        precision = evaluation["precision"]
        recall = evaluation["recall"]
        f1 = evaluation["f1"]

        report_df = evaluation["report"]

        st.html("""
        <p style="color:#94A3B8; font-size:13px;">
            CLASSIFICATION PERFORMANCE METRICS
        </p>
        """)

                # PERFORMANCE KPI CARDS

        col1, col2, col3, col4 = st.columns(4)

        performance_cards = [
            ("ACCURACY", f"{accuracy * 100:.4f}%", "#2DD4BF"),
            ("PRECISION", f"{precision * 100:.4f}%", "#60A5FA"),
            ("RECALL", f"{recall * 100:.4f}%", "#FBBF24"),
            ("F1 SCORE", f"{f1 * 100:.4f}%", "#A78BFA")
        ]

        for col, (label, value, color) in zip(
            [col1, col2, col3, col4],
            performance_cards
        ):
            with col:
                st.html(f"""
                <div style="
                    background: linear-gradient(145deg, #142A40, #0D1B2D);
                    border: 1px solid #263D52;
                    border-top: 3px solid {color};
                    border-radius: 12px;
                    padding: 20px 14px;
                    min-height: 115px;
                    box-shadow: 0 5px 18px rgba(0,0,0,0.20);
                ">
                    <p style="
                        color: #94A3B8;
                        font-size: 11px;
                        font-weight: 700;
                        margin: 0;
                        letter-spacing: 0.7px;
                    ">{label}</p>

                    <h2 style="
                        color: {color};
                        font-size: 25px;
                        font-weight: 800;
                        margin: 12px 0 0 0;
                    ">{value}</h2>
                </div>
                """)

        # CONFUSION MATRIX

        st.html("""
        <div class="subsection-heading">
            <span>01</span>
            <h3>Confusion Matrix Analysis</h3>
        </div>
        """)

        fig, ax = plt.subplots(
            figsize=(max(7, len(labels) * 1.3), 6)
        )

        fig.patch.set_facecolor("#101D30")
        ax.set_facecolor("#101D30")

        image = ax.imshow(
            cm,
            interpolation="nearest",
            cmap="YlGnBu"
        )

        ax.set_title(
            "Actual vs Predicted Classification",
            fontsize=14,
            fontweight="bold",
            color="#F8FAFC",
            pad=18
        )

        ax.set_xlabel(
            "Predicted Label",
            color="#CBD5E1",
            fontsize=11
        )

        ax.set_ylabel(
            "Actual Label",
            color="#CBD5E1",
            fontsize=11
        )

        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))

        ax.set_xticklabels(
            labels,
            rotation=35,
            ha="right",
            color="#CBD5E1",
            fontsize=9
        )

        ax.set_yticklabels(
            labels,
            color="#CBD5E1",
            fontsize=9
        )

        threshold = cm.max() / 2 if cm.size else 0

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):

                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > threshold else "#0F172A",
                    fontsize=8,
                    fontweight="bold"
                )

        colorbar = fig.colorbar(image, ax=ax)
        colorbar.ax.yaxis.set_tick_params(color="#CBD5E1")
        plt.setp(
            colorbar.ax.yaxis.get_ticklabels(),
            color="#CBD5E1"
        )

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # CLASSIFICATION REPORT

        st.html("""
        <div class="subsection-heading">
            <span>02</span>
            <h3>Detailed Classification Performance</h3>
        </div>
        """)

        report_display = report_df.style.format(precision=4).set_properties(**{
            "background-color": "#142A40",
            "color": "#E2E8F0",
            "border-color": "#263D52",
            "text-align": "center"
        }).set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", "#1E3A52"),
                    ("color", "#5EEAD4"),
                    ("font-weight", "bold"),
                    ("text-align", "center"),
                    ("padding", "12px")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("padding", "10px")
                ]
            }
        ])

        st.dataframe(
            report_display,
            width="stretch",
            hide_index=True
        )

        st.html("""
        <div style="
            background:#10243A;
            border:1px solid #24566A;
            border-left:3px solid #60A5FA;
            border-radius:10px;
            padding:15px 18px;
            margin-top:16px;
        ">
            <p style="
                color:#60A5FA;
                font-size:11px;
                font-weight:700;
                letter-spacing:0.7px;
                margin:0 0 7px 0;
            ">
                EVALUATION METHODOLOGY
            </p>
            <p style="
                color:#CBD5E1;
                font-size:13px;
                line-height:1.7;
                margin:0;
            ">
                Evaluation metrics are calculated using the selected CSV
                dataset's available labels. These results are not from
                an independent holdout test set.
            </p>
        </div>
        """)

    else:

        st.warning("""
        The CSV does not contain a Label column.
        Actual accuracy, precision, recall, F1-score and
        confusion matrix cannot be calculated.
        """)

   
    # --------------------------------------------------
    # FALSE POSITIVE AND FALSE NEGATIVE ANALYSIS
    # --------------------------------------------------

    st.divider()
    st.html(
    '<div id="false-positive-negative"></div>'
)
    st.html("""
<div class="section-heading">
    <div class="section-number">06 / DETECTION ACCURACY</div>
    <h2>False Positive / False Negative Analysis</h2>
    <p>Examine correct and incorrect model predictions to understand detection reliability.</p>
</div>
""")

    st.html("""
<div class="subsection-heading">
    <span>00</span>
    <h3>Detection Accuracy Overview</h3>
</div>
""")

    if (
        st.session_state.get("detection_complete", False)
        and RESULTS_PATH.exists()
    ):

        try:
            fp_count = 0
            fn_count = 0
            tp_count = 0
            tn_count = 0

            fp_samples = []
            fn_samples = []

            with st.spinner("Analyzing prediction errors..."):

                for chunk in pd.read_csv(
                    RESULTS_PATH,
                    chunksize=50000,
                    usecols=lambda c: c.strip().lower() in [
                        "label",
                        "predicted label",
                        "risk score",
                        "severity"
                    ]
                ):

                    actual_col = next(
                        (c for c in chunk.columns
                        if c.strip().lower() == "label"),
                        None
                    )

                    predicted_col = next(
                        (c for c in chunk.columns
                        if c.strip().lower() == "predicted label"),
                        None
                    )

                    if actual_col is None or predicted_col is None:
                        raise ValueError(
                            "Actual or predicted label column is missing."
                        )

                    actual = (
                        chunk[actual_col]
                        .astype(str).str.strip().str.upper()
                    )

                    predicted = (
                        chunk[predicted_col]
                        .astype(str).str.strip().str.upper()
                    )

                    actual_attack = actual != "BENIGN"
                    predicted_attack = predicted != "BENIGN"

                    tp = actual_attack & predicted_attack
                    tn = (~actual_attack) & (~predicted_attack)
                    fp = (~actual_attack) & predicted_attack
                    fn = actual_attack & (~predicted_attack)

                    tp_count += int(tp.sum())
                    tn_count += int(tn.sum())
                    fp_count += int(fp.sum())
                    fn_count += int(fn.sum())

                    if fp.any() and len(fp_samples) < 10:
                        fp_samples.append(
                            chunk.loc[fp].head(10 - sum(
                                len(x) for x in fp_samples
                            )).copy()
                        )

                    if fn.any() and len(fn_samples) < 10:
                        fn_samples.append(
                            chunk.loc[fn].head(10 - sum(
                                len(x) for x in fn_samples
                            )).copy()
                        )

            total = tp_count + tn_count + fp_count + fn_count

            if total == 0:
                st.warning("No labeled records available for analysis.")

            else:

                # CONFUSION SUMMARY

                st.html("""
                <div class="subsection-heading">
                    <span>01</span>
                    <h3>Prediction Outcome Summary</h3>
                </div>
                """)

                c1, c2, c3, c4 = st.columns(4)

                error_summary_cards = [
                    ("TRUE POSITIVES", tp_count, "#22C55E"),
                    ("TRUE NEGATIVES", tn_count, "#60A5FA"),
                    ("FALSE POSITIVES", fp_count, "#F97316"),
                    ("FALSE NEGATIVES", fn_count, "#EF4444")
                ]

                for col, (label, count, color) in zip(
                    [c1, c2, c3, c4],
                    error_summary_cards
                ):
                    with col:
                        st.html(f"""
                        <div style="
                            background: linear-gradient(145deg, #142A40, #0D1B2D);
                            border: 1px solid #263D52;
                            border-top: 3px solid {color};
                            border-radius: 12px;
                            padding: 20px 14px;
                            min-height: 115px;
                            box-shadow: 0 5px 18px rgba(0,0,0,0.20);
                        ">
                            <p style="
                                color: #94A3B8;
                                font-size: 11px;
                                font-weight: 700;
                                margin: 0;
                                letter-spacing: 0.7px;
                            ">{label}</p>

                            <h2 style="
                                color: {color};
                                font-size: 27px;
                                font-weight: 800;
                                margin: 12px 0 0 0;
                            ">{count:,}</h2>
                        </div>
                        """)

                # ERROR RATE CALCULATION

                false_positive_rate = (
                    fp_count / (fp_count + tn_count) * 100
                    if (fp_count + tn_count) else 0
                )

                false_negative_rate = (
                    fn_count / (fn_count + tp_count) * 100
                    if (fn_count + tp_count) else 0
                )

                # ERROR RATE CARDS

                st.html("""
                <div class="subsection-heading">
                    <span>02</span>
                    <h3>False Detection Rate Analysis</h3>
                </div>
                """)

                c1, c2 = st.columns(2)

                error_rate_cards = [
                    ("FALSE POSITIVE RATE", f"{false_positive_rate:.4f}%", "#F97316"),
                    ("FALSE NEGATIVE RATE", f"{false_negative_rate:.4f}%", "#EF4444")
                ]

                for col, (label, value, color) in zip(
                    [c1, c2],
                    error_rate_cards
                ):
                    with col:
                        st.html(f"""
                        <div style="
                            background: linear-gradient(145deg, #142A40, #0D1B2D);
                            border: 1px solid #263D52;
                            border-top: 3px solid {color};
                            border-radius: 12px;
                            padding: 20px;
                            min-height: 115px;
                            box-shadow: 0 5px 18px rgba(0,0,0,0.20);
                        ">
                            <p style="
                                color: #94A3B8;
                                font-size: 11px;
                                font-weight: 700;
                                margin: 0;
                                letter-spacing: 0.7px;
                            ">{label}</p>

                            <h2 style="
                                color: {color};
                                font-size: 27px;
                                font-weight: 800;
                                margin: 12px 0 0 0;
                            ">{value}</h2>
                        </div>
                        """)

                # ERROR COMPARISON CHART

                st.html("""
                <div class="subsection-heading">
                    <span>03</span>
                    <h3>Error Comparison</h3>
                </div>
                """)

                fig, ax = plt.subplots(figsize=(10, 4.5))

                fig.patch.set_facecolor("#101D30")
                ax.set_facecolor("#101D30")

                error_names = [
                    "False Positives",
                    "False Negatives"
                ]

                error_values = [
                    fp_count,
                    fn_count
                ]

                bars = ax.bar(
                    error_names,
                    error_values,
                    color=["#F97316", "#EF4444"],
                    width=0.5
                )

                ax.set_title(
                    "Incorrect Classification Records",
                    color="#F8FAFC",
                    fontsize=14,
                    fontweight="bold",
                    pad=16
                )

                ax.set_ylabel(
                    "Number of Records",
                    color="#CBD5E1"
                )

                ax.tick_params(
                    axis="both",
                    colors="#CBD5E1"
                )
                ax.yaxis.set_major_formatter(
                    plt.FuncFormatter(lambda x, _: f"{int(x):,}")
                )

                ax.grid(
                    axis="y",
                    linestyle=":",
                    linewidth=0.8,
                    color="#64748B",
                    alpha=0.30
                )

                ax.set_axisbelow(True)

                for spine in ax.spines.values():
                    spine.set_color("#345267")

                for bar in bars:
                    height = bar.get_height()

                    ax.annotate(
                        f"{int(height):,}",
                        xy=(
                            bar.get_x() + bar.get_width() / 2,
                            height
                        ),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha="center",
                        color="#F8FAFC",
                        fontweight="bold"
                    )

                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                # FALSE POSITIVE RECORDS

                st.html("""
                <div class="subsection-heading">
                    <span>04</span>
                    <h3>Benign Traffic Misclassified as Attacks</h3>
                </div>
                """)

                st.caption(
                    "Actual BENIGN traffic incorrectly classified as an attack."
                )

                if fp_samples:
                    st.dataframe(
                        pd.concat(fp_samples, ignore_index=True),
                        width="stretch",
                        hide_index=True
                    )
                else:
                    st.success("No false positive records found.")

                # FALSE NEGATIVE RECORDS

                st.html("""
                <div class="subsection-heading">
                    <span>05</span>
                    <h3>Attacks Misclassified as Benign Traffic</h3>
                </div>
                """)

                st.caption(
                    "Actual attack traffic incorrectly classified as BENIGN."
                )

                if fn_samples:
                    st.dataframe(
                        pd.concat(fn_samples, ignore_index=True),
                        width="stretch",
                        hide_index=True
                    )
                else:
                    st.success("No false negative records found.")

        except Exception as e:
            st.error(f"Error analysis failed: {e}")
            st.exception(e)

    else:
        st.info(
            "Run Intrusion Detection first to analyze prediction errors."
        )


    
    # --------------------------------------------------
    # ATTACK CLASSIFICATION ERROR ANALYSIS
    # --------------------------------------------------

    st.divider()
    st.html(
    '<div id="classification-errors"></div>'
)
    st.html("""
<div class="section-heading">
    <div class="section-number">07 / CLASSIFICATION ANALYSIS</div>
    <h2>Attack Classification Errors</h2>
    <p>Identify cases where the model confuses attack categories or misses malicious network activity.</p>
</div>
""")

    st.html("""
<div class="subsection-heading">
    <span>00</span>
    <h3>Classification Analysis Overview</h3>
</div>
<p style="
    color:#94A3B8;
    font-size:13px;
    line-height:1.7;
    margin-bottom:18px;
">
    Analyze cases where FaultLens detects malicious traffic
    but predicts the wrong attack category, or misses an attack
    by classifying it as benign.
</p>
""")

    if (
        st.session_state.get("detection_complete", False)
        and RESULTS_PATH.exists()
    ):

        try:
            attack_type_errors = {}
            attack_type_samples = []
            actual_attack_total = 0
            exact_attack_matches = 0
            missed_attacks = 0

            with st.spinner("Analyzing attack classification errors..."):

                for chunk in pd.read_csv(
                    RESULTS_PATH,
                    chunksize=50000,
                    usecols=lambda c: c.strip().lower() in [
                        "label",
                        "predicted label",
                        "risk score",
                        "severity"
                    ]
                ):

                    actual_col = next(
                        (c for c in chunk.columns
                         if c.strip().lower() == "label"),
                        None
                    )

                    predicted_col = next(
                        (c for c in chunk.columns
                         if c.strip().lower() == "predicted label"),
                        None
                    )

                    if actual_col is None or predicted_col is None:
                        raise ValueError(
                            "Actual or predicted label column is missing."
                        )

                    actual = (
                        chunk[actual_col]
                        .astype(str).str.strip().str.upper()
                    )

                    predicted = (
                        chunk[predicted_col]
                        .astype(str).str.strip().str.upper()
                    )

                    actual_attack = actual != "BENIGN"

                    actual_attack_total += int(actual_attack.sum())

                    exact_match = actual_attack & (actual == predicted)

                    exact_attack_matches += int(exact_match.sum())

                    missed = actual_attack & (predicted == "BENIGN")

                    missed_attacks += int(missed.sum())

                    wrong_attack_type = (
                        actual_attack
                        & (predicted != "BENIGN")
                        & (actual != predicted)
                    )

                    if wrong_attack_type.any():

                        error_pairs = zip(
                            actual[wrong_attack_type],
                            predicted[wrong_attack_type]
                        )

                        for pair in error_pairs:
                            attack_type_errors[pair] = (
                                attack_type_errors.get(pair, 0) + 1
                            )

                        if sum(len(x) for x in attack_type_samples) < 10:

                            remaining = 10 - sum(
                                len(x) for x in attack_type_samples
                            )

                            attack_type_samples.append(
                                chunk.loc[wrong_attack_type].head(
                                    remaining
                                ).copy()
                            )

            attack_type_accuracy = (
                exact_attack_matches / actual_attack_total * 100
                if actual_attack_total else 0
            )

            wrong_attack_total = sum(attack_type_errors.values())

                       # Classification KPI Overview

            st.html("""
            <div class="subsection-heading">
                <span>01</span>
                <h3>Attack Classification Summary</h3>
            </div>
            """)

            c1, c2, c3, c4 = st.columns(4)

            classification_cards = [
                ("ACTUAL ATTACK RECORDS", actual_attack_total, "#60A5FA"),
                ("CORRECT CLASSIFICATIONS", exact_attack_matches, "#22C55E"),
                ("WRONG ATTACK TYPE", wrong_attack_total, "#F97316"),
                ("MISSED ATTACKS", missed_attacks, "#EF4444")
            ]

            for col, (label, count, color) in zip(
                [c1, c2, c3, c4],
                classification_cards
            ):
                with col:
                    st.html(f"""
                    <div style="
                        background: linear-gradient(145deg, #142A40, #0D1B2D);
                        border: 1px solid #263D52;
                        border-top: 3px solid {color};
                        border-radius: 12px;
                        padding: 20px 14px;
                        min-height: 115px;
                        box-shadow: 0 5px 18px rgba(0,0,0,0.20);
                    ">
                        <p style="
                            color: #94A3B8;
                            font-size: 11px;
                            font-weight: 700;
                            margin: 0;
                            letter-spacing: 0.7px;
                        ">{label}</p>

                        <h2 style="
                            color: {color};
                            font-size: 25px;
                            font-weight: 800;
                            margin: 12px 0 0 0;
                        ">{count:,}</h2>
                    </div>
                    """)

            st.divider()

            # Exact Classification Accuracy

            st.html("""
            <div class="subsection-heading">
                <span>02</span>
                <h3>Exact Attack Classification Accuracy</h3>
            </div>
            """)

            st.html(f"""
            <div style="
                background: linear-gradient(145deg, #142A40, #0D1B2D);
                border: 1px solid #263D52;
                border-top: 3px solid #2DD4BF;
                border-radius: 12px;
                padding: 20px;
                margin-bottom: 12px;
            ">
                <p style="
                    color: #94A3B8;
                    font-size: 11px;
                    font-weight: 700;
                    margin: 0;
                    letter-spacing: 0.7px;
                ">CLASSIFICATION ACCURACY</p>

                <h2 style="
                    color: #2DD4BF;
                    font-size: 30px;
                    font-weight: 800;
                    margin: 10px 0 0 0;
                ">{attack_type_accuracy:.4f}%</h2>
            </div>
            """)

            st.progress(
                min(max(attack_type_accuracy / 100, 0.0), 1.0)
            )

            st.caption(
                "Calculated as correctly classified attack records "
                "divided by all actual attack records. Missed attacks "
                "and incorrect attack categories are counted as incorrect."
            )

            # Attack Classification Error Chart
            if attack_type_errors:

                st.divider()
                st.html("""
                <div class="subsection-heading">
                    <span>03</span>
                    <h3>Most Common Attack Classification Errors</h3>
                </div>
                """)
                error_df = pd.DataFrame(
                    [
                        {
                            "Actual Attack": actual_name,
                            "Predicted Attack": predicted_name,
                            "Error Count": count
                        }
                        for (actual_name, predicted_name), count
                        in attack_type_errors.items()
                    ]
                )

                error_df = error_df.sort_values(
                    "Error Count",
                    ascending=False
                )

                chart_df = error_df.head(10).copy()

                chart_df["Error Pair"] = (
                    chart_df["Actual Attack"]
                    + " → "
                    + chart_df["Predicted Attack"]
                )

                fig, ax = plt.subplots(figsize=(11, 5))
                fig.patch.set_facecolor("#101D30")
                ax.set_facecolor("#101D30")

                bars = ax.barh(
                    chart_df["Error Pair"][::-1],
                    chart_df["Error Count"][::-1],
                    color="#F97316",
                    edgecolor="#263D52",
                    height=0.65
                )

                ax.set_title(
                    "Top 10 Attack Classification Errors",
                    color="white",
                    fontsize=14,
                    fontweight="bold",
                    pad=15
                )

                ax.set_xlabel(
                    "Number of Incorrect Predictions",
                    color="#D1D5DB"
                )

                ax.set_ylabel(
                    "Actual Attack → Predicted Attack",
                    color="#D1D5DB"
                )

                ax.tick_params(colors="#D1D5DB")

                for spine in ax.spines.values():
                    spine.set_color("#374151")

                ax.grid(
                    axis="x",
                    linestyle="--",
                    alpha=0.2,
                    color="white"
                )

                ax.set_axisbelow(True)

                for bar in bars:
                    ax.text(
                        bar.get_width(),
                        bar.get_y() + bar.get_height() / 2,
                        f" {int(bar.get_width()):,}",
                        va="center",
                        color="white",
                        fontsize=9
                    )

                plt.tight_layout()

                st.pyplot(fig)
                plt.close(fig)

                # Full Error Summary
                st.html("""
                <div class="subsection-heading">
                    <span>04</span>
                    <h3>Detailed Classification Error Records</h3>
                </div>
                """)

                error_display = error_df.style.set_properties(**{
                    "background-color": "#142A40",
                    "color": "#E2E8F0",
                    "border-color": "#263D52",
                    "text-align": "center"
                }).set_table_styles([
                    {
                        "selector": "th",
                        "props": [
                            ("background-color", "#1E3A52"),
                            ("color", "#5EEAD4"),
                            ("font-weight", "bold"),
                            ("text-align", "center"),
                            ("padding", "12px")
                        ]
                    },
                    {
                        "selector": "td",
                        "props": [
                            ("padding", "10px")
                        ]
                    }
                ])

                st.dataframe(
                    error_display,
                    width="stretch",
                    hide_index=True
                )

                # Incorrect Prediction Samples
                st.html("""
                <div class="subsection-heading">
                    <span>05</span>
                    <h3>Incorrect Attack Classification Samples</h3>
                </div>
                """)
                st.caption(
                    "Showing up to 10 sample records where malicious "
                    "traffic was assigned the wrong attack category."
                )

                if attack_type_samples:

                    sample_df = pd.concat(
                        attack_type_samples,
                        ignore_index=True
                    )

                    st.dataframe(
                        sample_df,
                        width="stretch",
                        hide_index=True
                    )

            else:

                st.success(
                    "No attack-to-attack classification errors found."
                )

            # Missed Attack Analysis
            st.divider()
            st.html("""
            <div class="subsection-heading">
                <span>06</span>
                <h3>Missed Attack Analysis</h3>
            </div>
            """)

            st.html(f"""
            <div style="
                background: linear-gradient(145deg, #142A40, #0D1B2D);
                border: 1px solid #263D52;
                border-top: 3px solid #EF4444;
                border-radius: 12px;
                padding: 20px;
                margin-bottom: 12px;
            ">
                <p style="
                    color: #94A3B8;
                    font-size: 11px;
                    font-weight: 700;
                    margin: 0;
                    letter-spacing: 0.7px;
                ">ATTACKS INCORRECTLY PREDICTED AS BENIGN</p>

                <h2 style="
                    color: #EF4444;
                    font-size: 27px;
                    font-weight: 800;
                    margin: 12px 0 0 0;
                ">{missed_attacks:,}</h2>
            </div>
            """)

            st.caption(
                "These are actual malicious records that FaultLens "
                "classified as BENIGN. They are different from "
                "attack-to-attack classification errors."
            )

        except Exception as e:

            st.error(
                f"Attack classification analysis failed: {e}"
            )

            st.exception(e)

    else:

        st.info(
            "Run Intrusion Detection first to analyze attack classifications."
        )


    # --------------------------------------------------
    # RISK ANALYSIS AND DETECTION INSIGHTS
    # --------------------------------------------------

    st.divider()
    st.html(
    '<div id="risk-analysis"></div>'
)
    st.html("""
<div class="section-heading">
    <div class="section-number">08 / SECURITY RISK INTELLIGENCE</div>
    <h2>Risk Analysis</h2>
    <p>Analyze detected threats using prediction confidence, attack categories and project-defined risk levels.</p>
</div>
""")
    st.html("""
<div class="subsection-heading">
    <span>00</span>
    <h3>Risk Intelligence Overview</h3>
</div>
<p style="
    color:#94A3B8;
    font-size:13px;
    line-height:1.7;
    margin-bottom:18px;
">
    Analyze detected network attacks using prediction confidence,
    severity levels and attack categories. Risk scores represent
    model confidence, not verified real-world impact.
</p>
""")

    if (
        st.session_state.get("detection_complete", False)
        and RESULTS_PATH.exists()
    ):

        try:
            severity_counts = {}
            attack_counts = {}

            risk_ranges = {
                "Low (25-49%)": 0,
                "Medium (50-69%)": 0,
                "High (70-89%)": 0,
                "Critical (90-100%)": 0
            }

            total_detected = 0
            total_risk_score = 0.0
            highest_risk = 0.0

            with st.spinner("Calculating risk insights..."):

                for chunk in pd.read_csv(
                    RESULTS_PATH,
                    chunksize=50000
                ):

                    # Find required columns
                    columns = {
                        c.strip().lower(): c
                        for c in chunk.columns
                    }

                    predicted_col = columns.get("predicted label")
                    risk_col = columns.get("risk score")
                    severity_col = columns.get("severity")

                    if predicted_col is None or risk_col is None:
                        raise ValueError(
                            "Predicted Label or Risk Score column is missing."
                        )

                    predicted = (
                        chunk[predicted_col]
                        .astype(str)
                        .str.strip()
                        .str.upper()
                    )

                    risk = pd.to_numeric(
                        chunk[risk_col],
                        errors="coerce"
                    ).fillna(0).clip(0, 100)

                    detected = predicted != "BENIGN"

                    total_detected += int(detected.sum())

                    if detected.any():

                        detected_risks = risk[detected]

                        total_risk_score += float(
                            detected_risks.sum()
                        )

                        highest_risk = max(
                            highest_risk,
                            float(detected_risks.max())
                        )

                        # Count attack categories
                        for attack, count in (
                            predicted[detected].value_counts().items()
                        ):
                            attack_counts[attack] = (
                                attack_counts.get(attack, 0) + int(count)
                            )

                        # Risk score distribution
                        risk_ranges["Low (25-49%)"] += int(
                            ((detected_risks >= 25) &
                            (detected_risks < 50)).sum()
                        )

                        risk_ranges["Medium (50-69%)"] += int(
                            ((detected_risks >= 50) &
                            (detected_risks < 70)).sum()
                        )

                        risk_ranges["High (70-89%)"] += int(
                            ((detected_risks >= 70) &
                            (detected_risks < 90)).sum()
                        )

                        risk_ranges["Critical (90-100%)"] += int(
                            (detected_risks >= 90).sum()
                        )

                        # Severity distribution
                        if severity_col is not None:
                            severity = (
                                chunk.loc[detected, severity_col]
                                .astype(str)
                                .str.strip()
                                .str.upper()
                            )

                            for level, count in (
                                severity.value_counts().items()
                            ):
                                severity_counts[level] = (
                                    severity_counts.get(level, 0)
                                    + int(count)
                                )
             # VERIFY RISK DISTRIBUTION
            risk_range_total = sum(risk_ranges.values())

            if risk_range_total != total_detected:
                st.warning(
                    f"Risk distribution mismatch: "
                    f"{risk_range_total:,} risk records vs "
                    f"{total_detected:,} detected attacks."
                )

            # Display results

            average_risk = (
                total_risk_score / total_detected
                if total_detected > 0 else 0
            )

            st.html("""
            <div class="subsection-heading">
                <span>01</span>
                <h3>Overall Risk Summary</h3>
            </div>
            """)

            c1, c2, c3 = st.columns(3)

            risk_summary_cards = [
                ("DETECTED ATTACKS", total_detected, "#60A5FA"),
                ("AVERAGE ATTACK RISK", f"{average_risk:.2f}%", "#FBBF24"),
                ("HIGHEST RISK SCORE", f"{highest_risk:.2f}%", "#EF4444")
            ]

            for col, (label, value, color) in zip(
                [c1, c2, c3],
                risk_summary_cards
            ):
                with col:
                    st.html(f"""
                    <div style="
                        background: linear-gradient(145deg, #142A40, #0D1B2D);
                        border: 1px solid #263D52;
                        border-top: 3px solid {color};
                        border-radius: 12px;
                        padding: 20px 14px;
                        min-height: 115px;
                        box-shadow: 0 5px 18px rgba(0,0,0,0.20);
                    ">
                        <p style="
                            color: #94A3B8;
                            font-size: 11px;
                            font-weight: 700;
                            margin: 0;
                            letter-spacing: 0.7px;
                        ">{label}</p>

                        <h2 style="
                            color: {color};
                            font-size: 25px;
                            font-weight: 800;
                            margin: 12px 0 0 0;
                        ">{value}</h2>
                    </div>
                    """)

            if total_detected == 0:

                st.info("No detected attacks available for risk analysis.")

            else:

                st.html("""
                    <div class="subsection-heading">
                        <span>02</span>
                        <h3>Risk Score Distribution</h3>
                    </div>
                    """)

                risk_df = pd.DataFrame(
                    list(risk_ranges.items()),
                    columns=["Risk Level", "Number of Attacks"]
                )

                st.bar_chart(
                    risk_df.set_index("Risk Level")
                )

                st.html("""
                    <div class="subsection-heading">
                        <span>03</span>
                        <h3>Severity Distribution</h3>
                    </div>
                    """)

                if severity_counts:

                    severity_df = pd.DataFrame(
                        list(severity_counts.items()),
                        columns=["Severity", "Number of Records"]
                    )

                    severity_df = severity_df[
                        severity_df["Severity"] != "BENIGN"
                    ]

                    if not severity_df.empty:
                        st.bar_chart(
                            severity_df.set_index("Severity")
                        )
                    else:
                        st.info("No attack severity categories found.")

                else:
                    st.info("Severity column is not available.")

                st.html("""
                <div class="subsection-heading">
                    <span>04</span>
                    <h3>Most Frequently Detected Attack Types</h3>
                </div>
                """)

                attack_df = pd.DataFrame(
                    list(attack_counts.items()),
                    columns=["Attack Type", "Count"]
                ).sort_values(
                    "Count",
                    ascending=False
                )

                st.dataframe(
                    attack_df.head(10),
                    width="stretch",
                    hide_index=True
                )

                st.bar_chart(
                    attack_df.head(10).set_index("Attack Type")
                )

                st.html("""
                    <div class="subsection-heading">
                        <span>05</span>
                        <h3>Security Insights and Recommendations</h3>
                    </div>
                    """)

                st.write(
                    f"- Total detected attacks: {total_detected:,}"
                )

                st.write(
                    f"- Average risk score: {average_risk:.2f}%"
                )

                st.write(
                    f"- Highest observed risk score: {highest_risk:.2f}%"
                )

                if not attack_df.empty:
                    st.write(
                        f"- Most frequently detected attack: "
                        f"{attack_df.iloc[0]['Attack Type']}"
                    )

                if highest_risk >= 90:
                    st.warning(
                        "Critical-risk traffic was detected. Review these records."
                    )
                elif highest_risk >= 70:
                    st.warning(
                        "High-risk traffic was detected. Review the attack records."
                    )
                else:
                    st.success(
                        "No high or critical risk scores were observed."
                    )

        except Exception as e:

            st.error(f"Risk analysis failed: {e}")
            st.exception(e)

    else:

        st.info(
            "Run Intrusion Detection first to generate risk insights."
        )


    # ------------------------------------------
    # 9. GLOBAL FEATURE IMPORTANCE
    # ------------------------------------------

    st.divider()
    st.html(
    '<div id="feature-importance"></div>'
)
    st.html("""
<div class="section-heading">
    <div class="section-number">09 / MODEL INTERPRETABILITY</div>
    <h2>Global Feature Importance</h2>
    <p>Understand which network traffic features contribute most to the model's predictions.</p>
</div>
""")
    
    st.html("""
    <div class="subsection-heading">
        <span>00</span>
        <h3>Feature Importance Overview</h3>
    </div>
    <p style="
        color:#94A3B8;
        font-size:13px;
        line-height:1.7;
        margin-bottom:18px;
    ">
        Identify the network traffic features that have the
        greatest influence on the Random Forest model's decisions.
        Feature importance indicates model influence, not causation.
    </p>
    """)

    try:

        rf_model = model.named_steps["model"]

        importance_values = rf_model.feature_importances_
        if not np.isfinite(importance_values).all():
            raise ValueError(
        "Feature importance contains invalid values."
    )

        if not np.isclose(importance_values.sum(), 1.0):
            raise ValueError(
        "Feature importance scores do not sum to 1."
    )

        if len(importance_values) != len(FEATURE_COLUMNS):

            raise ValueError(
                "Feature importance count does not match "
                "the model feature count."
            )

        feature_importance_df = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Importance": importance_values
        })

        feature_importance_df = (
            feature_importance_df
            .sort_values(
                by="Importance",
                ascending=False
            )
        )
        st.html("""
        <div class="subsection-heading">
            <span>01</span>
            <h3>Top 20 Feature Importance Records</h3>
        </div>
        """)

        st.dataframe(
            feature_importance_df.head(20),
            width="stretch",
            hide_index=True
        )

        top_features = (
            feature_importance_df
            .head(15)
            .sort_values(
                by="Importance",
                ascending=True
            )
        )

        fig, ax = plt.subplots(figsize=(11, 7))

        fig.patch.set_facecolor("#101D30")
        ax.set_facecolor("#101D30")

        bars = ax.barh(
            top_features["Feature"],
            top_features["Importance"],
            color="#2DD4BF",
            edgecolor="#263D52",
            height=0.65
        )

        ax.set_title(
            "Top 15 Important Network Features",
            color="white",
            fontsize=14,
            fontweight="bold",
            pad=15
        )

        ax.set_xlabel(
            "Feature Importance Score",
            color="#D1D5DB"
        )

        ax.tick_params(colors="#D1D5DB")

        for spine in ax.spines.values():
            spine.set_color("#374151")

        ax.grid(
            axis="x",
            linestyle=":",
            linewidth=0.8,
            alpha=0.3,
            color="white"
        )

        ax.set_axisbelow(True)

        for bar in bars:
            ax.text(
                bar.get_width(),
                bar.get_y() + bar.get_height() / 2,
                f" {bar.get_width():.4f}",
                va="center",
                color="white",
                fontsize=9
            )

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    except Exception as e:

        st.error(
            f"Feature importance error: {e}"
        )

    # ------------------------------------------
    # 10. FAULTLENS SUMMARY
    # ------------------------------------------

    st.divider()
    st.html(
    '<div id="faultlens-summary"></div>'
)
    st.html("""
<div class="section-heading">
    <div class="section-number">10 / SYSTEM SUMMARY</div>
    <h2>FaultLens Summary</h2>
    <p>Review the overall intrusion detection results, model performance and security insights.</p>
</div>
""")
    st.html("""
    <div class="subsection-heading">
        <span>01</span>
        <h3>System Performance Summary</h3>
    </div>
    """)

   
    summary_cards = [
        ("TOTAL RECORDS ANALYZED", f"{total_records:,}", "#60A5FA"),
        ("DETECTED ATTACKS", f"{total_attacks:,}", "#F87171"),
        ("BENIGN RECORDS", f"{total_benign:,}", "#22C55E"),
        ("CRITICAL RECORDS", f"{critical_count:,}", "#EF4444"),
        ("AVERAGE ATTACK RISK", f"{average_attack_risk:.2f}/100", "#FBBF24")
    ]

    card_rows = [
        st.columns(3, gap="medium"),
        st.columns(2, gap="medium")
    ]

    card_index = 0

    for row in card_rows:
        for col in row:
            if card_index < len(summary_cards):

                label, value, color = summary_cards[card_index]

                with col:
                    st.html(f"""
                    <div style="
                        background: linear-gradient(
                            145deg,
                            #172B42,
                            #0B192B
                        );
                        border: 1px solid #29435C;
                        border-top: 4px solid {color};
                        border-radius: 14px;
                        padding: 23px 20px;
                        min-height: 135px;
                        box-shadow: 0 8px 24px rgba(0,0,0,0.22);
                        transition: transform 0.2s ease;
                    ">
                        <p style="
                            color: #A7B6C8;
                            font-size: 11px;
                            font-weight: 700;
                            letter-spacing: 1px;
                            margin: 0 0 15px 0;
                        ">
                            {label}
                        </p>

                        <h2 style="
                            color: {color};
                            font-size: 29px;
                            font-weight: 800;
                            margin: 0;
                            line-height: 1.2;
                        ">
                            {value}
                        </h2>

                        <div style="
                            width: 35px;
                            height: 3px;
                            background: {color};
                            border-radius: 5px;
                            margin-top: 14px;
                            opacity: 0.65;
                        ">
                        </div>
                    </div>
                    """)

                card_index += 1



    
    st.html(f"""
    <div style="
        background:linear-gradient(145deg,#12352F,#102A2A);
        border:1px solid #226354;
        border-left:4px solid #22C55E;
        border-radius:10px;
        padding:16px 19px;
        margin-top:22px;
    ">
        <p style="
            color:#4ADE80;
            font-size:12px;
            font-weight:700;
            letter-spacing:0.8px;
            margin:0 0 6px 0;
        ">✓ ANALYSIS COMPLETED</p>
        <p style="
            color:#CBD5E1;
            font-size:13px;
            margin:0;
        ">
            Successfully processed {total_records:,} network traffic records.
        </p>
    </div>
    """)

    # ------------------------------------------
    # DOWNLOAD DETECTION RESULTS
    # ------------------------------------------

    st.html("### Download Detection Results")

    if RESULTS_PATH.exists():
        st.download_button(
            label="Download FaultLens Results (CSV)",
            data=RESULTS_PATH.read_bytes(),
            file_name="faultlens_detection_results.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.warning("Detection results file is not available.")

else:
    st.info(
        "Run Intrusion Detection to view the analysis dashboard."
    )



# --------------------------------------------------
# 18. SHAP EXPLANATION
# --------------------------------------------------

st.divider()
st.html(
    '<div id="global-shap"></div>'
)
st.html("""
<div class="section-heading">
    <div class="section-number">11 / EXPLAINABLE AI</div>
    <h2>SHAP Explanation</h2>
    <p>Understand how network traffic features influence the model's predictions.</p>
</div>
""")

st.html("""
<div class="subsection-heading">
    <span>00</span>
    <h3>Explainable AI Overview</h3>
</div>
<p style="
    color:#94A3B8;
    font-size:13px;
    line-height:1.7;
    margin-bottom:18px;
">
    SHAP (SHapley Additive exPlanations) identifies how individual
    network traffic features contribute to a model's output.
    It helps interpret predictions but does not establish causation.
</p>
""")


shap_sample = st.session_state.get("shap_sample")

if shap_sample is None:

    st.info(
        "Run Intrusion Detection first to generate a SHAP sample."
    )

else:

    # SHAP Sample Status
    st.html(f"""
    <div style="
        background:linear-gradient(145deg,#12352F,#102A2A);
        border:1px solid #226354;
        border-left:4px solid #22C55E;
        border-radius:10px;
        padding:14px 18px;
        margin:12px 0 18px 0;
    ">
        <p style="color:#4ADE80;font-size:11px;font-weight:700;margin:0;">
            SHAP SAMPLE AVAILABLE
        </p>
        <p style="color:#F1F5F9;font-size:22px;font-weight:800;margin:0;">
            {len(shap_sample):,} records
        </p>
    </div>
    """)

    # Select the class for SHAP explanation
    available_classes = list(
    rf_model.classes_
    )

    st.html("""
    <div class="subsection-heading">
        <span>01</span>
        <h3>Prediction Class Selection</h3>
    </div>
    """)

    selected_class_choice = st.selectbox(
        "Choose an attack or benign class to explain",
        available_classes,
        key="global_shap_class_selector"
    )

    if st.button(
        "Generate SHAP Explanation",
        width="stretch"
    ):
        
        try:
            
            import shap

            # 1. LOAD MODEL COMPONENTS

            classes = list(rf_model.classes_)
            # 2. PREPARE INPUT DATA

            sample_for_shap = shap_sample[
                FEATURE_COLUMNS
            ].copy()

            sample_for_shap = sample_for_shap.replace(
                [np.inf, -np.inf],
                np.nan
            )

            # Apply the same preprocessing used during model training

            imputed_sample = imputer.transform(
                sample_for_shap
            )

            transformed_sample = scaler.transform(
                imputed_sample
            )

            shap_features = pd.DataFrame(
                transformed_sample,
                columns=FEATURE_COLUMNS
            )

            # 3. GET ORIGINAL FAULTLENS PREDICTION CLASSES

            predicted_labels = (
                shap_sample["_faultlens_predicted_class"]
                .astype(str)
                .to_numpy()
            )

            # Use the class selected from the dropdown

            selected_class = selected_class_choice

            selected_class_index = classes.index(selected_class)

            # Find records predicted as the selected class

            matching_rows = np.where(
                predicted_labels == selected_class
            )[0]

            if len(matching_rows) == 0:

                raise ValueError(
                    f"No {selected_class} records are available "
                    "in the SHAP sample."
                )

            # Select matching feature records

            selected_features = shap_features.iloc[
                matching_rows
            ].copy()

            selected_transformed = transformed_sample[
                matching_rows
            ]

            # 4. PREDICTION DETAILS

            
            st.html("""
            <div class="subsection-heading">
                <span>02</span>
                <h3>SHAP Prediction Details</h3>
            </div>
            """)


            st.write(
                f"**Selected Predicted Class:** {selected_class}"
            )

            metric1, metric2, metric3 = st.columns(
                3,
                gap="large"
            )

            metric1.metric(
                "Records Explained",
                f"{len(matching_rows):,}"
            )

            metric2.metric(
                "Features Analyzed",
                f"{len(FEATURE_COLUMNS):,}"
            )

            metric3.metric(
                "Attack Threshold",
                f"{ATTACK_THRESHOLD:.2f}"
            )

            st.caption(
                f"The explanation covers records predicted as "
                f"{selected_class}, using the FaultLens custom "
                f"attack threshold of {ATTACK_THRESHOLD}."
            )

            # 5. CREATE SHAP EXPLAINER

            explainer = shap.TreeExplainer(rf_model)

            shap_output = explainer.shap_values(
                transformed_sample[matching_rows]
            )

            # 6. SELECT CLASS-SPECIFIC SHAP VALUES

            # Check SHAP output format

            if isinstance(shap_output, list):

                # Older SHAP versions return a list of arrays,
                # with one array for each class.

                if len(shap_output) != len(classes):
                    raise ValueError(
                        "SHAP class count does not match model class count."
                    )

                selected_shap = np.asarray(
                    shap_output[selected_class_index]
                )

            else:

                # Newer SHAP versions generally return a 3D array.

                shap_array = np.asarray(shap_output)

                if shap_array.ndim == 3:

                    if shap_array.shape == (
                        len(matching_rows),
                        len(FEATURE_COLUMNS),
                        len(classes)
                    ):

                        selected_shap = shap_array[
                            :,
                            :,
                            selected_class_index
                        ]

                    elif shap_array.shape == (
                        len(classes),
                        len(matching_rows),
                        len(FEATURE_COLUMNS)
                    ):

                        selected_shap = shap_array[
                            selected_class_index,
                            :,
                            :
                        ]

                    else:

                        raise ValueError(
                            f"Unexpected SHAP output shape: {shap_array.shape}"
                        )

                else:

                    raise ValueError(
                        f"Unexpected SHAP output dimensions: {shap_array.shape}"
                    )


            # Validate final SHAP values

            if selected_shap.shape != (
                len(matching_rows),
                len(FEATURE_COLUMNS)
            ):

                raise ValueError(
                    f"Invalid selected SHAP shape: {selected_shap.shape}. "
                    "Expected records × features."
                )

            # 7. SHAP SUMMARY PLOT

            
            st.html(f"""
                <div class="subsection-heading">
                    <span>03</span>
                    <h3>SHAP Feature Contribution - {selected_class}</h3>
                </div>
                """)


            st.html("""
            Each point represents a record. Features are ranked by
            their average absolute SHAP impact. Positive and negative
            SHAP values indicate the direction of influence on the
            selected class output.
            """)

            plt.close("all")

            shap.summary_plot(
                selected_shap,
                selected_features,
                show=False,
                max_display=15
            )

            shap_fig = plt.gcf()

            shap_fig.set_size_inches(13, 7.5)
            shap_fig.set_dpi(120)
            shap_fig.patch.set_facecolor("#111827")

            for axis in shap_fig.axes:
                axis.set_facecolor("#111827")
                axis.tick_params(colors="#D1D5DB")

                axis.xaxis.label.set_color("#D1D5DB")
                axis.yaxis.label.set_color("#D1D5DB")

                axis.title.set_color("white")

                for spine in axis.spines.values():
                    spine.set_color("#374151")

            plt.tight_layout()

            st.pyplot(shap_fig)

            plt.close(shap_fig)

            # 8. FEATURE CONTRIBUTION TABLE

            mean_absolute_shap = np.mean(
                np.abs(selected_shap),
                axis=0
            )

            mean_signed_shap = np.mean(
                selected_shap,
                axis=0
            )

            contribution_df = pd.DataFrame({

                "Feature": FEATURE_COLUMNS,

                "Mean SHAP Value": mean_signed_shap,

                "Mean Absolute Impact": mean_absolute_shap

            })

            contribution_df = contribution_df.sort_values(
                by="Mean Absolute Impact",
                ascending=False
            )


            st.html("""
            <div class="subsection-heading">
                <span>04</span>
                <h3>Top 15 Influential Features</h3>
            </div>
            """)


            st.html("""
            Features with higher mean absolute SHAP values have
            greater average influence on the selected class output.
            """)

            
            st.dataframe(
                contribution_df.head(15).round(6),
                width="stretch",
                hide_index=True,
                height=450,
                column_config={
                    "Feature": st.column_config.TextColumn(
                        "NETWORK FEATURE",
                        width="large"
                    ),
                    "Mean SHAP Value": st.column_config.NumberColumn(
                        "MEAN SHAP VALUE",
                        format="%.6f"
                    ),
                    "Mean Absolute Impact": st.column_config.NumberColumn(
                        "MEAN ABSOLUTE IMPACT",
                        format="%.6f"
                    )
                }
            )


            st.caption(
                "Mean SHAP Value shows the average direction of "
                "contribution. Mean Absolute Impact shows the average "
                "magnitude of contribution, regardless of direction."
            )

            
            st.html("""
            <div style="
                background:linear-gradient(145deg,#12352F,#102A2A);
                border:1px solid #226354;
                border-left:4px solid #22C55E;
                border-radius:10px;
                padding:15px 18px;
                margin-top:18px;
            ">
                <p style="
                    color:#4ADE80;
                    font-size:12px;
                    font-weight:700;
                    letter-spacing:0.8px;
                    margin:0 0 6px 0;
                ">
                    ✓ SHAP ANALYSIS COMPLETED
                </p>
                <p style="
                    color:#CBD5E1;
                    font-size:13px;
                    margin:0;
                ">
                    Feature contributions have been successfully generated.
                </p>
            </div>
            """)


        except Exception as e:

            st.error(
                f"SHAP explanation failed: {e}"
            )

            st.exception(e)



# --------------------------------------------------
# 19. INDIVIDUAL TRAFFIC ANALYSIS
# --------------------------------------------------

st.divider()
st.html(
    '<div id="individual-traffic"></div>'
)

st.html("""
<div class="section-heading">
    <div class="section-number">12 / TRAFFIC INVESTIGATION</div>
    <h2>Individual Traffic Analysis</h2>
    <p>Inspect individual network traffic records and examine their predicted classifications.</p>
</div>
""")


st.html("""
<div class="subsection-heading">
    <span>00</span>
    <h3>Traffic Investigation Overview</h3>
</div>
<p style="
    color:#94A3B8;
    font-size:13px;
    line-height:1.7;
    margin-bottom:18px;
">
    Select a network traffic record from the completed detection
    results to inspect its predicted class, risk score, severity
    and individual feature values.
</p>
""")


# --------------------------------------------------
# 1. CHECK DETECTION STATUS
# --------------------------------------------------

if not st.session_state.get("detection_complete", False):

    st.info(
        "Run Intrusion Detection first to analyze individual records."
    )

elif not RESULTS_PATH.exists():

    st.error(
        "Detection results file not found. Run Intrusion Detection again."
    )

else:

    try:

        # --------------------------------------------------
        # 2. GET FILE INFORMATION
        # --------------------------------------------------

        file_stat = RESULTS_PATH.stat()

        file_path = str(RESULTS_PATH)
        file_size = file_stat.st_size
        file_modified = file_stat.st_mtime_ns

        # --------------------------------------------------
        # 3. COUNT TOTAL RECORDS
        # --------------------------------------------------

        @st.cache_data(show_spinner=False)
        def get_total_records(path, size, modified):

            import csv

            with open(
                path,
                "r",
                encoding="utf-8-sig",
                newline=""
            ) as file:

                reader = csv.reader(file)

                next(reader, None)

                return sum(
                    1 for row in reader
                    if row and any(str(value).strip() for value in row)
                )


        total_records_available = get_total_records(
            file_path,
            file_size,
            file_modified
        )

        if total_records_available == 0:

            st.warning("No detection records are available.")

        else:

            # --------------------------------------------------
            # 4. RETRIEVE SELECTED RECORD
            # --------------------------------------------------

            @st.cache_data(show_spinner=False)
            def get_selected_record(
                path,
                record_number,
                size,
                modified
            ):

                chunk_size = 5000
                rows_to_skip = record_number - 1

                for chunk in pd.read_csv(
                    path,
                    chunksize=chunk_size,
                    low_memory=True
                ):

                    if rows_to_skip < len(chunk):

                        selected_row = chunk.iloc[
                            [rows_to_skip]
                        ].copy()

                        return selected_row

                    rows_to_skip -= len(chunk)

                return None

            # --------------------------------------------------
            # 5. RECORD SELECTOR
            # --------------------------------------------------

            
            st.html("""
            <div class="subsection-heading">
                <span>01</span>
                <h3>Network Traffic Record Selection</h3>
            </div>
            """)


            
            selector_col, info_col = st.columns(
                [1, 1],
                gap="large"
            )

            with selector_col:

                record_number = st.number_input(
                    "Select Network Traffic Record",
                    min_value=1,
                    max_value=int(total_records_available),
                    value=1,
                    step=1,
                    help="Enter the record number you want to investigate."
                )

            with info_col:

                st.metric(
                    "Total Records Available",
                    f"{total_records_available:,}"
                )


            # --------------------------------------------------
            # 6. LOAD SELECTED RECORD
            # --------------------------------------------------

            with st.spinner(
                "Retrieving selected network traffic record..."
            ):

                selected_record = get_selected_record(
                    file_path,
                    int(record_number),
                    file_size,
                    file_modified
                )

            if selected_record is None:

                st.error(
                    "Unable to retrieve the selected record."
                )

            else:

                # Convert one-row DataFrame into Series
                selected_values = selected_record.iloc[0]

                # --------------------------------------------------
                # 7. FIND RESULT COLUMNS
                # --------------------------------------------------

                def find_result_column(columns, possible_names):

                    column_lookup = {
                        str(column).strip().lower(): column
                        for column in columns
                    }

                    for name in possible_names:

                        key = name.strip().lower()

                        if key in column_lookup:

                            return column_lookup[key]

                    return None

                prediction_column = find_result_column(
                    selected_record.columns,
                    [
                        "Predicted Label",
                        "Prediction",
                        "Predicted Class",
                        "Predicted Attack"
                    ]
                )

                risk_column = find_result_column(
                    selected_record.columns,
                    [
                        "Risk Score",
                        "Attack Risk",
                        "Risk"
                    ]
                )

                severity_column = find_result_column(
                    selected_record.columns,
                    [
                        "Severity",
                        "Risk Severity"
                    ]
                )

                # --------------------------------------------------
                # 8. DISPLAY PREDICTION DETAILS
                # --------------------------------------------------

                
                st.html("""
                <div class="subsection-heading">
                    <span>02</span>
                    <h3>Individual Prediction Summary</h3>
                </div>
                """)

                col1, col2, col3 = st.columns(
                    3,
                    gap="large"
                )

                with col1:

                    if prediction_column is not None:

                        prediction_value = str(
                            selected_values[prediction_column]
                        )

                    else:

                        prediction_value = "Not Available"

                    st.metric(
                        "Predicted Class",
                        prediction_value
                    )

                with col2:

                    if risk_column is not None:

                        risk_value = pd.to_numeric(
                            selected_values[risk_column],
                            errors="coerce"
                        )

                        if pd.notna(risk_value):

                            risk_display = f"{risk_value:.2f}%"

                        else:

                            risk_display = "Not Available"

                    else:

                        risk_display = "Not Available"

                    st.metric(
                        "Risk Score",
                        risk_display
                    )

                with col3:

                    if severity_column is not None:

                        severity_value = str(
                            selected_values[severity_column]
                        )

                    else:

                        severity_value = "Not Available"

                    st.metric(
                        "Severity",
                        severity_value
                    )

                # --------------------------------------------------
                # 9. DISPLAY RECORD DETAILS
                # --------------------------------------------------

                record_details = pd.DataFrame({

                    "Feature": selected_values.index.astype(str),

                    "Value": selected_values.astype(str).to_numpy()

                })

                
                st.html("""
                <div class="subsection-heading">
                    <span>03</span>
                    <h3>Network Traffic Feature Inspection</h3>
                </div>
                """)


                
                st.dataframe(
                    record_details,
                    width="stretch",
                    hide_index=True,
                    height=450,
                    column_config={
                        "Feature": st.column_config.TextColumn(
                            "NETWORK FEATURE",
                            width="medium"
                        ),
                        "Value": st.column_config.TextColumn(
                            "FEATURE VALUE",
                            width="large"
                        )
                    }
                )


                # --------------------------------------------------
                # 10. SUCCESS MESSAGE
                # --------------------------------------------------

                
        st.html(f"""
        <div style="
            background:linear-gradient(145deg,#12352F,#102A2A);
            border:1px solid #226354;
            border-left:4px solid #22C55E;
            border-radius:10px;
            padding:14px 18px;
            margin-top:18px;
        ">
            <p style="
                color:#4ADE80;
                font-size:11px;
                font-weight:700;
                letter-spacing:0.8px;
                margin:0 0 6px 0;
            ">
                RECORD RETRIEVED SUCCESSFULLY
            </p>
            <p style="
                color:#F1F5F9;
                font-size:17px;
                font-weight:700;
                margin:0;
            ">
                Record {int(record_number):,}
            </p>
        </div>
        """)


    except Exception as e:

        st.error(
            f"Individual traffic analysis failed: {e}"
        )

        st.exception(e)


# --------------------------------------------------
# 20. INDIVIDUAL RECORD SHAP EXPLANATION
# --------------------------------------------------

st.divider()
st.html(
    '<div id="individual-shap"></div>'
)

st.html("""
<div class="section-heading">
    <div class="section-number">13 / LOCAL EXPLAINABLE AI</div>
    <h2>Individual Record SHAP Explanation</h2>
    <p>Explore how individual network traffic features influence a specific prediction.</p>
</div>
""")

st.html("""
<div class="subsection-heading">
    <span>00</span>
    <h3>Individual Explainability Overview</h3>
</div>
<p style="
    color:#94A3B8;
    font-size:13px;
    line-height:1.7;
    margin-bottom:18px;
">
    Investigate why FaultLens classified a selected network traffic
    record as BENIGN or a potential attack using individual
    feature-level SHAP explanations.
</p>
""")


# --------------------------------------------------
# 1. CHECK DETECTION AND RECORD STATUS
# --------------------------------------------------

if not st.session_state.get("detection_complete", False):

    st.info(
        "Run Intrusion Detection before generating individual SHAP explanations."
    )

elif (
    "record_number" not in globals()
    or "total_records_available" not in globals()
    or total_records_available == 0
):

    st.info(
        "Select a network traffic record in Section 19 first."
    )

else:

    try:

        import shap

        # --------------------------------------------------
        # 2. ORIGINAL DATASET PATH
        # --------------------------------------------------

        ORIGINAL_DATASET_PATH = (
            BASE_DIR
            / "data"
            / "raw"
            / "Tuesday-WorkingHours.pcap_ISCX.csv"
        )

        if not ORIGINAL_DATASET_PATH.exists():

            raise FileNotFoundError(
                "Original CICIDS2017 dataset not found."
            )

        # 3. CHECK MODEL COMPONENTS

        classes = list(rf_model.classes_)

        # --------------------------------------------------
        # 4. VALIDATE SELECTED RECORD
        # --------------------------------------------------

        selected_number = int(record_number)

        if selected_number < 1 or selected_number > total_records_available:

            raise ValueError(
                "Selected record number is outside the available range."
            )

        original_stat = ORIGINAL_DATASET_PATH.stat()

        original_total = get_total_records(
            str(ORIGINAL_DATASET_PATH),
            original_stat.st_size,
            original_stat.st_mtime_ns
        )

        if original_total != total_records_available:

            raise ValueError(
                "Original dataset and detection results have different "
                "record counts. Record alignment cannot be verified."
            )

        # --------------------------------------------------
        # 5. RETRIEVE ORIGINAL FEATURES IN CHUNKS
        # --------------------------------------------------

        @st.cache_data(show_spinner=False)
        def get_original_feature_record(
            path,
            selected_number,
            file_size,
            modified
        ):

            chunk_size = 5000

            rows_to_skip = selected_number - 1

            for chunk in pd.read_csv(
                path,
                chunksize=chunk_size,
                engine="python"
            ):
                if rows_to_skip >= len(chunk):

                    rows_to_skip -= len(chunk)

                    continue

                # Match the model features.
                # This function returns a DataFrame.

                matched_features = match_model_features(
                    chunk,
                    FEATURE_COLUMNS
                )

                if not isinstance(matched_features, pd.DataFrame):

                    raise TypeError(
                        "match_model_features() must return a DataFrame."
                    )

                # Verify that all expected features exist.

                missing_features = [
                    feature
                    for feature in FEATURE_COLUMNS
                    if feature not in matched_features.columns
                ]

                if missing_features:

                    raise ValueError(
                        f"Missing model features: {missing_features[:10]}"
                    )

                # Ensure correct feature order.

                matched_features = matched_features.loc[
                    :,
                    FEATURE_COLUMNS
                ]

                # Retrieve the selected row from the matched DataFrame.

                selected_row = matched_features.iloc[
                    [rows_to_skip]
                ].copy()

                return selected_row

            return None

        # --------------------------------------------------
        # 6. RETRIEVE SELECTED ORIGINAL RECORD
        # --------------------------------------------------

        
        st.html(f"""
        <div class="subsection-heading">
            <span>01</span>
            <h3>Investigating Record #{selected_number:,}</h3>
        </div>
        """)


        with st.spinner(
            "Retrieving original network traffic features..."
        ):

            original_record = get_original_feature_record(
                str(ORIGINAL_DATASET_PATH),
                selected_number,
                original_stat.st_size,
                original_stat.st_mtime_ns
            )

        if original_record is None:

            raise ValueError(
                "Could not retrieve the original traffic record."
            )

        # --------------------------------------------------
        # 7. PREPARE MODEL INPUT
        # --------------------------------------------------

        single_record = original_record.copy()

        single_record = single_record.loc[
            :,
            FEATURE_COLUMNS
        ]

        single_record = single_record.apply(
            pd.to_numeric,
            errors="coerce"
        )

        single_record = single_record.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Apply the same preprocessing used during model training

        imputed_record = imputer.transform(
            single_record
        )

        transformed_record = scaler.transform(
            imputed_record
        )

        # --------------------------------------------------
        # 8. APPLY FAULTLENS PREDICTION LOGIC
        # --------------------------------------------------

        probabilities = rf_model.predict_proba(
            transformed_record
        )[0]

        benign_indices = [
            i
            for i, class_name in enumerate(classes)
            if str(class_name).strip().upper() == "BENIGN"
        ]

        if not benign_indices:

            raise ValueError(
                "BENIGN class not found in the model."
            )

        benign_index = benign_indices[0]

        attack_indices = [
            i
            for i in range(len(classes))
            if i != benign_index
        ]

        if not attack_indices:

            raise ValueError(
                "No attack classes found in the model."
            )

        attack_probabilities = probabilities[
            attack_indices
        ]

        max_attack_position = np.argmax(
            attack_probabilities
        )

        max_attack_probability = attack_probabilities[
            max_attack_position
        ]

        predicted_attack_index = attack_indices[
            max_attack_position
        ]

        if max_attack_probability >= ATTACK_THRESHOLD:

            predicted_class_index = predicted_attack_index

        else:

            predicted_class_index = benign_index

        predicted_class = classes[
            predicted_class_index
        ]

        # --------------------------------------------------
        # 9. DISPLAY PREDICTION DETAILS
        # --------------------------------------------------

        
        st.html("""
        <div class="subsection-heading">
            <span>02</span>
            <h3>Individual Prediction Summary</h3>
        </div>
        """)


        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Predicted Class",
                str(predicted_class)
            )

        with col2:
            st.metric(
                "Attack Probability",
                f"{max_attack_probability * 100:.2f}%"
            )

        with col3:
            st.metric(
                "Detection Threshold",
                f"{ATTACK_THRESHOLD * 100:.0f}%"
            )

        
            st.html("""
            <div class="subsection-heading">
                <span>03</span>
                <h3>Security Interpretation</h3>
            </div>
            """)


        if predicted_class == "BENIGN":
            st.success(
                "BENIGN TRAFFIC — The attack probability is below "
                "the configured detection threshold."
            )
        else:
            st.error(
                f"POTENTIAL ATTACK DETECTED — "
                f"Predicted attack type: {predicted_class}"
            )

        st.caption(
            f"Attack probability: {max_attack_probability * 100:.2f}% "
            f"| Detection threshold: {ATTACK_THRESHOLD * 100:.0f}%"
        )
        # --------------------------------------------------
        # 10. CALCULATE SHAP VALUES FOR THIS RECORD
        # --------------------------------------------------

        explainer = shap.TreeExplainer(rf_model)

        shap_output = explainer.shap_values(
            transformed_record
        )

        # --------------------------------------------------
        # 11. SELECT PREDICTED CLASS SHAP VALUES
        # --------------------------------------------------

        if isinstance(shap_output, list):

            selected_shap = np.asarray(
                shap_output[predicted_class_index]
            )

        elif hasattr(shap_output, "values"):

            selected_shap = np.asarray(
                shap_output.values
            )

        else:

            selected_shap = np.asarray(
                shap_output
            )

        # Handle three-dimensional SHAP output.

        if selected_shap.ndim == 3:

            if selected_shap.shape[2] == len(classes):

                selected_shap = selected_shap[
                    :,
                    :,
                    predicted_class_index
                ]

            elif selected_shap.shape[0] == len(classes):

                selected_shap = selected_shap[
                    predicted_class_index,
                    :,
                    :
                ]

            else:

                raise ValueError(
                    "Unable to identify SHAP class dimension."
                )

        # Handle two-dimensional SHAP output.

        elif selected_shap.ndim == 2:

            if len(classes) > 2:

                raise ValueError(
                    "Cannot verify class-specific SHAP values."
                )

            if predicted_class_index != 1:

                raise ValueError(
                    "SHAP returned binary values for the positive class, "
                    "not the selected class."
                )

        else:

            raise ValueError(
                f"Unexpected SHAP shape: {selected_shap.shape}"
            )

        # Verify SHAP output dimensions.

        if selected_shap.shape != (
            1,
            len(FEATURE_COLUMNS)
        ):

            raise ValueError(
                "SHAP output does not match the selected record "
                "and model features."
            )
        shap_values = selected_shap.flatten()
        

        # --------------------------------------------------
        # 12. CREATE FEATURE CONTRIBUTION TABLE
        # --------------------------------------------------

        shap_values_single = np.asarray(shap_values).flatten()

        individual_contributions = pd.DataFrame({

            "Feature": FEATURE_COLUMNS,

            "Feature Value": single_record.iloc[0].to_numpy(),

            "SHAP Value": shap_values_single

        })

        individual_contributions["Absolute Impact"] = (
            individual_contributions["SHAP Value"].abs()
        )

        individual_contributions = (
            individual_contributions.sort_values(
                by="Absolute Impact",
                ascending=False
            )
        )

        # --------------------------------------------------
        # 13. DISPLAY TOP 15 FEATURES
        # --------------------------------------------------

        
        st.html("""
        <div class="subsection-heading">
            <span>05</span>
            <h3>Top 15 Influential Features</h3>
        </div>
        """)


        st.caption(
            "Positive SHAP values push the selected class output higher; "
            "negative values push it lower. These are model explanations, "
            "not proof of real-world causation."
        )
        st.write("Individual contributions shape:", individual_contributions.shape)

        st.write("Individual contributions preview:")
        st.dataframe(individual_contributions.head(10))

        st.write(
            "Missing SHAP values:",
            individual_contributions["SHAP Value"].isna().sum()
        )

        top_features = individual_contributions.head(
            15
        ).sort_values(
            by="SHAP Value"
        )

        fig, ax = plt.subplots(
            figsize=(11, 7)
        )

        ax.barh(
            top_features["Feature"],
            top_features["SHAP Value"]
        )

        ax.axvline(
            0,
            linewidth=1
        )

        ax.set_xlabel(
            "SHAP Value"
        )

        ax.set_title(
            f"Feature Contributions - {predicted_class}"
        )

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # 14. FEATURE CONTRIBUTION DETAILS
        # --------------------------------------------------

        
        st.html("""
        <div class="subsection-heading">
            <span>06</span>
            <h3>Individual Feature Contribution Details</h3>
        </div>
        """)


        st.dataframe(
            individual_contributions[
                [
                    "Feature",
                    "Feature Value",
                    "SHAP Value",
                    "Absolute Impact"
                ]
            ].head(15).round(6),
            width="stretch",
            hide_index=True
        )

        
        st.html("""
        <div style="
            background:linear-gradient(145deg,#12352F,#102A2A);
            border:1px solid #226354;
            border-left:4px solid #22C55E;
            border-radius:10px;
            padding:15px 18px;
            margin-top:18px;
        ">
            <p style="
                color:#4ADE80;
                font-size:11px;
                font-weight:700;
                letter-spacing:0.8px;
                margin:0 0 6px 0;
            ">
                ✓ INDIVIDUAL SHAP ANALYSIS COMPLETED
            </p>
            <p style="
                color:#CBD5E1;
                font-size:13px;
                margin:0;
            ">
                The selected network traffic record has been successfully explained.
            </p>
        </div>
        """)


    except Exception as e:

        st.error(
            f"Individual SHAP explanation failed: {e}"
        )

        st.exception(e)

# --------------------------------------------------
# 19. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "FaultLens | Machine Learning-Based Network Intrusion Detection System"
)
