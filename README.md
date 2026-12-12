# 🛡️ FaultLens
### AI-Powered Offline Network Intrusion Detection & Explainability Dashboard

FaultLens is a machine learning-based network intrusion detection system designed to analyze network traffic records, identify suspicious activities, classify network traffic, and explain model predictions.

Built using Python, Scikit-learn, and Streamlit, FaultLens provides an interactive dashboard for offline network traffic analysis using the CICIDS2017 dataset.

---

## 🚀 Key Features

- **Network Traffic Classification:** Identifies BENIGN, FTP-Patator, and SSH-Patator traffic using a Random Forest model.
- **Attack Detection:** Classifies network traffic and identifies potential intrusion activities.
- **Security Risk Intelligence:** Visualizes model-derived attack confidence scores and severity categories.
- **Interactive Dashboard:** Displays traffic analysis results through an interactive Streamlit interface.
- **Individual Traffic Analysis:** Allows users to examine individual network traffic records.
- **SHAP Explainability:** Provides global and individual feature-level explanations of model predictions.
- **Model Evaluation:** Displays confusion matrix and classification evaluation metrics.
- **Detection Report Export:** Exports analyzed network traffic results and incorrect predictions as CSV files.

---

## 🧠 Machine Learning Workflow

1. Dataset loading
2. Data preprocessing and cleaning
3. Feature selection and preparation
4. Random Forest model prediction
5. Attack classification
6. Risk score calculation and severity categorization
7. Model explainability using SHAP
8. Visualization and report generation

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Random Forest | Traffic classification |
| Streamlit | Dashboard development |
| Matplotlib | Data visualization |
| SHAP | Model explainability |
| Joblib | Model artifact loading |

---

## 📂 Project Structure

```text
FaultLens/
│
├── dashboard/
│   └── app.py
│
├── requirements.txt
├── README.md
└── model artifacts and supporting files
```

*Note: The structure above highlights the main project files. Additional folders and model artifacts may exist in the repository.*

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Kavi-4289/FaultLens.git
```

### 2. Navigate to the project folder

```bash
cd FaultLens
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit dashboard

```bash
python -m streamlit run dashboard/app.py
```

The dashboard will open in your default browser.

---

## 📊 Dataset

FaultLens uses network traffic records based on the **CICIDS2017 dataset**.

The current classification scope includes:

- BENIGN
- FTP-Patator
- SSH-Patator

---

## 🔍 Explainable AI

FaultLens integrates SHAP (SHapley Additive exPlanations) to help interpret machine learning predictions.

It provides:
- Global feature importance.
- Individual prediction explanations.
- Feature contributions to model output.

---

## ⚠️ Project Scope and Limitations

- FaultLens currently performs offline analysis of CSV network traffic data.
- It does not provide live network packet capture or real-time intrusion monitoring.
- Model performance on the evaluated dataset does not guarantee generalization to other networks.
- Risk scores represent model-derived confidence, not independently validated real-world attack severity.

---

## 👨‍💻 Developer

**Kaviraj S.**

GitHub: [Kavi-4289](https://github.com/Kavi-4289)

---

## 📄 License

A license has not yet been specified for this repository.

---

## 📸 Dashboard Preview

![FaultLens Dashboard](assets/dashboard_overview.png)