# Hospital Readmission Prediction (30 Days)

Binary classification model predicting whether a diabetic patient will be **readmitted to the hospital within 30 days** of discharge, using the [UCI Diabetes 130-US Hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (1999–2008, ~101K encounters).

## Project structure

```
.
├── data/
│   └── raw/
│       ├── diabetic_data.csv    # Main dataset (local; not committed to git)
│       └── IDS_mapping.csv      # ID code descriptions (reference)
├── notebooks/
│   └── readmission_prediction.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Download the dataset from [UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) and place `diabetic_data.csv` and `IDS_mapping.csv` in `data/raw/`.

## Run

```bash
jupyter notebook notebooks/readmission_prediction.ipynb
```

Run all cells top to bottom. **GridSearchCV** may take ~10–15 minutes on a laptop.

## Notebook workflow

1. Load data (`na_values="?"` for UCI missing values)
2. Define binary target: `readmitted == "<30"` → 1, else 0
3. Preprocess with `SimpleImputer` + `OneHotEncoder` inside a sklearn `Pipeline`
4. Train **LogisticRegression** (baseline)
5. Train **RandomForestClassifier** with **GridSearchCV** (tuned model)
6. Evaluate both models with **classification_report** and **roc_auc_score**

## Modeling approach

| Step | Tool |
|------|------|
| Missing values | `SimpleImputer` (median / most frequent) |
| Categorical encoding | `OneHotEncoder` (gender, diagnosis codes, meds, etc.) |
| Baseline | `LogisticRegression` |
| Tuned model | `RandomForestClassifier` + `GridSearchCV` |
| Metrics | `classification_report`, `roc_auc_score` |

**Target:** `readmitted == "<30"` → 1, else 0.

## Data and git

CSV files in `data/raw/` are listed in `.gitignore` because of file size. Clone the repo, add the data locally, then run the notebook.
