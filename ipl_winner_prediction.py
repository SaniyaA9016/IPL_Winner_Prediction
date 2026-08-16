"""
IPL Winning Team Prediction

This project follows the IPL Winning Team Prediction task from the internship
report. It is a classification problem: historical match information is used
to predict the winning team.

Expected dataset:
    ipl_matches.csv

The script is intentionally flexible about common column names. Before running,
check the detected columns printed by the program and update TARGET_COLUMN and
FEATURE_COLUMNS if your dataset uses different names.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_FILE = "ipl_matches.csv"

# Set these explicitly if your dataset uses different column names.
TARGET_COLUMN = None
FEATURE_COLUMNS = None

df = pd.read_csv(DATA_FILE)
df.columns = [str(c).strip() for c in df.columns]

print("Columns in dataset:")
print(df.columns.tolist())

# Find a likely target column.
if TARGET_COLUMN is None:
    candidates = [
        "winner", "winning_team", "winning team", "match_winner",
        "match winner", "win_team", "winningteam"
    ]
    lower_map = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate in lower_map:
            TARGET_COLUMN = lower_map[candidate]
            break

if TARGET_COLUMN is None:
    raise ValueError(
        "Winner column was not detected. Set TARGET_COLUMN at the top of the script."
    )

df = df.dropna(subset=[TARGET_COLUMN]).copy()

# Avoid obvious leakage columns if present.
leakage_names = {
    "winner", "winning_team", "winning team", "match_winner",
    "match winner", "win_team", "winningteam"
}

if FEATURE_COLUMNS is None:
    FEATURE_COLUMNS = [
        c for c in df.columns
        if c != TARGET_COLUMN and c.lower() not in leakage_names
    ]

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

numeric_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_cols)
])

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

pipeline = Pipeline([
    ("preprocess", preprocess),
    ("model", model)
])

# Stratification is useful when every class has enough examples.
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)

print("\nTarget column:", TARGET_COLUMN)
print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
