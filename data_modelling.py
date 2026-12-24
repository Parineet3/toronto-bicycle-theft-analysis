"""Train and compare models that predict whether a stolen bike will be recovered."""

# %% Setup
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.utils import resample

PROJECT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(PROJECT, "figures")
os.makedirs(FIG, exist_ok=True)

# %% Load the data
raw = pd.read_csv(os.path.join(PROJECT, "Bicycle_Thefts.csv"), low_memory=False)
print("Loaded:", raw.shape)

# %% Choose the rows
FILTER_2014_2018 = True      # False = 2014 onward

if FILTER_2014_2018:
    df = raw[raw["OCC_YEAR"].between(2014, 2018)].copy()
else:
    df = raw[raw["OCC_YEAR"] >= 2014].copy()

# UNKNOWN is left out because it is mostly found or turned-in bikes
df = df[df["STATUS"].isin(["STOLEN", "RECOVERED"])].copy()

# The target: 1 = recovered, 0 = stolen
df["TARGET"] = (df["STATUS"] == "RECOVERED").astype(int)
print("Rows used:", df.shape)
print(df["TARGET"].value_counts())

# %% Drop columns the models should not use
drop_cols = [
    # IDs
    "OBJECTID", "EVENT_UNIQUE_ID",
    # Full dates, already split into year, month, day and hour
    "OCC_DATE", "REPORT_DATE",
    # Report dates, which nearly repeat the occurrence dates
    "REPORT_YEAR", "REPORT_MONTH", "REPORT_DOW", "REPORT_DAY", "REPORT_DOY", "REPORT_HOUR",
    # Finer date details than the month
    "OCC_DAY", "OCC_DOY",
    # Repeated location columns
    "x", "y", "X", "Y", "HOOD_158", "HOOD_140", "NEIGHBOURHOOD_140",
    # 40% empty, with thousands of spellings
    "BIKE_MODEL",
    # Leakage: often recorded after the bike turns up (e.g. "PROPERTY - FOUND")
    "PRIMARY_OFFENCE",
    # The answer itself, kept only as TARGET
    "STATUS",
]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])
print("Columns left:", df.columns.tolist())


# %% Clean values
# Zeros here mean "unknown"
df[["LONG_WGS84", "LAT_WGS84"]] = df[["LONG_WGS84", "LAT_WGS84"]].replace(0, np.nan)
df.loc[df["BIKE_COST"] <= 0, "BIKE_COST"] = np.nan
df.loc[df["BIKE_SPEED"] <= 0, "BIKE_SPEED"] = np.nan

# More than 30 gears is not realistic
df.loc[df["BIKE_SPEED"] > 30, "BIKE_SPEED"] = np.nan

# Cap very expensive bikes at the 99th percentile to limit outliers
cost_cap = df["BIKE_COST"].quantile(0.99)
df["BIKE_COST"] = df["BIKE_COST"].clip(upper=cost_cap)
print("Cost capped at:", cost_cap)

# Keep only the main colour, e.g. "BLKRED" -> "BLK"
df["BIKE_COLOUR"] = df["BIKE_COLOUR"].str[:3]

# Codes that mean "unknown"
df = df.replace(["UK", "UNKNOWN", "UNKNOWN MAKE", "NSA", "OJ"], np.nan)

print(df.isnull().sum()[df.isnull().sum() > 0])


# %% Choose the features
num_features = ["OCC_HOUR", "BIKE_SPEED", "BIKE_COST"]
cat_features = ["OCC_MONTH", "OCC_DOW", "DIVISION", "PREMISES_TYPE",
                "LOCATION_TYPE", "BIKE_TYPE", "BIKE_COLOUR"]

X = df[num_features + cat_features]
y = df["TARGET"]

print("X (features):", X.shape)
print("y (target):  ", y.shape)


# %% Split into training and test sets

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print("Train:", X_train.shape, " Test:", X_test.shape)
print("\nRecovered in train:\n", y_train.value_counts())
print("\nRecovered in test:\n", y_test.value_counts())


# %% Preprocessing: fill missing values, scale numbers, one-hot encode categories

num_steps = Pipeline([
    ("fill",  SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

cat_steps = Pipeline([
    ("fill",   SimpleImputer(strategy="constant", fill_value="MISSING")),
    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)),
])

preprocess = ColumnTransformer([
    ("num", num_steps, num_features),
    ("cat", cat_steps, cat_features),
])

X_train_ready = preprocess.fit_transform(X_train)
print("Before:", X_train.shape, " After:", X_train_ready.shape)


# %% Handle the class imbalance

train = X_train.copy()
train["TARGET"] = y_train

majority = train[train["TARGET"] == 0]
minority = train[train["TARGET"] == 1]

# Up-sampling: repeat recovered bikes until both groups are the same size
minority_up = resample(minority, replace=True, n_samples=len(majority), random_state=42)
train_up = pd.concat([majority, minority_up])

X_train_up = train_up.drop(columns="TARGET")
y_train_up = train_up["TARGET"]

print("Before:\n", y_train.value_counts())
print("\nAfter up-sampling:\n", y_train_up.value_counts())

# The other approach, class weights, is set inside the models below (class_weight="balanced").


# %% Train the models

models = {}

# %% Logistic regression with class weights
models["LogReg (weights)"] = Pipeline([
    ("prep",  clone(preprocess)),
    ("model", LogisticRegression(class_weight="balanced", max_iter=2000)),
])
models["LogReg (weights)"].fit(X_train, y_train)
print("Trained: LogReg (weights)")

# %% Logistic regression with up-sampling
models["LogReg (up-sampled)"] = Pipeline([
    ("prep",  clone(preprocess)),
    ("model", LogisticRegression(max_iter=2000)),
])
models["LogReg (up-sampled)"].fit(X_train_up, y_train_up)
print("Trained: LogReg (up-sampled)")


# %% Decision tree with class weights
models["Tree (weights)"] = Pipeline([
    ("prep",  clone(preprocess)),
    ("model", DecisionTreeClassifier(class_weight="balanced", max_depth=6,
                                     min_samples_leaf=50, random_state=42)),
])
models["Tree (weights)"].fit(X_train, y_train)

# %% Decision tree with up-sampling
models["Tree (up-sampled)"] = Pipeline([
    ("prep",  clone(preprocess)),
    ("model", DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=42)),
])
models["Tree (up-sampled)"].fit(X_train_up, y_train_up)
print("Trained: both trees")

# %% Random forest with class weights
models["Random Forest (weights)"] = Pipeline([
    ("prep",  clone(preprocess)),
    ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                     class_weight="balanced_subsample",
                                     random_state=42, n_jobs=-1)),
])
models["Random Forest (weights)"].fit(X_train, y_train)
print("Trained: Random Forest")

# %% Draw the top of the decision tree

tree = models["Tree (weights)"]
plt.figure(figsize=(20, 8))
plot_tree(tree.named_steps["model"],
          max_depth=2,
          feature_names=tree.named_steps["prep"].get_feature_names_out(),
          class_names=["Stolen", "Recovered"],
          filled=True, fontsize=9)
plt.title("Decision tree - first 3 levels")
plt.savefig(os.path.join(PROJECT, "figures", "20_decision_tree.png"), dpi=150, bbox_inches="tight")
plt.show()


# %% Score every model on the test set
rows = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # probability of recovery
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    rows.append({
        "model":     name,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_prob),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    })

results = pd.DataFrame(rows).set_index("model").round(3)
print(results.sort_values("roc_auc", ascending=False))

# %% Confusion matrix for each model
cell_names = [["TN - correct stolen", "FP - false alarm"],
              ["FN - missed recovery", "TP - caught recovery"]]

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, (name, model) in zip(axes.ravel(), models.items()):
    disp = ConfusionMatrixDisplay.from_estimator(model, X_test, y_test,
                                                 display_labels=["Stolen", "Recovered"],
                                                 cmap="Blues", ax=ax, colorbar=False)
    # Label each box, e.g. "TP - caught recovery"
    for i in range(2):
        for j in range(2):
            count = disp.confusion_matrix[i, j]
            disp.text_[i, j].set_text(f"{cell_names[i][j]}\n{count:,}")
            disp.text_[i, j].set_fontsize(11)
    tp = disp.confusion_matrix[1, 1]
    total_rec = disp.confusion_matrix[1].sum()
    ax.set_title(f"{name}\ncaught {tp} of {total_rec} recovered", fontsize=12)
    ax.set_xlabel("What the model said")
    ax.set_ylabel("What really happened")
axes.ravel()[-1].axis("off")          # five models, six spaces
plt.tight_layout()
plt.savefig(os.path.join(FIG, "21_confusion_matrices.png"), dpi=150)
plt.show()

# %% ROC curves
plt.figure(figsize=(8, 7))
ax = plt.gca()
for name, model in models.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random guess (AUC = 0.5)")
ax.legend(loc="lower right")
plt.title("ROC curves - test set")
plt.savefig(os.path.join(FIG, "22_roc_curves.png"), dpi=150)
plt.show()

# %% Do the models still work when the bike cost is known?
has_cost = X_test["BIKE_COST"].notna().values

for name, model in models.items():
    prob = model.predict_proba(X_test)[:, 1]
    auc_all  = roc_auc_score(y_test, prob)
    auc_cost = roc_auc_score(y_test[has_cost], prob[has_cost])
    print(f"{name:25s}  AUC all test: {auc_all:.3f}   AUC when cost given: {auc_cost:.3f}")

# %% Compare cut-offs for the random forest
rf = models["Random Forest (weights)"]
rf_prob = rf.predict_proba(X_test)[:, 1]

rows = []
for t in [0.5, 0.4, 0.3, 0.25, 0.2, 0.15]:
    pred = (rf_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    rows.append({"threshold": t, "caught (TP)": tp, "missed (FN)": fn,
                 "false alarms (FP)": fp,
                 "recall": round(tp / (tp + fn), 2),
                 "precision": round(tp / max(tp + fp, 1), 3)})
print(pd.DataFrame(rows))


# %% Save the chosen model

THRESHOLD = 0.25  # chosen from the cut-off comparison above

bundle = {
    "model": models["Random Forest (weights)"],
    "threshold": THRESHOLD,
    "num_features": num_features,
    "cat_features": cat_features,
}
with open(os.path.join(PROJECT, "bike_model.pkl"), "wb") as f:
    pickle.dump(bundle, f)
print("Saved bike_model.pkl")

# Save 10 test rows (5 recovered, 5 stolen) for trying out the API
test_rows = X_test.copy()
test_rows["ACTUAL"] = y_test
samples = pd.concat([test_rows[test_rows["ACTUAL"] == 1].head(5),
                     test_rows[test_rows["ACTUAL"] == 0].head(5)])
samples.to_csv(os.path.join(PROJECT, "api_test_samples.csv"), index=False)

samples.drop(columns="ACTUAL").to_json(os.path.join(PROJECT, "api_test_samples.json"),
                                       orient="records", indent=2)
