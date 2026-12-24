"""Explore and chart Toronto Police bicycle theft data."""

# %% Setup
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid")

PROJECT = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(PROJECT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

def show(name):
    """Save the current graph into figures/ and display it in the Plots pane."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), dpi=150)
    plt.show()
    plt.close("all")

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# %% Load the data
df = pd.read_csv(os.path.join(PROJECT, "Bicycle_Thefts.csv"), low_memory=False)
df.columns = df.columns.str.strip().str.upper()

print("Shape (rows, columns):", df.shape)
print("\nColumn names:\n", df.columns.values)
print("\nFirst 5 rows:\n", df.head())

print("\nOccurrence years:", df["OCC_YEAR"].min(), "to", df["OCC_YEAR"].max())
print("Report years:    ", df["REPORT_YEAR"].min(), "to", df["REPORT_YEAR"].max())
print("\nThefts per OCC_YEAR:\n", df["OCC_YEAR"].value_counts().sort_index())
# Some thefts were reported years after they happened, so a few occurrence years are very old.


# %% Describe every column
summary = pd.DataFrame({
    "dtype":     df.dtypes.astype(str),
    "non_null":  df.notnull().sum(),
    "missing":   df.isnull().sum(),
    "missing_%": (df.isnull().mean() * 100).round(2),
    "unique":    df.nunique()
})
print(summary)


# %% Ranges and categories
print(df.describe().T)

text_cols = df.select_dtypes(exclude="number").columns
for c in text_cols:
    if df[c].nunique() <= 30:
        print(f"\n--- {c} ({df[c].nunique()} unique) ---")
        print(df[c].value_counts().head(10))


# %% Target variable: STATUS
print(df["STATUS"].value_counts())
print("\nPercent:\n", (df["STATUS"].value_counts(normalize=True) * 100).round(2))

df["RECOVERED"] = (df["STATUS"] == "RECOVERED").astype(int)   # 1 = recovered, 0 = not
# Only about 1% of bikes are recovered, so accuracy alone would be misleading:
# always predicting "not recovered" would score about 99%.


# %% Bike cost by status
print("Mean cost:  ", round(df["BIKE_COST"].mean(), 2))
print("Median cost:", round(df["BIKE_COST"].median(), 2))

print(df.groupby("STATUS").aggregate({"BIKE_COST": "mean",
                                      "BIKE_SPEED": "mean",
                                      "OCC_HOUR": "median"}))
# The mean is well above the median because a few very expensive bikes skew it.


# %% Recovery rate by premises and bike type
print(pd.crosstab(df["PREMISES_TYPE"], df["STATUS"]))
print(pd.crosstab(df["PREMISES_TYPE"], df["STATUS"], normalize="index").round(3))

print(pd.crosstab(df["BIKE_TYPE"], df["STATUS"], normalize="index").round(3))


# %% Correlations between numeric columns
num_cols = ["OCC_YEAR", "OCC_DAY", "OCC_DOY", "OCC_HOUR",
            "REPORT_YEAR", "REPORT_DAY", "REPORT_DOY", "REPORT_HOUR",
            "BIKE_SPEED", "BIKE_COST", "LONG_WGS84", "LAT_WGS84", "RECOVERED"]
corr = df[num_cols].corr()
print(corr["RECOVERED"].sort_values(ascending=False))
# No numeric column is strongly correlated with recovery. The OCC_ and REPORT_ year
# columns are nearly identical, so only one set is needed for modelling.


# %% Chi-square tests: is each category related to recovery?
# A p-value below 0.05 suggests a relationship.
for c in ["PREMISES_TYPE", "LOCATION_TYPE", "BIKE_TYPE", "OCC_MONTH", "OCC_DOW",
          "DIVISION", "PRIMARY_OFFENCE"]:
    chi2, p, dof, expected = chi2_contingency(pd.crosstab(df[c], df["RECOVERED"]))
    print(f"{c:18s} chi2 = {chi2:10.1f}   p-value = {p:.4f}")


# %% Missing values
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("Missing count:\n", missing)
print("\nMissing %:\n", (missing / len(df) * 100).round(2))

missing.plot(kind="barh", figsize=(8, 4), title="Missing values per column")
show("01_missing_values")


# %% Hidden missing values
# UK, UNKNOWN, OJ and NSA are codes for unknown or unusable values.
print("BIKE_COST = 0:  ", (df["BIKE_COST"] == 0).sum())
print("BIKE_SPEED = 0: ", (df["BIKE_SPEED"] == 0).sum())
print("Lat/Long = 0:   ", ((df["LAT_WGS84"] == 0) | (df["LONG_WGS84"] == 0)).sum())
for c in text_cols:
    n = df[c].astype(str).str.upper().isin(["UNKNOWN", "UK", "OJ", "NSA", "", "NAN"]).sum()
    if n:
        print(f"{c}: {n} 'unknown'-type values")


# %% Cost outliers (IQR rule)
Q1, Q3 = df["BIKE_COST"].quantile([0.25, 0.75])
IQR = Q3 - Q1
low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
outliers = df[(df["BIKE_COST"] < low) | (df["BIKE_COST"] > high)]
print(f"Q1 = {Q1}, Q3 = {Q3}, IQR = {IQR}")
print(f"Outlier limits: below {low} or above {high}")
print("Number of BIKE_COST outliers:", len(outliers))
print("Max BIKE_COST:", df["BIKE_COST"].max())


# %% Charts

# Bike status
sns.countplot(x="STATUS", data=df); plt.title("Bike status")
show("02_status")

# Thefts per year, from 2014 because earlier records are rare late reports
df[df["OCC_YEAR"] >= 2014]["OCC_YEAR"].value_counts().sort_index().plot(
    kind="bar", title="Thefts per year (2014+)")
show("03_per_year")

# Thefts by month
df["OCC_MONTH"].value_counts().reindex(MONTHS).plot(kind="bar", title="Thefts by month")
show("04_per_month")

# Theft hour
df["OCC_HOUR"].plot(kind="hist", bins=24, title="Distribution of theft hour")
show("05_hour_hist")

# Day of week
df["OCC_DOW"].str.strip().value_counts().reindex(DAYS).plot(kind="bar", title="Thefts by day of week")
show("06_day_of_week")

# Premises type
df["PREMISES_TYPE"].value_counts().plot(kind="barh", title="Thefts by premises type")
show("07_premises")

# Top 10 neighbourhoods
df["NEIGHBOURHOOD_158"].value_counts().head(10).plot(kind="barh", title="Top 10 neighbourhoods")
show("08_neighbourhoods")

# Top 10 bike types (MT = mountain, RG = regular)
df["BIKE_TYPE"].value_counts().head(10).plot(kind="barh", title="Top 10 bike types")
show("09_bike_type")

# Bike cost, without the top 1% so the shape is readable
cost_ok = df[(df["BIKE_COST"] > 0) & (df["BIKE_COST"] < df["BIKE_COST"].quantile(0.99))]
cost_ok["BIKE_COST"].plot(kind="hist", bins=50, title="Distribution of bike cost")
show("10_cost_hist")

# Bike cost by status, on a log scale
sns.boxplot(x="STATUS", y="BIKE_COST", data=df[df["BIKE_COST"] > 0]); plt.yscale("log")
plt.title("Bike cost by status (log scale)")
show("11_cost_boxplot")

# Recovery rate by premises type
df.groupby("PREMISES_TYPE")["RECOVERED"].mean().mul(100).sort_values().plot(
    kind="barh", title="Recovery rate (%) by premises type")
show("12_recovery_by_premises")

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=True, fmt=".2f")
plt.title("Correlation heatmap")
show("13_corr_heatmap")

# Map of thefts, without records that have a location of zero
loc = df[(df["LAT_WGS84"] != 0) & (df["LONG_WGS84"] != 0)].dropna(subset=["LAT_WGS84", "LONG_WGS84"])
plt.figure(figsize=(8, 8))
plt.scatter(loc["LONG_WGS84"], loc["LAT_WGS84"], s=1, alpha=0.3, label="Not recovered")
rec = loc[loc["RECOVERED"] == 1]
plt.scatter(rec["LONG_WGS84"], rec["LAT_WGS84"], s=4, c="red", label="Recovered")
plt.legend(); plt.title("Theft locations in Toronto")
show("14_map")


# Recovery rate by type of police record
offence = df.groupby(df["PRIMARY_OFFENCE"].str.strip())["RECOVERED"].agg(["mean", "count"])
picks = {"POSSESSION PROPERTY OBC UNDER": "Possession of stolen property",
         "FTC PROBATION ORDER": "Breach of probation",
         "PROPERTY - FOUND": "Found property",
         "B&E": "Break and enter",
         "THEFT UNDER": "Theft under $5,000",
         "THEFT UNDER - BICYCLE": "Bicycle theft under $5,000"}
rates = offence.loc[list(picks), "mean"].mul(100).rename(index=picks).sort_values()
plt.figure(figsize=(9, 5))
ax = plt.gca()
bars = ax.barh(rates.index, rates.values)
ax.bar_label(bars, fmt="%.1f%%", padding=4)
ax.set_xlim(0, 52); ax.grid(False)
ax.set_xlabel("Bikes recovered (%)")
ax.set_title("Recovery depends on how police came across the bike")
show("15_recovery_by_offence")


# %% What sets UNKNOWN records apart from STOLEN ones?
su_df = df[df["STATUS"].isin(["STOLEN", "UNKNOWN"])].copy()
su_df["UNKNOWN_FLAG"] = (su_df["STATUS"] == "UNKNOWN").astype(int)

# Flags for information missing from the record
su_df["COST_MISSING"]   = su_df["BIKE_COST"].isnull().astype(int)
su_df["COLOUR_MISSING"] = su_df["BIKE_COLOUR"].isnull().astype(int)

print(su_df.shape)
print(su_df["UNKNOWN_FLAG"].value_counts())


su_cols = [c for c in num_cols if c != "RECOVERED"] + ["COST_MISSING", "COLOUR_MISSING"]
su_corr = su_df[su_cols + ["UNKNOWN_FLAG"]].corr()["UNKNOWN_FLAG"].drop("UNKNOWN_FLAG")
su_corr = su_corr.sort_values(key=abs, ascending=False).round(3)
print(su_corr)

plt.figure(figsize=(8, 5))
su_corr.sort_values().plot(kind="barh")
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Correlation with UNKNOWN (vs STOLEN)")
plt.xlabel("Pearson correlation"); show("19_corr_unknown_vs_stolen")


# %% How were bikes recovered?
def pathway(offence):
    """Group a police offence into the way the bike came to light."""
    o = str(offence).upper()
    if o.startswith("PROPERTY - FOUND") or o.startswith("PROPERTY - RECOVERED"):
        return "Found / handed in"
    if any(k in o for k in ["POSSESSION", "TRAFFICKING", "FTC", "DRUG", "ROBBERY",
                            "ASSAULT", "TRESPASS", "MISCHIEF", "FEDERAL", "WEAPON"]):
        return "Police enforcement"
    return "Regular theft report"

df["PATHWAY"] = df["PRIMARY_OFFENCE"].apply(pathway)

# Recovery rate in each pathway
print(pd.crosstab(df["PATHWAY"], df["STATUS"], margins=True))
print((pd.crosstab(df["PATHWAY"], df["STATUS"], normalize="index") * 100).round(1))

# Share of all recovered bikes that came through each pathway
rec = df[df["STATUS"] == "RECOVERED"]
share = rec["PATHWAY"].value_counts(normalize=True).mul(100).round(1)
print("\nShare of recovered bikes by pathway (%):\n", share)

# What the recovered bikes in each pathway look like
profile = rec.groupby("PATHWAY").agg(
    bikes=("PATHWAY", "size"),
    median_cost=("BIKE_COST", "median"),
    pct_cost_missing=("BIKE_COST", lambda s: round(s.isnull().mean() * 100, 1)),
    top_premises=("PREMISES_TYPE", lambda s: s.mode()[0]),
    top_division=("DIVISION", lambda s: s.mode()[0]),
)
print("\n", profile)

print("\nPremises type of recovered bikes, % within each pathway:")
print(pd.crosstab(rec["PREMISES_TYPE"], rec["PATHWAY"], normalize="columns").mul(100).round(1))

share.sort_values().plot(kind="barh", figsize=(7, 3))
plt.xlabel("% of recovered bikes"); plt.title("How were recovered bikes recovered?")
show("24_recovery_pathways")
