"""Prepare the found bikes for the Lost & Found Matcher and test how often it finds a lead."""
import os

import pandas as pd

from matcher import find_matches, prepare

PROJECT = os.path.dirname(os.path.abspath(__file__))
raw = pd.read_csv(os.path.join(PROJECT, "Bicycle_Thefts.csv"), low_memory=False)

# %% Bikes the police recorded as found, with no owner matched
found = prepare(raw[(raw["STATUS"] == "UNKNOWN") & (raw["PRIMARY_OFFENCE"] == "PROPERTY - FOUND")])
found.to_csv(os.path.join(PROJECT, "found_bikes.csv"), index=False)
print("Saved found_bikes.csv with", len(found), "found bikes")

# %% Example: search for one stolen bike
example = {"date": "2018-07-20", "make": "TREK", "colour": "BLK",
           "type": "MT", "division": "D14", "speed": 21}
print(find_matches(example, found)[["DATE", "DAYS_AFTER_THEFT", "MAKE", "BIKE_MODEL",
                                    "BIKE_COLOUR", "BIKE_TYPE", "BIKE_SPEED", "DIVISION", "SCORE"]])

# %% How often does a real stolen bike get a possible match?
stolen = prepare(raw[raw["STATUS"] == "STOLEN"]).sample(2000, random_state=42)

best = []
for _, bike in stolen.iterrows():
    matches = find_matches({"date": bike["DATE"], "make": bike["BIKE_MAKE"], "colour": bike["COLOUR"],
                            "type": bike["TYPE"], "division": bike["DIVISION"],
                            "speed": bike["BIKE_SPEED"]}, found)
    best.append(matches["SCORE"].max() if len(matches) else 0)
best = pd.Series(best)

for level, cut in [("Possible (60+)", 60), ("Strong (80+)", 80), ("Very strong (90+)", 90)]:
    print(f"{level:18s}: {(best >= cut).mean() * 100:.1f}% of stolen bikes have a candidate")
