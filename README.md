# Toronto Bicycle Theft: Which Stolen Bikes Are Recovered?

Only about 1 in 100 bikes reported stolen in Toronto is recovered. This project uses 41,411 Toronto Police records to find out what the recovered ones have in common, then helps owners search the bikes police have already found.

Built by Group 6, a team of three, for COMP309 (Data Warehousing and Predictive Analytics) at Centennial College, Fall 2026.

## Lost & Found Matcher

Police recorded 404 found bikes with no owner matched. Enter a stolen bike's details, and the matcher ranks the closest ones found in the next 90 days.

![The Lost & Found Matcher showing ranked possible matches](figures/matcher.png)

Each match is scored out of 100: colour 30, type 25, make 25, police division 10 and gears 10. In a test on 2,000 stolen bikes, 9% had a possible match (60 or more) and 1.7% had a strong one (80 or more). The data has no serial numbers, so a match is a lead to check with police, not proof.

It uses scoring rules instead of machine learning, because the data never links a found bike to its owner, so there is nothing to train on.

## What we found

![Recovery rate by type of police record](figures/15_recovery_by_offence.png)

- **How police came across the bike makes the biggest difference.** Bikes linked to a possession of stolen property case were recovered 45% of the time (34 of 76 records). For ordinary bicycle theft reports it was 0.6%. Ordinary theft reports still account for about 70% of all recoveries, because there are so many of them.
- **The type of bike matters far less.** Recovery rates for the common bike types stay between about 0.5% and 2%.
- **Theft is seasonal.** It peaks in July, with more than six times as many records as February.
- **Bad GPS values can mislead you.** 369 records have a location of zero. Leaving them in creates a false, near-perfect correlation (-1.00) between latitude and longitude. Without them it is 0.26.

![Thefts by month](figures/04_per_month.png)

## My part

I did most of the work on this project: cleaning and exploring the data, visualizing it in Python and Power BI, training and comparing the models, building the Flask API and web pages, and creating the Lost & Found Matcher.

## The prediction model

I trained and compared five models on 2014-2018 records to estimate whether a stolen bike will be recovered. The type of police record was left out on purpose, because it is often only known after the bike turns up.

The random forest did best, with an ROC AUC of 0.69 (0.5 is a random guess). At the chosen cut-off it caught 29 of the 47 recovered bikes in the test set, but with 1,135 false alarms. It can rank bikes against each other, but it is not accurate enough to act on.

## Run it

Requires Python 3.

```
pip install -r requirements.txt
python data_exploration.py
python data_modelling.py
python app.py
```

Run `data_modelling.py` before `app.py`, because it creates the model file. Then open http://localhost:5000/match for the matcher or http://localhost:5000/form for the prediction form.

## Files

| File | What it does |
| --- | --- |
| `data_exploration.py` | Checks, explores and charts the data |
| `data_modelling.py` | Cleans the data, then trains and compares the models |
| `build_matcher.py` | Prepares the found bikes and tests the matcher |
| `matcher.py` | The matching rules |
| `app.py` | Flask app: prediction API, prediction form and matcher page |
| `api_test_samples.json` | Ten example bikes for testing the API |
| `figures/` | Charts created by the scripts |

## Data

Bicycle Thefts dataset, Toronto Police Service Public Safety Data Portal, used under the Open Government Licence. Locations are offset to the nearest intersection to protect privacy.
