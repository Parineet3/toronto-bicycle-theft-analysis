"""Lost & Found Matcher: rank found bikes by how closely they match a stolen one."""
import numpy as np
import pandas as pd

# Codes from the Toronto Police bike theft code sheet
MAKE_CODES = {
    "AQUI": "AQUILA", "ARGO": "ARGON 18", "BARL": "BARLETTA", "BASS": "BASSO",
    "BIAN": "BIANCHI", "BROD": "BRODIE", "CANN": "CANNONDALE", "CARR": "CARRERA",
    "CC": "CCM", "CERV": "CERVELO", "COLN": "COLNAGO", "CUBE": "CUBE",
    "DEVI": "DEVINCI", "DIAM": "DIAMONDBACK", "ELEC": "ELECTRA", "EM": "EMMO",
    "FELT": "FELT", "FUJI": "FUJI", "GARY": "GARY FISHER", "GI": "GIANT",
    "GT": "GT", "HARO": "HARO", "HUFF": "HUFFY", "HUSK": "HUSKY",
    "INFI": "INFINITY", "IRON": "IRON HORSE", "JAMI": "JAMIS", "KHS": "KHS",
    "KLEI": "KLEIN", "KONA": "KONA", "LAPI": "LAPIERRE", "LEMO": "LEMOND",
    "LITE": "LITE SPEED", "LOUI": "LOUIS GARNEAU", "MARI": "MARIN", "MERI": "MERIDA",
    "MIEL": "MIELE", "MIKA": "MIKADO", "MILL": "MILLENNIUM", "MONG": "MONGOOSE",
    "NAKA": "NAKAMURA", "NEXT": "NEXT", "NO": "NORCO", "OPUS": "OPUS",
    "ORYX": "ORYX", "PEUG": "PEUGEOT", "PINA": "PINARELLO", "PIVO": "PIVOT",
    "PROT": "PROTOUR", "RA": "RALEIGH", "REDL": "REDLINE", "ROCK": "ROCKY MOUNTAIN",
    "SANT": "SANTA CRUZ", "SC": "SCHWINN", "SCOT": "SCOTT", "SE": "SPECIALIZED",
    "SPOR": "SPORTEK", "SU": "SUPERCYCLE", "SUN": "SUN", "SURL": "SURLY",
    "TECH": "TECH TEAM", "THIN": "THIN BLUE LINE", "TR": "TREK", "TRUE": "TRUE NORTH",
    "TURC": "TURCO", "VAGA": "VAGABOND", "VELO": "VELO SPORT", "YETI": "YETI",
}
UNKNOWN_MAKES = {"OT", "OTHER", "UK", "UNKNOWN", "UNKNOWN MAKE", "NAN", ""}

COLOURS = {"BGE": "Beige", "BLK": "Black", "BLU": "Blue", "BRZ": "Bronze", "BRN": "Brown",
           "CPR": "Copper", "CRM": "Cream / Ivory", "DBL": "Dark blue", "DGR": "Dark green",
           "GLD": "Gold", "GRY": "Gray", "GRN": "Green", "LBL": "Light blue",
           "LGR": "Light green", "MRN": "Maroon", "MUL": "Multi-colour", "ONG": "Orange",
           "OTH": "Other", "PNK": "Pink", "PLE": "Purple", "RED": "Red",
           "SIL": "Silver", "TAN": "Tan", "TRQ": "Turquoise", "WHI": "White", "YEL": "Yellow"}


def clean_make(make):
    """Turn a code like 'GI' into 'GIANT'; return None if the make is unknown."""
    m = str(make).strip().upper()
    if m in UNKNOWN_MAKES:
        return None
    return MAKE_CODES.get(m, m)


def prepare(bikes):
    """Clean the date, make, colour and type so bikes can be compared fairly."""
    bikes = bikes.copy()
    bikes["DATE"] = pd.to_datetime(bikes["OCC_DATE"], format="%m/%d/%Y %I:%M:%S %p").dt.normalize()
    bikes["MAKE"] = bikes["BIKE_MAKE"].map(clean_make)
    bikes["COLOUR"] = bikes["BIKE_COLOUR"].astype(str).str[:3].str.upper().replace({"NAN": None})
    bikes["TYPE"] = bikes["BIKE_TYPE"].replace({"UNKNOWN": None, "UK": None})
    return bikes


def load_found(path):
    """Load found_bikes.csv, which build_matcher.py creates."""
    found = pd.read_csv(path, low_memory=False)
    found["DATE"] = pd.to_datetime(found["DATE"])
    return found


def find_matches(bike, found, days=90, top=5, min_score=0):
    """
    Score every found bike against one stolen bike, out of 100.
    Details the owner doesn't know ("UNKNOWN" or empty) are simply skipped.
    Returns the closest `top` bikes found 0-`days` days after the theft.
    """
    theft_date = pd.to_datetime(bike["date"])
    make = clean_make(bike.get("make"))
    colour = str(bike.get("colour") or "").upper()[:3]
    btype = bike.get("type")
    division = bike.get("division")
    speed = bike.get("speed")

    c = found[(found["DATE"] >= theft_date) &
              (found["DATE"] <= theft_date + pd.Timedelta(days=days))].copy()

    score = np.zeros(len(c))
    if colour and colour not in ("UNK", "UK"):
        score += np.where(c["COLOUR"] == colour, 30, 0)
    if btype and btype != "UNKNOWN":
        score += np.where(c["TYPE"] == btype, 25, 0)
    if make is not None:
        score += np.where(c["MAKE"] == make, 25, 0)
    if division and division != "UNKNOWN":
        score += np.where(c["DIVISION"] == division, 10, 0)
    if speed:
        score += np.where((c["BIKE_SPEED"] - float(speed)).abs() <= 1, 10, 0)

    c["SCORE"] = score
    c["DAYS_AFTER_THEFT"] = (c["DATE"] - theft_date).dt.days
    c = c[c["SCORE"] >= min_score]
    return c.sort_values(["SCORE", "DAYS_AFTER_THEFT"], ascending=[False, True]).head(top)
