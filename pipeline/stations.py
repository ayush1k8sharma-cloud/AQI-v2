"""Clean station metadata.

The source `stations.csv` files 106 stations under state code "UN"
(unassigned). Two different problems hide there:

1. A real city with real coordinates whose state was simply never filled in
   (Aizawl, Gangtok, Shimla ...). Fixed with CITY_STATE below.
2. The "city" is actually the name of the State Pollution Control Board that
   runs the station (HSPCB = Haryana SPCB, PCBA = Pollution Control Board
   Assam ...). These stations also share one placeholder coordinate in the
   middle of India (22.687581, 79.370366). We can recover the state from the
   board, but not the city or the location, so the city is marked as
   unknown and the coordinates are removed (they would otherwise all pile
   up on one fake point on the map).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PLACEHOLDER_COORD = (22.687581, 79.370366)

STATE_CODES = {
    "AP": "Andhra Pradesh", "AS": "Assam", "BR": "Bihar", "CG": "Chhattisgarh",
    "DL": "Delhi", "GJ": "Gujarat", "HR": "Haryana", "JH": "Jharkhand",
    "KA": "Karnataka", "KL": "Kerala", "MH": "Maharashtra", "MP": "Madhya Pradesh",
    "OR": "Odisha", "PB": "Punjab", "RJ": "Rajasthan", "TG": "Telangana",
    "TN": "Tamil Nadu", "UP": "Uttar Pradesh", "WB": "West Bengal",
}

# Pollution-control boards used as a "city" name -> the state they belong to.
BOARD_STATE = {
    "HSPCB": "Haryana", "KSPCB": "Karnataka", "RSPCB": "Rajasthan",
    "MPCB": "Maharashtra", "UPPCB": "Uttar Pradesh", "BSPCB": "Bihar",
    "MPPCB": "Madhya Pradesh", "OSPCB": "Odisha", "WBPCB": "West Bengal",
    "TNPCB": "Tamil Nadu", "APPCB": "Andhra Pradesh", "CECB": "Chhattisgarh",
    "PPCB": "Punjab", "GPCB": "Gujarat", "PPCC": "Puducherry", "PCBA": "Assam",
}

# Operators that are not tied to one state: state cannot be recovered.
UNKNOWN_OPERATORS = {"IMD", "NTPC", "GLENMARK"}
# Other agency abbreviations used as a city name
OTHER_AGENCIES = {"JMC"}

# Real cities that were left without a state.
CITY_STATE = {
    "Chandigarh": "Chandigarh", "Agartala": "Tripura", "Palampur": "Himachal Pradesh",
    "Shimla": "Himachal Pradesh", "Rudrapur": "Uttarakhand", "Haldwani": "Uttarakhand",
    "Dehradun": "Uttarakhand", "Rishikesh": "Uttarakhand", "Srinagar": "Jammu & Kashmir",
    "Shillong": "Meghalaya", "Aizawl": "Mizoram", "Naharlagun": "Arunachal Pradesh",
    "Silvassa": "Dadra & Nagar Haveli and Daman & Diu", "Gangtok": "Sikkim",
    "Imphal": "Manipur", "MANIPUR": "Manipur",
}

UNASSIGNED = "Unassigned"


def clean_stations(raw: pd.DataFrame) -> pd.DataFrame:
    s = raw.copy()
    s["state"] = s["state_code"].map(STATE_CODES)
    s["state_source"] = np.where(s["state"].notna(), "source file", None)
    s["location_known"] = True

    un = s["state_code"].eq("UN")
    city = s["city"].astype(str).str.strip()

    is_board = un & city.isin(BOARD_STATE)
    s.loc[is_board, "state"] = city[is_board].map(BOARD_STATE)
    s.loc[is_board, "state_source"] = "pollution board name"
    s.loc[is_board, "city"] = "Unknown city (" + city[is_board] + " network)"

    is_city = un & city.isin(CITY_STATE)
    s.loc[is_city, "state"] = city[is_city].map(CITY_STATE)
    s.loc[is_city, "state_source"] = "city name"
    s.loc[is_city & city.eq("MANIPUR"), "city"] = "Imphal"

    is_op = un & city.isin(UNKNOWN_OPERATORS)
    s.loc[is_op, "city"] = "Unknown city (" + city[is_op] + ")"

    # Stations in a known state whose "city" is also just an agency name
    # (e.g. PB02 = "PPCB"): keep state and coordinates, but the city is unknown.
    agency = ~un & city.isin(set(BOARD_STATE) | UNKNOWN_OPERATORS | OTHER_AGENCIES)
    s.loc[agency, "city"] = "Unknown city (" + city[agency] + " network)"
    # all-caps city names (PUNE, AHMEDABAD) -> normal case
    caps = s["city"].astype(str).str.fullmatch(r"[A-Z ]{4,}") & ~agency & ~un
    s.loc[caps, "city"] = s.loc[caps, "city"].str.title()

    s["state"] = s["state"].fillna(UNASSIGNED)
    s["state_source"] = s["state_source"].fillna("not recoverable")

    placeholder = np.isclose(s["latitude"], PLACEHOLDER_COORD[0]) & np.isclose(
        s["longitude"], PLACEHOLDER_COORD[1]
    )
    s.loc[placeholder, "location_known"] = False
    geo_cols = ["latitude", "longitude", "elevation_m", "topo_complexity",
                "coastal_proximity", "valley_factor"]
    s.loc[placeholder, geo_cols] = np.nan

    # Some codes appear twice with different details (e.g. UN01 is listed as
    # both RSPCB and APPCB). We cannot tell which is right, so we don't guess.
    dup = s["station_code"].duplicated(keep=False)
    s.loc[dup, "state"] = UNASSIGNED
    s.loc[dup, "state_source"] = "conflicting records"
    s.loc[dup, "city"] = "Unknown city (conflicting records)"
    s.loc[dup, "location_known"] = False
    s.loc[dup, geo_cols] = np.nan
    s = s.drop_duplicates("station_code")

    keep = ["station_code", "city", "state", "state_source", "location_known",
            *geo_cols]
    return s[keep].reset_index(drop=True)


def unknown_station(code: str) -> dict:
    """Metadata row for a data file that has no entry in stations.csv."""
    return {"station_code": code, "city": "Unknown city", "state": UNASSIGNED,
            "state_source": "not recoverable", "location_known": False}
