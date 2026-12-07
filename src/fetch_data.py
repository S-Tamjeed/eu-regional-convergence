"""Download the Eurostat NUTS2 tables used in the project and save them as tidy CSVs.

Run from the project root:   python src/fetch_data.py
Every file lands in data/raw/. Re-running overwrites them with the latest Eurostat release,
and data/raw/download_log.csv records when each table was fetched.
"""
import itertools
import json
import pathlib
from datetime import datetime, timezone

import pandas as pd
import requests

BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"

# name -> (Eurostat table code, filters).  All are free, no key, no registration.
TABLES = {
    # GDP per inhabitant in purchasing power standards (PPS) - comparable across countries
    "gdp_pps_hab": ("nama_10r_2gdp", {"unit": "PPS_EU27_2020_HAB"}),
    # GDP per inhabitant in euro - the same thing without price-level correction
    "gdp_eur_hab": ("nama_10r_2gdp", {"unit": "EUR_HAB"}),
    # Employment rate, age 20-64, both sexes (Labour Force Survey)
    "emp_rate": ("lfst_r_lfe2emprt", {"sex": "T", "age": "Y20-64"}),
    # Youth (15-24) unemployment rate
    "youth_unemp": ("yth_empl_110", {"sex": "T", "age": "Y15-24", "unit": "PC"}),
    # Employment by broad sector (NACE Rev.2), thousands of persons, age 15-64
    "emp_sector": ("lfst_r_lfe2en2", {"sex": "T", "age": "Y15-64"}),
    # Population on 1 January
    "population": ("demo_r_d2jan", {"sex": "T", "age": "TOTAL", "unit": "NR"}),
}


def jsonstat_to_frame(js: dict) -> pd.DataFrame:
    """Turn a Eurostat JSON-stat 2.0 response into a long table (one row per value)."""
    dims = js["id"]
    cats = []
    for d in dims:
        idx = js["dimension"][d]["category"]["index"]
        cats.append(sorted(idx, key=idx.get))  # codes in position order
    values = js["value"]  # dict: flat position (as str) -> value
    rows = []
    for pos, combo in enumerate(itertools.product(*cats)):
        v = values.get(str(pos))
        if v is not None:
            rows.append((*combo, v))
    df = pd.DataFrame(rows, columns=[*dims, "value"])
    labels = js["dimension"]["geo"]["category"].get("label", {})
    df["geo_name"] = df["geo"].map(labels)
    return df


def fetch(code: str, filters: dict) -> pd.DataFrame:
    params = {"format": "JSON", "lang": "EN", **filters}
    r = requests.get(BASE + code, params=params, timeout=120)
    r.raise_for_status()
    return jsonstat_to_frame(json.loads(r.content.decode("utf-8")))


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    log = []
    for name, (code, filters) in TABLES.items():
        df = fetch(code, filters)
        # keep NUTS2 codes only: 2 letters + 2 characters (e.g. DE11, FR10). Countries are 2, NUTS1 is 3.
        df = df[df["geo"].str.len() == 4]
        df.to_csv(RAW / f"{name}.csv", index=False, encoding="utf-8")
        log.append({"name": name, "table": code, "filters": json.dumps(filters), "rows": len(df),
                    "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        print(f"{name:12s} {code:18s} {len(df):7d} rows")
    pd.DataFrame(log).to_csv(RAW / "download_log.csv", index=False)


if __name__ == "__main__":
    main()
