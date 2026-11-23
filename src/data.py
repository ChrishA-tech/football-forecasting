"""Load real English Premier League results (football-data.co.uk via the open `datasets/football-datasets` mirror)."""
import glob, os, pandas as pd
COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST", "HC", "AC"]

def load(d=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "e0_*.csv"))):
        code = os.path.basename(f)[3:7]                      # e0_2223.csv -> 2223
        x = pd.read_csv(f)[COLS]; x["season"] = 2000 + int(code[:2]); out.append(x)
    df = pd.concat(out, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "HomeTeam"]).reset_index(drop=True)
    df["y"] = df["FTR"].map({"H": 0, "D": 1, "A": 2})
    assert df[COLS].notna().all().all(), "missing values in source data"
    df["mid"] = range(len(df))
    return df
