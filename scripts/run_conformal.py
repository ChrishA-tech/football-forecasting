"""Interval calibration check. Half-width is calibrated on 2015-2019 and 2021 team-seasons only (the same seasons used to tune
sigma), then coverage is measured on the 2022-2024 test seasons. Run after src/report.py. Writes results/conformal.json."""
import sys, json
sys.path.insert(0, "src")
from data import load; from simulate import conformal_coverage
r = json.load(open("results/results.json")); sig = json.load(open("results/simulation.json"))["sigma"]
out = conformal_coverage(load(), r["dc_halflife"], r["dc_reg"], sig, [2015, 2016, 2017, 2018, 2019, 2021], r["seasons"])
json.dump(out, open("results/conformal.json", "w"), indent=2); print(json.dumps(out, indent=1))
