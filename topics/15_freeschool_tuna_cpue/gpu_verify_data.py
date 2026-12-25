"""Verify exact channel definitions, coordinate mapping, and alignment with tuna_grounds.py."""
import csv
import io
import zipfile
from collections import Counter, defaultdict
import numpy as np

NPZ_PATH = "/Users/ijihun/.gemini/antigravity-cli/brain/7d6ad962-eb66-44cf-a4ce-b48f816fe61a/scratch/iotc/iotc_grid.npz"
ZIP_PATH = "/Users/ijihun/.gemini/antigravity-cli/brain/7d6ad962-eb66-44cf-a4ce-b48f816fe61a/scratch/iotc/IOTC-CE.zip"

grid = np.load(NPZ_PATH)["grid"]
print("grid shape:", grid.shape)
for ch in range(4):
    s = grid[:, ch].sum()
    nz = (grid[:, ch] > 0).sum()
    mx = grid[:, ch].max()
    print(f"Channel {ch}: sum={s:,.2f}, nonzero={nz:,}, max={mx:,.2f}")

# Parse IOTC-CE.zip to check exact mapping of FISHING_GROUND_CODE (7-digit CWP 1x1 code: '5' + quadrant + lat(2) + lon(3))
# In CWP 1x1 grid:
# Digit 0: '5' (1x1 deg)
# Digit 1: Quadrant: '1'=NE (lat>=0, lon>=0), '2'=SE (lat<0, lon>=0), '3'=SW, '4'=NW
# Digits 2-3: lat (00..89)
# Digits 4-6: lon (000..179)

school_types_ca = Counter()
school_types_ef = Counter()
effort_units = Counter()
lats, lons = set(), set()

ca_fs = defaultdict(float)
ca_ls = defaultdict(float)
ca_uncl = defaultdict(float)
ca_kor = defaultdict(float)
ca_tot = defaultdict(float)
ef_fhours = defaultdict(float)

# Also reproduce tuna_grounds.py exactly
tg_catch = defaultdict(Counter)
tg_korea = 0.0

def decode_cwp(code):
    q = code[1]
    lat = int(code[2:4])
    lon = int(code[4:7])
    # Indian Ocean: lon typically 20..120 E, lat typically -40..+30
    signed_lat = lat if q == "1" else (-1 - lat if q == "2" else None)
    return q, lat, lon, signed_lat

with zipfile.ZipFile(ZIP_PATH) as box:
    ca_name = next(n for n in box.namelist() if "-CA-" in n)
    ef_name = next(n for n in box.namelist() if "-EF-" in n)

    for r in csv.DictReader(io.TextIOWrapper(box.open(ca_name), "utf8")):
        yr = int(r["YEAR"])
        if r["FISHERY_GROUP_CODE"] == "PS" and r["CATCH_UNIT_CODE"] == "MT" and r["MONTH_START"] == r["MONTH_END"]:
            tons = float(r["CATCH"] or 0)
            if yr >= 2005:
                tg_korea += tons * (r["FLEET_CODE"] == "KOR")
            code = r["FISHING_GROUND_CODE"]
            if r["SPECIES_CODE"] in ("SKJ", "YFT", "BET") and code[0] == "5" and tons > 0:
                if yr >= 2005:
                    tg_catch[yr * 12 + int(r["MONTH_START"]) - 1][code] += tons
                if 1985 <= yr <= 2025:
                    t = (yr - 1985) * 12 + int(r["MONTH_START"]) - 1
                    st = r["CATCH_SCHOOL_TYPE_CODE"]
                    school_types_ca[st] += tons
                    q, lat, lon, slat = decode_cwp(code)
                    if slat is not None:
                        lats.add(slat)
                        lons.add(lon)
                    key = (t, code)
                    ca_tot[key] += tons
                    if st == "FS":
                        ca_fs[key] += tons
                    elif st == "LS":
                        ca_ls[key] += tons
                    else:
                        ca_uncl[key] += tons
                    if r["FLEET_CODE"] == "KOR":
                        ca_kor[key] += tons

    for r in csv.DictReader(io.TextIOWrapper(box.open(ef_name), "utf8")):
        yr = int(r["YEAR"])
        if r["FISHERY_GROUP_CODE"] == "PS" and r["MONTH_START"] == r["MONTH_END"] and 1985 <= yr <= 2025:
            code = r["FISHING_GROUND_CODE"]
            if code[0] == "5":
                eff = float(r["EFFORT"] or 0)
                eu = r["EFFORT_UNIT_CODE"]
                effort_units[eu] += eff
                school_types_ef[r["SCHOOL_TYPE_CODE"]] += eff
                if eu == "FHOURS" and eff > 0:
                    q, lat, lon, slat = decode_cwp(code)
                    if slat is not None:
                        lats.add(slat)
                        lons.add(lon)
                    t = (yr - 1985) * 12 + int(r["MONTH_START"]) - 1
                    ef_fhours[(t, code)] += eff

print("\nCA school types (MT, 1985-2025, SKJ/YFT/BET, 1x1):", dict(school_types_ca))
print("EF effort units (1985-2025, PS, 1x1):", dict(effort_units))
print("EF school types:", dict(school_types_ef))
print("Lat range:", min(lats), max(lats), "Lon range:", min(lons), max(lons))
print(f"Sums from CSV: FHOURS={sum(ef_fhours.values()):,.2f}, FS={sum(ca_fs.values()):,.2f}, LS={sum(ca_ls.values()):,.2f}, UNCL={sum(ca_uncl.values()):,.2f}, KOR={sum(ca_kor.values()):,.2f}")

# Check exact lat/lon indexing in grid (60, 80)
# Suppose lat_idx = slat - lat0, lon_idx = lon - lon0
for lat0 in range(-45, -15):
    for lon0 in range(20, 45):
        # test on a few high-value cells
        ok = True
        for (t, code), val in list(ca_fs.items())[:50]:
            _, _, lon, slat = decode_cwp(code)
            yi = slat - lat0
            xi = lon - lon0
            if not (0 <= yi < 60 and 0 <= xi < 80) or abs(grid[t, 1, yi, xi] - val) > 1e-2:
                ok = False
                break
        if ok:
            print(f"MATCHED coordinate offset! yi = signed_lat - ({lat0}), xi = lon - ({lon0})")

# Also check flipped y-axis: yi = lat_top - slat
for lat_top in range(15, 40):
    for lon0 in range(20, 45):
        ok = True
        for (t, code), val in list(ca_fs.items())[:50]:
            _, _, lon, slat = decode_cwp(code)
            yi = lat_top - slat
            xi = lon - lon0
            if not (0 <= yi < 60 and 0 <= xi < 80) or abs(grid[t, 1, yi, xi] - val) > 1e-2:
                ok = False
                break
        if ok:
            print(f"MATCHED flipped coordinate offset! yi = {lat_top} - signed_lat, xi = lon - ({lon0})")

# Print tuna_grounds.py output
sea = sorted({c for m in tg_catch if 2015 * 12 <= m < 2022 * 12 for c in tg_catch[m]})
test = [m for m in sorted(tg_catch) if m >= 2022 * 12]
pick = round(len(sea) * 0.05)
print(f"\ntuna_grounds.py reproduction: KOR>=2005={tg_korea/1e4:.1f}만t, test={len(test)} months, sea={len(sea)} cells, pick={pick}")
def caught(guess):
    best = {m: sorted(sea, key=lambda c: -guess(m)[c])[:pick] for m in test}
    return sum(tg_catch[m][c] for m in test for c in best[m]) / sum(tg_catch[m].total() for m in test)
def years(m):
    return sum((tg_catch[m - 12 * i] for i in range(1, 6)), Counter())
for how, guess in {
    "Last Month": lambda m: tg_catch[m - 1],
    "Last Year": lambda m: tg_catch[m - 12],
    "5-Yr Same Month": years,
    "Last Month + 5-Yr": lambda m: years(m) + Counter({c: 3 * x for c, x in tg_catch[m - 1].items()}),
    "Oracle": lambda m: tg_catch[m],
}.items():
    print(f"  {how:20s}: {caught(guess):.4f} ({caught(guess):.0%})")
