"""
generate_data.py
Creates a small, realistic MOCK dataset (saved as CSV files in ./data) for 6 campus buildings.
The raw files intentionally contain real-world problems:
  * different meter intervals (15-min vs 60-min)
  * missing readings and gaps
  * duplicate timestamps (exact + conflicting)
  * bad timestamps, negative readings
  * injected anomalies that the pipeline must discover
Run:  python generate_data.py
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
os.makedirs("data", exist_ok=True)

START, DAYS = "2026-09-01", 30
hours = pd.date_range(START, periods=DAYS * 24, freq="h")

# ---------------------------------------------------------------- buildings
buildings = pd.DataFrame([
    # id, name, type, area_sqm, meter interval (min)
    ("B01", "Science Block",     "Labs",        8000, 15),
    ("B02", "Central Library",   "Library",     6000, 60),
    ("B03", "Engineering Block", "Classrooms",  9000, 15),
    ("B04", "Hostel A",          "Residential", 7000, 60),
    ("B05", "Admin Building",    "Office",      4000, 15),
    ("B06", "Sports Complex",    "Sports",      5000, 60),
], columns=["building_id", "name", "type", "area_sqm", "meter_interval_min"])
buildings.to_csv("data/buildings.csv", index=False)

# ---------------------------------------------------------------- weather (hourly)
h = hours.hour.values
d = np.arange(len(hours)) / 24
temp = 29 + 5 * np.sin((h - 9) / 24 * 2 * np.pi) + 1.5 * np.sin(d / 5) + rng.normal(0, 0.6, len(hours))
hum = 70 - 15 * np.sin((h - 9) / 24 * 2 * np.pi) + rng.normal(0, 3, len(hours))
weather = pd.DataFrame({"timestamp": hours, "temp_c": temp.round(1), "humidity_pct": hum.round(0)})
weather.loc[rng.choice(len(weather), 25, replace=False), "temp_c"] = np.nan   # missing values
weather.to_csv("data/weather.csv", index=False)

# ---------------------------------------------------------------- room schedule
# building, room, day_of_week (0=Mon), start_hour, end_hour
rows = []
for b, rooms, start, end, days in [
    ("B01", 12, 9, 17, range(0, 5)), ("B02", 3, 8, 21, range(0, 6)),
    ("B03", 20, 9, 17, range(0, 5)), ("B04", 1, 0, 24, range(0, 7)),
    ("B05", 6, 9, 18, range(0, 5)), ("B06", 2, 6, 20, range(0, 7))]:
    for r in range(rooms):
        for dow in days:
            s = start + (r % 3 if b in ("B01", "B03") else 0)
            rows.append((b, f"{b}-R{r+1:02d}", dow, s, min(end, s + 6 if b in ("B01", "B03") else end)))
pd.DataFrame(rows, columns=["building_id", "room", "day_of_week", "start_hour", "end_hour"]).to_csv(
    "data/room_schedule.csv", index=False)

# ---------------------------------------------------------------- occupancy (hourly estimate)
profile = {  # peak people, weekday hour window
    "B01": (350, 9, 17), "B02": (400, 8, 21), "B03": (900, 9, 17),
    "B04": (600, 0, 24), "B05": (180, 9, 18), "B06": (120, 6, 20)}
occ = {}
for b, (peak, s, e) in profile.items():
    dow = hours.dayofweek.values
    inside = (hours.hour.values >= s) & (hours.hour.values < e)
    wk = np.where(dow < 5, 1.0, 0.25 if b != "B04" else 0.85)
    base = 0.9 if b == "B04" else 0.0
    o = peak * (inside * wk * 0.8 + (1 - inside) * (0.05 + base * 0.0)) * rng.uniform(0.85, 1.1, len(hours))
    if b == "B04":
        o = peak * np.where((hours.hour.values >= 22) | (hours.hour.values < 7), 0.9, 0.35) * rng.uniform(0.9, 1.05, len(hours))
    occ[b] = np.clip(o, 0, None).round(0)
occ_df = pd.DataFrame({"timestamp": np.tile(hours, 6),
                       "building_id": np.repeat(list(occ), len(hours)),
                       "occupancy_est": np.concatenate(list(occ.values()))})
occ_df.to_csv("data/occupancy.csv", index=False)

# ---------------------------------------------------------------- equipment inventory
equipment = pd.DataFrame([
    ("B01", "HVAC chiller",        2, 150), ("B01", "Fume hoods",       20, 3.5), ("B01", "Lab freezers", 12, 1.2),
    ("B02", "HVAC AHU",            3,  60), ("B02", "Lighting",          1, 45), ("B02", "Servers",       2, 6),
    ("B03", "HVAC chiller",        3, 160), ("B03", "Projectors",       30, 0.4), ("B03", "Workshop machines", 15, 7),
    ("B04", "Water heaters",       6,  15), ("B04", "Corridor lighting", 1, 30), ("B04", "Lifts",           4, 11),
    ("B05", "HVAC split units",   25,   3), ("B05", "Servers",          3, 6),   ("B05", "Lighting",       1, 20),
    ("B06", "Floodlights",        40, 1.0), ("B06", "Pool pumps",       4, 18),  ("B06", "HVAC AHU",       2, 55),
], columns=["building_id", "equipment", "count", "rated_kw_each"])
equipment.to_csv("data/equipment.csv", index=False)

# ---------------------------------------------------------------- "true" hourly consumption
cdd = np.clip(temp - 25, 0, None)
cfg = {  # base kW, per-occupant kW, per-CDD kW
    "B01": (110, 0.14, 7.5), "B02": (60, 0.10, 4.0), "B03": (70, 0.07, 9.5),
    "B04": (35, 0.05, 2.5), "B05": (22, 0.08, 2.2), "B06": (30, 0.12, 2.0)}
true = {}
for b, (base, k_occ, k_cdd) in cfg.items():
    kw = base + k_occ * occ[b] + k_cdd * cdd + rng.normal(0, base * 0.03, len(hours))
    true[b] = kw

# injected anomalies  (kW added)
def add(b, start, end, kw, mult=None):
    m = (hours >= start) & (hours < end)
    true[b] = true[b] + np.where(m, kw, 0) if mult is None else np.where(m, true[b] * mult, true[b])

add("B03", "2026-09-12 20:00", "2026-09-15 07:00", 130)       # HVAC left on over weekend (after hours)
add("B01", "2026-09-19 13:00", "2026-09-19 17:00", 260)       # short heavy spike (lab equipment fault)
add("B05", "2026-09-22 00:00", "2026-09-26 00:00", 28)        # base load creeping up
add("B06", "2026-09-08 02:00", "2026-09-08 06:00", 90)        # floodlights on at 2 AM
add("B04", "2026-09-17 19:00", "2026-09-17 22:00", 55)        # evening spike (water heaters stuck on)
add("B02", "2026-09-27 10:00", "2026-09-27 14:00", 0, mult=0.35)  # sudden drop (meter fault?)

# ---------------------------------------------------------------- raw meter file (messy)
frames = []
for _, r in buildings.iterrows():
    b, step = r.building_id, int(r.meter_interval_min)
    idx = pd.date_range(START, periods=DAYS * 24 * 60 // step, freq=f"{step}min")
    kw = np.interp(idx.astype("int64"), hours.astype("int64"), true[b])
    kwh = kw * step / 60 * rng.uniform(0.98, 1.02, len(idx))
    df = pd.DataFrame({"building_id": b, "timestamp": idx, "kwh": kwh.round(2)})

    # (1) random missing readings (~1.5 %)
    df = df.drop(df.sample(frac=0.015, random_state=1 + int(b[1:])).index)
    # (2) one longer outage per building (8 h)
    s = pd.Timestamp("2026-09-05") + pd.Timedelta(days=int(b[1:]) * 2, hours=3)
    df = df[~((df.timestamp >= s) & (df.timestamp < s + pd.Timedelta(hours=8)))]
    # (3) exact duplicates + conflicting duplicates
    df = pd.concat([df, df.sample(frac=0.01, random_state=7)])
    dup = df.sample(frac=0.005, random_state=9).copy()
    dup["kwh"] = (dup["kwh"] * rng.uniform(1.05, 1.3, len(dup))).round(2)
    df = pd.concat([df, dup])
    # (4) negative / sensor-error readings
    bad = df.sample(n=4, random_state=3).index
    df.loc[bad[:2], "kwh"] = -9.99
    frames.append(df)

raw = pd.concat(frames).sample(frac=1, random_state=5).reset_index(drop=True)
raw["timestamp"] = raw["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
# (5) a few unparsable timestamps
raw.loc[raw.sample(n=6, random_state=11).index, "timestamp"] = "not-a-date"
raw.to_csv("data/meter_readings_raw.csv", index=False)

# ---------------------------------------------------------------- maintenance events
pd.DataFrame([
    ("B03", "2026-09-10", "HVAC filter replacement",       "Routine",    "Scheduled preventive maintenance"),
    ("B03", "2026-09-12", "Chiller 2 controller reprogrammed", "Corrective", "BMS schedule edited by contractor"),
    ("B01", "2026-09-18", "Lab freezer compressor repair", "Corrective", "Compressor cycling issue reported"),
    ("B01", "2026-09-02", "Fume hood inspection",         "Routine",    "Annual airflow test"),
    ("B05", "2026-09-21", "Server room AC servicing",     "Routine",    "Quarterly service"),
    ("B06", "2026-09-07", "Floodlight timer replaced",     "Corrective", "Timer relay swapped"),
    ("B02", "2026-09-26", "Meter firmware update",         "IT",         "Smart meter firmware v2.3"),
    ("B04", "2026-09-15", "Water heater descaling",        "Routine",    "Half-yearly"),
], columns=["building_id", "date", "event", "type", "notes"]).to_csv("data/maintenance_events.csv", index=False)

print("Mock data written to ./data :", sorted(os.listdir("data")))