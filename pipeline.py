"""
pipeline.py
Cleans + reconciles the raw files, computes summary measures, detects anomalies,
stores everything in SQLite (energy.db) and writes report files to ./reports.
Run:  python pipeline.py
"""
import os
import sqlite3
import numpy as np
import pandas as pd

DATA, REPORTS, DB = "data", "reports", "energy.db"
TARIFF_INR_PER_KWH = 8.0        # assumed campus tariff
CO2_KG_PER_KWH = 0.82           # assumed grid emission factor (India)
Z_THRESHOLD = 4.0               # robust z-score limit for "unusual"
MIN_EXCESS_PCT = 0.08           # ignore deviations smaller than 8 % of expected
MIN_EVENT_KWH = 10              # ignore tiny events (< 10 kWh total deviation)
MAX_GAP_FILL_H = 3              # interpolate gaps up to 3 h, longer stay missing
os.makedirs(REPORTS, exist_ok=True)


# =============================================================== 1. LOAD + CLEAN RAW
def clean_raw(bld):
    raw = pd.read_csv(f"{DATA}/meter_readings_raw.csv")
    raw["raw_row"] = np.arange(len(raw))
    raw["ts"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    raw["issue"] = "ok"

    valid = raw.ts.notna()
    raw.loc[~valid, "issue"] = "bad_timestamp"
    raw.loc[valid & raw.duplicated(["building_id", "ts", "kwh"]), "issue"] = "exact_duplicate"
    raw.loc[(raw.issue == "ok") & (raw.kwh < 0), "issue"] = "negative_reading"
    still = raw.issue == "ok"
    conflict = still & raw[still].duplicated(["building_id", "ts"], keep=False).reindex(raw.index, fill_value=False)
    raw.loc[conflict, "issue"] = "conflicting_duplicate"

    quality = raw.groupby(["building_id", "issue"]).size().unstack(fill_value=0)
    keep = raw[raw.issue.isin(["ok", "conflicting_duplicate"])]
    # conflicting duplicates -> average the values at the same timestamp
    keep = keep.groupby(["building_id", "ts"], as_index=False).kwh.mean()
    return raw, keep, quality


def to_hourly(keep, bld, start, end):
    """Reconcile 15-min and 60-min meters onto one hourly grid (kWh per hour)."""
    keep = keep.merge(bld[["building_id", "meter_interval_min"]], on="building_id")
    keep["kw"] = keep.kwh * 60 / keep.meter_interval_min        # convert interval energy -> average power
    keep["ts_hour"] = keep.ts.dt.floor("h")
    h = keep.groupby(["building_id", "ts_hour"]).agg(kwh=("kw", "mean"), n_readings=("kw", "size")).reset_index()

    grid = pd.MultiIndex.from_product([bld.building_id, pd.date_range(start, end, freq="h")],
                                      names=["building_id", "ts_hour"])
    h = h.set_index(["building_id", "ts_hour"]).reindex(grid).reset_index().rename(columns={"ts_hour": "ts"})
    h["n_readings"] = h.n_readings.fillna(0).astype(int)
    h["gap"] = h.kwh.isna()

    out = []
    for b, g in h.groupby("building_id"):
        g = g.copy()
        g["kwh"] = g.kwh.interpolate(limit=MAX_GAP_FILL_H, limit_area="inside")
        out.append(g)
    h = pd.concat(out, ignore_index=True)
    h["imputed"] = h.gap & h.kwh.notna()
    h["missing"] = h.kwh.isna()
    return h.drop(columns="gap")


# =============================================================== 2. ENRICH
def enrich(h):
    w = pd.read_csv(f"{DATA}/weather.csv", parse_dates=["timestamp"]).rename(columns={"timestamp": "ts"})
    w[["temp_c", "humidity_pct"]] = w[["temp_c", "humidity_pct"]].interpolate(limit=6, limit_direction="both")
    occ = pd.read_csv(f"{DATA}/occupancy.csv", parse_dates=["timestamp"]).rename(columns={"timestamp": "ts"})
    sch = pd.read_csv(f"{DATA}/room_schedule.csv")

    h = h.merge(w, on="ts", how="left").merge(occ, on=["building_id", "ts"], how="left")

    use = {}
    for r in sch.itertuples():
        a = use.setdefault(r.building_id, np.zeros((7, 24), int))
        a[r.day_of_week, r.start_hour:r.end_hour] += 1
    h["scheduled_rooms"] = [use.get(b, np.zeros((7, 24), int))[d, hr] for b, d, hr in
                            zip(h.building_id, h.ts.dt.dayofweek, h.ts.dt.hour)]
    h["cdd"] = (h.temp_c - 25).clip(lower=0)               # cooling degrees above 25 C
    h["occupancy_est"] = h.occupancy_est.fillna(0)
    return h


# =============================================================== 3. ANOMALY MODEL
def fit_expected(g):
    """Expected kWh = hour-of-day (weekday/weekend) + temperature + occupancy,
    fitted robustly (points far from the fit are excluded and the model refit)."""
    y = g.kwh.values
    cat = (g.ts.dt.dayofweek.values >= 5).astype(int) * 24 + g.ts.dt.hour.values
    X = np.zeros((len(g), 48))
    X[np.arange(len(g)), cat] = 1
    X = np.column_stack([X, g.cdd.values, g.occupancy_est.values])
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    # start from per-hour-type medians so injected faults cannot drag the baseline
    med = pd.Series(y).groupby(cat).transform("median").values
    r0 = y - med
    s0 = max(np.nanmedian(np.abs(r0[ok] - np.nanmedian(r0[ok]))) * 1.4826, 0.01 * np.median(y[ok]))
    use = ok & (np.abs(r0) < 4 * s0)
    for _ in range(5):
        beta, *_ = np.linalg.lstsq(X[use], y[use], rcond=None)
        res = y - X @ beta
        mad = np.median(np.abs(res[ok] - np.median(res[ok]))) * 1.4826
        sigma = max(mad, 0.01 * np.median(y[ok]))
        z = res / sigma
        use = ok & (np.abs(z) < 3)
        for c in np.unique(cat):                      # never let a whole hour-type be excluded
            m = ok & (cat == c)
            if use[m].sum() < 4:
                use[m] = True
    return X @ beta, res, z, beta[48]


def detect(h):
    parts, cdd_coef = [], {}
    for b, g in h.groupby("building_id"):
        g = g.sort_values("ts").copy()
        g["expected_kwh"], g["residual"], g["z"], cdd_coef[b] = fit_expected(g)
        hi = (g.z > Z_THRESHOLD) & (g.residual > MIN_EXCESS_PCT * g.expected_kwh)
        lo = (g.z < -Z_THRESHOLD) & (g.residual < -MIN_EXCESS_PCT * g.expected_kwh)
        g["flag"] = np.where(hi, "high", np.where(lo, "low", ""))
        parts.append(g)
    return pd.concat(parts, ignore_index=True), cdd_coef


ACTIONS = {
    "After-hours load": "Check BMS/HVAC and lighting schedules; confirm equipment is switched off outside scheduled hours.",
    "Short spike": "Look for a one-off equipment fault or event; review equipment logs and the local panel.",
    "Sustained high load": "Inspect HVAC set-points, filters and chillers for faults or manual overrides.",
    "Sudden drop": "Verify meter and communication health first - may be a meter fault, not a real saving.",
}


def build_events(h, equip, maint):
    ev = []
    for b, g in h.groupby("building_id"):
        g = g.sort_values("ts").reset_index(drop=True)
        for direction in ("high", "low"):
            idx = np.where(g.flag == direction)[0]
            if len(idx) == 0:
                continue
            groups = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)      # merge flags <=2 h apart
            for gi in groups:
                w = g.iloc[gi[0]:gi[-1] + 1]
                after = ((w.scheduled_rooms == 0) | (w.ts.dt.hour < 6) | (w.ts.dt.hour >= 22)).mean()
                exc = (w.kwh - w.expected_kwh).sum(min_count=1)
                dur = len(w)
                ratio = (w.kwh / w.expected_kwh).max()
                if direction == "low":
                    typ = "Sudden drop"
                elif after >= 0.75:
                    typ = "After-hours load"
                elif dur <= 6:
                    typ = "Short spike"
                else:
                    typ = "Sustained high load"
                ev.append(dict(building_id=b, start=w.ts.iloc[0], end=w.ts.iloc[-1] + pd.Timedelta(hours=1),
                               duration_h=dur, type=typ, direction=direction,
                               excess_kwh=round(float(exc), 1), peak_ratio=round(float(ratio), 2),
                               peak_z=round(float(w.z.abs().max()), 1),
                               after_hours_share=round(float(after), 2),
                               cost_inr=round(float(abs(exc)) * TARIFF_INR_PER_KWH)))
    ev = pd.DataFrame(ev)
    ev = ev[ev.excess_kwh.abs() >= MIN_EVENT_KWH].sort_values(["start"]).reset_index(drop=True)
    ev.insert(0, "event_id", np.arange(1, len(ev) + 1))

    # link maintenance events within +/- 3 days
    maint["date"] = pd.to_datetime(maint["date"])
    links = []
    for e in ev.itertuples():
        m = maint[(maint.building_id == e.building_id) &
                  (maint.date >= e.start.normalize() - pd.Timedelta(days=3)) &
                  (maint.date <= e.end.normalize() + pd.Timedelta(days=3))]
        links.append("; ".join(f"{r.date:%d-%b} {r.event}" for r in m.itertuples()))
    ev["related_maintenance"] = links
    return ev


def inspection_list(ev, equip):
    pos = ev[ev.direction == "high"]
    lo = ev[ev.direction == "low"]
    both = pd.concat([pos, lo])
    g = both.groupby(["building_id", "type"]).agg(
        events=("event_id", "count"), first_seen=("start", "min"), last_seen=("end", "max"),
        total_hours=("duration_h", "sum"), excess_kwh=("excess_kwh", lambda s: s.abs().sum()),
        peak_z=("peak_z", "max"), after_share=("after_hours_share", "mean"),
        maintenance=("related_maintenance", lambda s: "; ".join(sorted({x for x in "; ".join(s).split("; ") if x})))
    ).reset_index()
    mx = g.excess_kwh.max() or 1
    g["priority_score"] = (60 * g.excess_kwh / mx + 20 * (g.peak_z.clip(upper=20) / 20) + 20 * g.after_share).round(1)
    g.loc[g.type == "Sudden drop", "priority_score"] *= 0.6        # drops are checks, not waste
    g["priority_score"] = g.priority_score.round(1)
    g["priority"] = pd.cut(g.priority_score, [-1, 20, 45, 1000], labels=["Low", "Medium", "High"]).astype(str)
    g["cost_inr"] = (g.excess_kwh * TARIFF_INR_PER_KWH).round()
    g["co2_kg"] = (g.excess_kwh * CO2_KG_PER_KWH).round()
    eq = equip.assign(total_kw=equip["count"] * equip.rated_kw_each).sort_values("total_kw", ascending=False)
    top = eq.groupby("building_id").apply(
        lambda d: "; ".join(f"{r.equipment} ({r.total_kw:.0f} kW)" for r in d.head(3).itertuples()),
        include_groups=False)
    g["equipment_to_check"] = g.building_id.map(top)
    g["recommended_action"] = g.type.map(ACTIONS)
    g = g.sort_values("priority_score", ascending=False).reset_index(drop=True)
    g.insert(0, "rank", np.arange(1, len(g) + 1))
    return g


# =============================================================== 4. SUMMARY MEASURES
def summarise(h, bld, cdd_coef, ev):
    rows = []
    for b, g in h.groupby("building_id"):
        info = bld[bld.building_id == b].iloc[0]
        ok = g[~g.missing]
        total = ok.kwh.sum()
        night = ok[(ok.ts.dt.hour < 5)]
        p99 = ok.kwh.quantile(0.99)
        excess = ev[(ev.building_id == b) & (ev.direction == "high")].excess_kwh.sum()
        rows.append(dict(
            building_id=b, name=info["name"], type=info["type"], area_sqm=info.area_sqm,
            total_kwh=round(total), avg_kw=round(ok.kwh.mean(), 1),
            eui_kwh_per_sqm=round(total / info.area_sqm, 2),                              # measure 1
            kwh_per_occupant_hour=round(total / max(ok.occupancy_est.sum(), 1), 3),       # measure 2
            base_load_kw=round(night.kwh.median(), 1),                                    # measure 3
            peak_kw=round(p99, 1),
            load_factor=round(ok.kwh.mean() / p99, 2),                                    # measure 4
            night_day_ratio=round(night.kwh.mean() / ok[ok.ts.dt.hour.between(10, 16)].kwh.mean(), 2),
            temp_sensitivity_kw_per_c=round(cdd_coef[b], 2),                              # measure 5
            data_completeness_pct=round(100 * (1 - g.missing.mean()), 1),
            anomaly_events=int((ev.building_id == b).sum()),
            anomaly_excess_kwh=round(excess),
            anomaly_share_pct=round(100 * excess / total, 2),
            anomaly_cost_inr=round(excess * TARIFF_INR_PER_KWH)))
    s = pd.DataFrame(rows)
    s["eui_rank"] = s.eui_kwh_per_sqm.rank(ascending=False).astype(int)
    return s


def findings_text(s, ins, ev, quality, raw):
    hi = s.sort_values("eui_kwh_per_sqm", ascending=False)
    lines = ["# Campus Energy - Key Findings", ""]
    lines.append(f"- **Most energy-intensive building:** {hi.iloc[0]['name']} at {hi.iloc[0].eui_kwh_per_sqm} kWh/m2 "
                 f"for the period; the least intensive is {hi.iloc[-1]['name']} at {hi.iloc[-1].eui_kwh_per_sqm} kWh/m2.")
    bl = s.sort_values("night_day_ratio", ascending=False).iloc[0]
    lines.append(f"- **Highest night-to-day load ratio:** {bl['name']} ({bl.night_day_ratio}); buildings with a high "
                 f"ratio keep systems running when nobody is there - check schedules first.")
    tot_ex = s.anomaly_excess_kwh.sum()
    lines.append(f"- **Avoidable consumption flagged:** about {tot_ex:,.0f} kWh (~Rs {tot_ex*TARIFF_INR_PER_KWH:,.0f}, "
                 f"{tot_ex*CO2_KG_PER_KWH/1000:.1f} t CO2) across {len(ev)} anomaly events.")
    if len(ins):
        t = ins.iloc[0]
        nm = s.set_index("building_id").loc[t.building_id, "name"]
        lines.append(f"- **Top inspection priority:** {nm} - {t.type} ({t.events} event(s), {t.excess_kwh:,.0f} kWh).")
    ts = s.sort_values("temp_sensitivity_kw_per_c", ascending=False).iloc[0]
    lines.append(f"- **Most weather-sensitive:** {ts['name']} adds about {ts.temp_sensitivity_kw_per_c} kW for every "
                 f"degree above 25 C.")
    bad = raw[raw.issue != "ok"].issue.value_counts().to_dict()
    lines.append(f"- **Data quality:** {len(raw):,} raw rows; problems fixed: " +
                 ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in bad.items()) +
                 ". Gaps up to 3 h were interpolated; longer gaps stay missing and are excluded from totals.")
    lines += ["", "_Method: readings are converted to kW, averaged per hour, joined with weather, occupancy and room "
              "schedule; an expected-load model (hour-of-day x weekday/weekend + temperature + occupancy, robustly "
              f"fitted) flags hours more than {Z_THRESHOLD} robust standard deviations away._"]
    return "\n".join(lines)


# =============================================================== MAIN
def main():
    bld = pd.read_csv(f"{DATA}/buildings.csv")
    equip = pd.read_csv(f"{DATA}/equipment.csv")
    maint = pd.read_csv(f"{DATA}/maintenance_events.csv")
    sched = pd.read_csv(f"{DATA}/room_schedule.csv")

    raw, keep, quality = clean_raw(bld)
    start, end = keep.ts.min().floor("h"), keep.ts.max().floor("h")
    h = to_hourly(keep, bld, start, end)
    h = enrich(h)
    h, cdd_coef = detect(h)
    ev = build_events(h, equip, maint)
    ins = inspection_list(ev, equip)
    summ = summarise(h, bld, cdd_coef, ev)
    text = findings_text(summ, ins, ev, quality, raw)

    h["is_anomaly"] = (h.flag != "").astype(int)
    hourly = h[["building_id", "ts", "kwh", "expected_kwh", "z", "flag", "is_anomaly", "imputed", "missing",
                "n_readings", "temp_c", "humidity_pct", "occupancy_est", "scheduled_rooms"]].copy()
    hourly[["kwh", "expected_kwh", "z"]] = hourly[["kwh", "expected_kwh", "z"]].round(2)

    qlog = raw.groupby(["building_id", "issue"]).size().reset_index(name="rows")
    qlog = pd.concat([qlog, pd.DataFrame({"building_id": hourly.groupby("building_id").imputed.sum().index,
                                           "issue": "hours_interpolated",
                                           "rows": hourly.groupby("building_id").imputed.sum().values}),
                      pd.DataFrame({"building_id": hourly.groupby("building_id").missing.sum().index,
                                    "issue": "hours_still_missing",
                                    "rows": hourly.groupby("building_id").missing.sum().values})])

    raw_out = raw[["raw_row", "building_id", "timestamp", "kwh", "issue"]].copy()
    raw_out["ts"] = raw.ts.dt.strftime("%Y-%m-%d %H:%M:%S")

    # ---- store in SQLite
    if os.path.exists(DB):
        os.remove(DB)
    con = sqlite3.connect(DB)
    tables = dict(buildings=bld, equipment=equip, maintenance_events=maint.assign(date=maint.date.dt.strftime("%Y-%m-%d")),
                  room_schedule=sched, raw_readings=raw_out, hourly=hourly.assign(ts=hourly.ts.dt.strftime("%Y-%m-%d %H:%M:%S")),
                  anomaly_events=ev.assign(start=ev.start.dt.strftime("%Y-%m-%d %H:%M:%S"), end=ev.end.dt.strftime("%Y-%m-%d %H:%M:%S")),
                  inspection_list=ins.assign(first_seen=ins.first_seen.dt.strftime("%Y-%m-%d %H:%M"), last_seen=ins.last_seen.dt.strftime("%Y-%m-%d %H:%M")),
                  building_summary=summ, data_quality=qlog)
    for name, df in tables.items():
        df.to_sql(name, con, index=False)
    con.execute("CREATE INDEX ix_hourly ON hourly(building_id, ts)")
    con.execute("CREATE INDEX ix_raw ON raw_readings(building_id, ts)")
    con.commit()
    con.close()

    # ---- report files
    hourly.to_csv(f"{REPORTS}/cleaned_hourly_timeseries.csv", index=False)
    tables["anomaly_events"].to_csv(f"{REPORTS}/anomaly_review_report.csv", index=False)
    tables["inspection_list"].to_csv(f"{REPORTS}/prioritized_inspection_list.csv", index=False)
    summ.to_csv(f"{REPORTS}/building_comparison.csv", index=False)
    with open(f"{REPORTS}/findings.md", "w", encoding="utf-8") as f:
        f.write(text)

    print(text)
    print(f"\nRaw rows: {len(raw)} | Hourly rows: {len(hourly)} | Events: {len(ev)} | Inspection items: {len(ins)}")
    print(f"Database: {DB} | Reports in ./{REPORTS}")


if __name__ == "__main__":
    main()