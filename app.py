"""
app.py - Flask web app serving the dashboard + JSON API on top of energy.db
Run:  python app.py     then open http://127.0.0.1:5000
"""
import os
import re
import sqlite3
from flask import Flask, jsonify, render_template, request, send_from_directory, abort

app = Flask(__name__)
DB = "energy.db"


def q(sql, params=()):
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)     # read-only connection
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, params).fetchall()]
    finally:
        con.close()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/summary")
def summary():
    s = q("SELECT * FROM building_summary ORDER BY eui_kwh_per_sqm DESC")
    ev = q("SELECT COUNT(*) n FROM anomaly_events")[0]["n"]
    with open("reports/findings.md", encoding="utf-8") as f:
        findings = f.read()
    kpi = dict(
        total_kwh=sum(r["total_kwh"] for r in s),
        buildings=len(s),
        events=ev,
        excess_kwh=sum(r["anomaly_excess_kwh"] for r in s),
        cost_inr=sum(r["anomaly_cost_inr"] for r in s),
        high_priority=q("SELECT COUNT(*) n FROM inspection_list WHERE priority='High'")[0]["n"])
    return jsonify(buildings=s, kpi=kpi, findings=findings)


@app.route("/api/timeseries")
def timeseries():
    b = request.args.get("building", "B01")
    start = request.args.get("start", "0000")
    end = request.args.get("end", "9999")
    rows = q("""SELECT ts, kwh, expected_kwh, flag, z, temp_c, occupancy_est, scheduled_rooms, imputed, missing
                FROM hourly WHERE building_id=? AND ts>=? AND ts<=? ORDER BY ts""", (b, start, end + " 23:59" if len(end) == 10 else end))
    return jsonify(rows)


@app.route("/api/profiles")
def profiles():
    rows = q("""SELECT building_id, CAST(substr(ts,12,2) AS INT) hr,
                       AVG(kwh) kw FROM hourly
                WHERE missing=0 AND is_anomaly=0 AND strftime('%w', ts) NOT IN ('0','6')
                GROUP BY building_id, hr ORDER BY building_id, hr""")
    out = {}
    for r in rows:
        out.setdefault(r["building_id"], [None] * 24)[r["hr"]] = round(r["kw"], 1)
    return jsonify(out)


@app.route("/api/anomalies")
def anomalies():
    b = request.args.get("building")
    sql = """SELECT e.*, b.name building FROM anomaly_events e JOIN buildings b USING(building_id)"""
    rows = q(sql + (" WHERE e.building_id=?" if b else "") + " ORDER BY ABS(e.excess_kwh) DESC", (b,) if b else ())
    return jsonify(rows)


@app.route("/api/inspection")
def inspection():
    return jsonify(q("SELECT i.*, b.name building FROM inspection_list i JOIN buildings b USING(building_id) ORDER BY rank"))


@app.route("/api/event/<int:eid>")
def event(eid):
    e = q("SELECT e.*, b.name building FROM anomaly_events e JOIN buildings b USING(building_id) WHERE event_id=?", (eid,))
    if not e:
        abort(404)
    e = e[0]
    hourly = q("""SELECT ts, kwh, expected_kwh, z, flag, temp_c, occupancy_est, scheduled_rooms, imputed
                  FROM hourly WHERE building_id=? AND ts>=datetime(?, '-12 hours') AND ts<datetime(?, '+12 hours') ORDER BY ts""",
               (e["building_id"], e["start"], e["end"]))
    raw = q("""SELECT raw_row, timestamp, kwh, issue FROM raw_readings WHERE building_id=? AND ts>=? AND ts<?
               ORDER BY ts LIMIT 200""", (e["building_id"], e["start"], e["end"]))
    maint = q("""SELECT * FROM maintenance_events WHERE building_id=?
                 AND date>=date(?, '-3 days') AND date<=date(?, '+3 days') ORDER BY date""", (e["building_id"], e["start"], e["end"]))
    equip = q("""SELECT equipment, count, rated_kw_each, count*rated_kw_each total_kw FROM equipment
                 WHERE building_id=? ORDER BY total_kw DESC""", (e["building_id"],))
    return jsonify(event=e, hourly=hourly, raw=raw, maintenance=maint, equipment=equip)


@app.route("/api/quality")
def quality():
    return jsonify(q("""SELECT d.building_id, b.name building, d.issue, d.rows FROM data_quality d
                        JOIN buildings b USING(building_id) WHERE d.rows>0 ORDER BY d.building_id, d.issue"""))


@app.route("/api/query", methods=["POST"])
def query():
    """Read-only SQL console (SELECT only)."""
    sql = (request.json or {}).get("sql", "").strip().rstrip(";")
    if not re.match(r"(?is)^\s*(select|with)\b", sql) or ";" in sql:
        return jsonify(error="Only a single SELECT statement is allowed."), 400
    try:
        rows = q(f"SELECT * FROM ({sql}) LIMIT 500")
        return jsonify(rows=rows)
    except Exception as ex:
        return jsonify(error=str(ex)), 400


@app.route("/download/<path:name>")
def download(name):
    return send_from_directory("reports", name, as_attachment=True)


if __name__ == "__main__":
    if not os.path.exists(DB):
        raise SystemExit("energy.db not found. Run: python generate_data.py  &&  python pipeline.py")
    app.run(debug=True)