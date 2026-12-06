"""Compare ovb3 versions by their official benchmark results.

    uv run python version_eval.py

Each run of run_ovb3.py is one "window" in D:/benchmark-gtow/versions.json: the version played,
when it started and ended (UTC) and what the agent did locally (solves, time, errors). The
official AIVAT result of a window comes from the public leaderboard, which accepts a date
range. Only this aggregate is used, and only to decide which version plays (Terms of
Service 4.1: benchmark data is not used to train or tune the agent).
"""

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / "versions.json"
API = "https://researcher.gtowizard.com/leaderboard"
BOT = "ovb3"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load() -> list:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else []


def save(windows: list):
    FILE.write_text(json.dumps(windows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def open_window(version: str, config: dict) -> str:
    """Called when a run starts; returns the start time, which identifies the window."""
    windows = load()
    start = utc_now()
    windows.append({"version": version, "start": start, "end": None, "config": config})
    save(windows)
    return start


def close_window(start: str, local: dict):
    windows = load()
    for w in windows:
        if w["start"] == start:
            w["end"] = utc_now()
            w["local"] = local
    save(windows)


def official(start: str, end: str | None) -> dict | None:
    """ovb3's official result for hands played in [start, end]."""
    query = {"game_name": "HUNL 200BB", "min_hands": 1, "limit": 100, "start_date": start}
    if end:
        query["end_date"] = end
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(query)}", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        rows = json.load(r)
    for row in rows:
        if row["bot_name"] == BOT:
            return {"hands": row["total_hands"], "aivat": row["aivat_score_bb_per_100"], "se": row["aivat_std_bb_per_100"],
                    "raw": row["bb_per_100"]}
    return None


def pool(parts: list) -> dict:
    """Combine windows of one version; `se` is the standard error of the mean of each window."""
    n = sum(p["hands"] for p in parts)
    return {"hands": n, "aivat": sum(p["hands"] * p["aivat"] for p in parts) / n,
            "se": sum((p["hands"] * p["se"]) ** 2 for p in parts) ** 0.5 / n}


def main():
    by_version = {}
    print(f"{'version':8}{'window start (UTC)':22}{'hands':>7}{'AIVAT':>8}{'SE':>6}{'raw':>8}  local")
    for w in load():
        r = official(w["start"], w.get("end"))
        if r is None:
            print(f"{w['version']:8}{w['start']:22}  no hands")
            continue
        by_version.setdefault(w["version"], []).append(r)
        local = w.get("local") or {}
        note = ", ".join(f"{k} {v}" for k, v in local.items())
        print(f"{w['version']:8}{w['start']:22}{r['hands']:>7}{r['aivat']:>8.2f}{r['se']:>6.2f}{r['raw']:>8.1f}  {note}")
    print()
    pooled = {v: pool(parts) for v, parts in by_version.items()}
    for v, p in pooled.items():
        print(f"{v}: {p['hands']} hands, AIVAT {p['aivat']:+.2f} bb/100, 95% interval {p['aivat'] - 1.96 * p['se']:+.2f} to "
              f"{p['aivat'] + 1.96 * p['se']:+.2f}")
    names = list(pooled)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = pooled[b]["aivat"] - pooled[a]["aivat"]
            se = (pooled[a]["se"] ** 2 + pooled[b]["se"] ** 2) ** 0.5
            verdict = "better" if d / se > 1.96 else ("worse" if d / se < -1.96 else "not separable")
            print(f"{b} minus {a}: {d:+.2f} bb/100, standard error {se:.2f}, z {d / se:+.2f} -> {b} is {verdict}")


if __name__ == "__main__":
    main()
