"""QA: test accounts play complete games against ovb3 through the play UI's HTTP API.

The accounts (e-mail plus-aliases and generated passwords) live in data/qa_accounts.json,
which is not in git. Create them once, then run:

    uv run python -m qa_autoplay setup --base-email someone@example.com   # writes the file
    uv run python -m qa_autoplay run --games 3                            # server must be up

Each account plays until it has finished --games games. Versions of ovb3 are picked at
random per game. Account 1 leaves its first game half-way and resumes it; account 2 plays
two tables at once when a second slot is free. The run ends with consistency checks.
"""

import json
import random
import secrets
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from http.cookiejar import CookieJar

from fire import Fire

from ovb3_agent import evaluate, parse_cards
from play_db import DATA

ACCOUNTS = DATA / "qa_accounts.json"
INVITE = DATA / "play_invite.txt"
#          looseness, aggression: one style per account so the leaderboard is not flat
STYLES = [(0.00, 0.5), (0.06, 0.8), (-0.06, 0.3), (0.12, 0.6), (0.00, 1.0), (-0.10, 0.7), (0.20, 0.2)]


class Client:
    def __init__(self, base: str):
        self.base = base
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))

    def call(self, path: str, body: dict | None = None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(req, timeout=900) as f:
                return f.status, json.loads(f.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())


def equity(rng: random.Random, hole: list[int], board: list[int], samples: int = 120) -> float:
    """Chance to beat one random hand."""
    deck = [c for c in range(52) if c not in hole and c not in board]
    won = 0.0
    for _ in range(samples):
        draw = rng.sample(deck, 2 + 5 - len(board))
        full = board + draw[2:]
        mine, theirs = evaluate((*hole, *full)), evaluate((*draw[:2], *full))
        won += 1.0 if mine > theirs else (0.5 if mine == theirs else 0.0)
    return won / samples


def decide(rng: random.Random, h: dict, style: tuple[float, float]) -> dict:
    loose, aggr = style
    eq = equity(rng, parse_cards("".join(h["hero_cards"])), parse_cards("".join(h["board"])))
    legal, pot, to_call = h["legal"], h["pot"], h["to_call"]

    def bet(fraction: float) -> dict:
        target = h["villain_bet"] + fraction * (pot + to_call)
        return {"action": "b", "amount": int(max(h["min_raise"], min(h["max_raise"], round(target / 50) * 50)))}

    if to_call > 0:
        big = min(1.0, to_call / max(pot - to_call, 1))  # a random-hand equity overrates us against big bets
        need = to_call / (pot + to_call) + 0.18 * big - loose
        if "b" in legal and eq > 0.74 + 0.1 * big and rng.random() < aggr:
            return bet(rng.choice([0.6, 1.0]))
        if "b" in legal and h["street"] == "preflop" and eq > 0.5 - loose and rng.random() < 0.35 * aggr:
            return bet(1.0)
        if eq >= need or (h["street"] == "preflop" and to_call <= 50 and eq > 0.36 - loose):
            return {"action": "c"}
        return {"action": "f"}
    if "b" in legal:
        if eq > 0.62 and rng.random() < 0.5 + 0.5 * aggr:
            return bet(rng.choice([0.33, 0.5, 0.75, 1.0]))
        if rng.random() < 0.15 * aggr:
            return bet(rng.choice([0.5, 0.75]))
    return {"action": "k"}


def setup(base_email: str, count: int = 7):
    """Write data/qa_accounts.json with plus-alias addresses and fresh random passwords."""
    if ACCOUNTS.exists():
        print(f"{ACCOUNTS} already exists, left unchanged")
        return
    local, domain = base_email.split("@")
    accounts = [{"email": f"{local}+ext{i}@{domain}", "name": f"QA ext{i}", "password": secrets.token_urlsafe(14)} for i in range(1, count + 1)]
    ACCOUNTS.write_text(json.dumps(accounts, indent=1), encoding="utf-8")
    print(f"wrote {count} test accounts to {ACCOUNTS}")


def player(base: str, account: dict, index: int, games: int, seed: int, errors: list, log):
    rng = random.Random(seed * 100 + index)
    style = STYLES[index % len(STYLES)]
    c = Client(base)
    code, s = c.call("/api/login", {"email": account["email"], "password": account["password"]})
    if code != 200:
        code, s = c.call("/api/register", {**account, "invite": INVITE.read_text(encoding="utf-8").strip()})
    if code != 200:
        errors.append(f"{account['name']}: cannot log in or register: {s.get('error')}")
        return
    want = 2 if index == 1 else 1  # the second account multi-tables
    paused_once = index != 0       # the first account leaves a game half-way once, then resumes it
    try:
        while True:
            code, s = c.call("/api/state?lite=1")
            tables = [t for t in s["tables"] if not t["game"]["done"]]
            for t in s["tables"]:
                if t["game"]["done"]:
                    c.call("/api/leave", {"table": t["slot"]})
                    log(f"{account['name']} finished a game on table {t['slot']} vs {t['game']['version']}: {t['game']['total']:+.0f}")
            finished = s["me"]["finished"]
            if finished >= games and not tables:
                return
            if len(tables) < want and finished + len(tables) < games and any(x["free"] for x in s["slots"]):
                if s["paused"]:
                    code, r = c.call("/api/take", {"game_id": s["paused"][0]["id"]})
                    log(f"{account['name']} resumed game {s['paused'][0]['id']} at hand {s['paused'][0]['hands'] + 1}")
                else:
                    code, r = c.call("/api/take", {"version": rng.choice(s["versions"])})
                if code == 200:
                    continue
            if not tables:
                time.sleep(2 + rng.random())
                continue
            moved = False
            for t in tables:
                h = t["hand"]
                if h is None or h["over"]:
                    if not paused_once and t["game"]["hands"] >= t["game"]["target"] // 3:
                        paused_once = True
                        c.call("/api/leave", {"table": t["slot"]})
                        log(f"{account['name']} left table {t['slot']} after {t['game']['hands']} hands")
                    else:
                        code, r = c.call("/api/new", {"table": t["slot"]})
                        if code != 200 and "打完" not in r.get("error", "") and "讓出" not in r.get("error", "") and "不在" not in r.get("error", ""):
                            raise RuntimeError(f"new hand refused: {r.get('error')}")
                    moved = True
                elif h["turn"]:
                    code, r = c.call("/api/act", {"table": t["slot"], **decide(rng, h, style)})
                    if code != 200:
                        raise RuntimeError(f"action refused: {r.get('error')}")
                    moved = True
            if not moved:
                time.sleep(0.2)
    except Exception as e:  # report and let the other accounts continue
        errors.append(f"{account['name']}: {type(e).__name__}: {e}")


def check(games: int, accounts: list[dict], target: int, db_path=None) -> list[str]:
    """Compare the leaderboard source (games) with the stored hands."""
    con = sqlite3.connect(f"file:{db_path or DATA / 'play.db'}?mode=ro", uri=True)
    problems = []
    emails = [a["email"].lower() for a in accounts]
    marks = ",".join("?" * len(emails))
    for uid, name, is_test in con.execute(f"SELECT id, name, is_test FROM users WHERE email IN ({marks})", emails).fetchall():
        if not is_test:
            problems.append(f"{name} is not flagged as a test account")
        done = con.execute("SELECT id, hands, total, target FROM games WHERE user_id = ? AND status = 'finished'", (uid,)).fetchall()
        if len(done) < games:
            problems.append(f"{name} finished {len(done)} games, wanted {games}")
        for gid, hands, total, tgt in done:
            n, s = con.execute("SELECT COUNT(*), COALESCE(SUM(winnings), 0) FROM hands WHERE game_id = ? AND user_id = ?", (gid, uid)).fetchone()
            if n != hands or hands != tgt or abs(s - total) > 1e-6:
                problems.append(f"game {gid} of {name}: games row says {hands} hands / {total}, hands table says {n} / {s}, target {tgt}")
            sb = con.execute("SELECT COUNT(*) FROM hands WHERE game_id = ? AND position = 'SB'", (gid,)).fetchone()[0]
            if abs(sb - hands / 2) > 1:
                problems.append(f"game {gid} of {name}: {sb} of {hands} hands in the small blind")
        dup = con.execute("SELECT COUNT(*) - COUNT(DISTINCT no) FROM hands WHERE user_id = ?", (uid,)).fetchone()[0]
        if dup:
            problems.append(f"{name} has {dup} duplicated hand numbers")
    if len(con.execute(f"SELECT id FROM users WHERE email IN ({marks})", emails).fetchall()) != len(emails):
        problems.append("not every test account exists")
    return problems


def run(games: int = 3, base: str = "http://127.0.0.1:8765", seed: int = 2026, db: str = ""):
    accounts = json.loads(ACCOUNTS.read_text(encoding="utf-8"))
    db_path = db or DATA / "play.db"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    if not con.execute("SELECT COUNT(*) FROM users WHERE role = 'admin'").fetchone()[0]:
        raise SystemExit("nobody has registered yet: the first account becomes admin, and that must not be a test account")
    con.close()
    _, s = Client(base).call("/api/state?lite=1")
    target = s["target"]
    print(f"{len(accounts)} accounts, {games} games of {target} hands each, ovb3 versions {s['versions']}", flush=True)
    start, errors, lock = time.time(), [], threading.Lock()

    def log(text: str):
        with lock:
            print(f"[{(time.time() - start) / 60:6.1f} min] {text}", flush=True)

    threads = [threading.Thread(target=player, args=(base, a, i, games, seed, errors, log)) for i, a in enumerate(accounts)]
    for t in threads:
        t.start()
    peak = 0
    while any(t.is_alive() for t in threads):
        time.sleep(5)
        _, s = Client(base).call("/api/state?lite=1")
        peak = max(peak, sum(1 for x in s["slots"] if not x["free"]))
    problems = errors + check(games, accounts, target, db_path)
    _, board = Client(base).call("/api/leaderboard?tests=1")
    print(f"\nfinished in {(time.time() - start) / 60:.1f} min, at most {peak} slots in use at once")
    for u in board["users"]:
        print(f"  {u['name']:10s} {u['games']} games {u['hands']:4d} hands  {u['total']:+9.0f}  {u['rate']:+7.1f} bb/100")
    for b in board["bots"]:
        print(f"  ovb3 {b['agent']}: {b['games']} games {b['hands']} hands  {b['total']:+.0f}  {b['rate']:+.1f} bb/100")
    print("\n".join(["PROBLEMS:"] + problems) if problems else "all checks passed")


if __name__ == "__main__":
    Fire({"setup": setup, "run": run})
