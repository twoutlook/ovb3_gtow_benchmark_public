"""SQLite storage for the play UI: users, login sessions, hands, actions and review notes."""

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
  pw_hash BLOB NOT NULL, pw_salt BLOB NOT NULL, role TEXT NOT NULL DEFAULT 'player',
  disabled INTEGER NOT NULL DEFAULT 0, created TEXT NOT NULL, last_seen TEXT);
CREATE TABLE IF NOT EXISTS auth_sessions (
  token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, created REAL NOT NULL, last_seen REAL NOT NULL);
CREATE TABLE IF NOT EXISTS hands (
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, no INTEGER NOT NULL, time TEXT NOT NULL,
  position TEXT, hero_cards TEXT, bot_cards TEXT, board TEXT, pot REAL, winnings REAL NOT NULL,
  reason TEXT, tokens TEXT, agent TEXT, record TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS hands_user ON hands(user_id, id);
CREATE TABLE IF NOT EXISTS actions (
  hand_id INTEGER NOT NULL, seq INTEGER NOT NULL, street TEXT, who TEXT, text TEXT, note TEXT);
CREATE INDEX IF NOT EXISTS actions_hand ON actions(hand_id, seq);
CREATE TABLE IF NOT EXISTS notes (
  id INTEGER PRIMARY KEY, hand_id INTEGER NOT NULL, user_id INTEGER NOT NULL, time TEXT NOT NULL,
  street TEXT, text TEXT NOT NULL, repeatable TEXT);
CREATE TABLE IF NOT EXISTS games (
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, slot INTEGER, agent TEXT NOT NULL, target INTEGER NOT NULL,
  hands INTEGER NOT NULL DEFAULT 0, total REAL NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'active',
  started TEXT NOT NULL, finished TEXT);
CREATE INDEX IF NOT EXISTS games_user ON games(user_id, id);
"""
# columns added after the first release: (table, column, declaration)
MIGRATIONS = [("hands", "game_id", "INTEGER"), ("hands", "table_slot", "INTEGER"), ("users", "is_test", "INTEGER NOT NULL DEFAULT 0")]
SESSION_DAYS = 14


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Db:
    def __init__(self, path: Path | None = None):
        path = path or DATA / "play.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.executescript(SCHEMA)
        for table, column, decl in MIGRATIONS:
            if column not in [r["name"] for r in self._con.execute(f"PRAGMA table_info({table})")]:
                self._con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
        self._con.commit()
        self._lock = threading.Lock()

    def _all(self, sql, args=()):
        with self._lock:
            return [dict(r) for r in self._con.execute(sql, args).fetchall()]

    def _run(self, sql, args=()):
        with self._lock:
            cur = self._con.execute(sql, args)
            self._con.commit()
            return cur.lastrowid

    # ------------------------------------------------------------------ users and login

    def register(self, email: str, name: str, password: str, is_test: bool = False) -> dict:
        email, name = email.strip().lower(), name.strip()
        if "@" not in email or "." not in email.split("@")[-1] or len(email) > 200:
            raise ValueError("請輸入有效的 email")
        if not (1 <= len(name) <= 40):
            raise ValueError("請輸入顯示名稱（最多 40 個字）")
        if len(password) < 8:
            raise ValueError("密碼至少 8 個字元")
        if self._all("SELECT id FROM users WHERE email = ?", (email,)):
            raise ValueError("這個 email 已經註冊過")
        first = not self._all("SELECT id FROM users LIMIT 1")
        salt = secrets.token_bytes(16)
        uid = self._run(
            "INSERT INTO users (email, name, pw_hash, pw_salt, role, created, is_test) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (email, name, _hash(password, salt), salt, "admin" if first else "player", _now(), 1 if is_test else 0),
        )
        return self.user(uid)

    def check_login(self, email: str, password: str) -> dict | None:
        rows = self._all("SELECT * FROM users WHERE email = ?", (email.strip().lower(),))
        if not rows:
            _hash(password, b"0" * 16)  # same work whether or not the account exists
            return None
        u = rows[0]
        if not hmac.compare_digest(_hash(password, u["pw_salt"]), u["pw_hash"]) or u["disabled"]:
            return None
        return self.user(u["id"])

    def user(self, uid: int) -> dict | None:
        rows = self._all("SELECT id, email, name, role, disabled, created, last_seen, is_test FROM users WHERE id = ?", (uid,))
        return rows[0] if rows else None

    def users(self) -> list[dict]:
        return self._all("SELECT id, email, name, role, disabled, created, last_seen, is_test FROM users ORDER BY id")

    def set_user(self, uid: int, role: str | None = None, disabled: bool | None = None):
        if role in ("player", "admin"):
            self._run("UPDATE users SET role = ? WHERE id = ?", (role, uid))
        if disabled is not None:
            self._run("UPDATE users SET disabled = ? WHERE id = ?", (1 if disabled else 0, uid))
            if disabled:
                self._run("DELETE FROM auth_sessions WHERE user_id = ?", (uid,))

    def open_session(self, uid: int) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        self._run("INSERT INTO auth_sessions VALUES (?, ?, ?, ?)", (token, uid, now, now))
        self._run("DELETE FROM auth_sessions WHERE last_seen < ?", (now - SESSION_DAYS * 86400,))
        return token

    def session_user(self, token: str | None) -> dict | None:
        if not token:
            return None
        rows = self._all("SELECT user_id, last_seen FROM auth_sessions WHERE token = ?", (token,))
        if not rows or rows[0]["last_seen"] < time.time() - SESSION_DAYS * 86400:
            return None
        u = self.user(rows[0]["user_id"])
        if not u or u["disabled"]:
            return None
        if time.time() - rows[0]["last_seen"] > 60:
            self._run("UPDATE auth_sessions SET last_seen = ? WHERE token = ?", (time.time(), token))
            self._run("UPDATE users SET last_seen = ? WHERE id = ?", (_now(), u["id"]))
        return u

    def close_session(self, token: str | None):
        if token:
            self._run("DELETE FROM auth_sessions WHERE token = ?", (token,))

    # ------------------------------------------------------------------ hands

    def next_hand_no(self, uid: int) -> int:
        return self._all("SELECT COALESCE(MAX(no), 0) + 1 AS n FROM hands WHERE user_id = ?", (uid,))[0]["n"]

    def save_hand(self, uid: int, record: dict, agent: str, game_id: int | None = None, slot: int | None = None) -> dict | None:
        """Store a finished hand under the user's next hand number; returns the game row if it belongs to one."""
        with self._lock:
            con = self._con
            record["no"] = con.execute("SELECT COALESCE(MAX(no), 0) + 1 FROM hands WHERE user_id = ?", (uid,)).fetchone()[0]
            hid = con.execute(
                "INSERT INTO hands (user_id, no, time, position, hero_cards, bot_cards, board, pot, winnings, reason, "
                "tokens, agent, record, game_id, table_slot) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (uid, record["no"], record["time"], record["position"], " ".join(record["hero_cards"]),
                 " ".join(record["villain_cards"]), " ".join(record["board"]), record["pot"],
                 record["result"]["winnings"], record["result"]["reason"], " ".join(record["tokens"]), agent,
                 json.dumps(record), game_id, slot),
            ).lastrowid
            con.executemany(
                "INSERT INTO actions VALUES (?, ?, ?, ?, ?, ?)",
                [(hid, i, e["street"], e["who"], e["text"], e["note"]) for i, e in enumerate(record["log"])],
            )
            game = None
            if game_id is not None:
                con.execute("UPDATE games SET hands = hands + 1, total = total + ? WHERE id = ?", (record["result"]["winnings"], game_id))
                con.execute("UPDATE games SET status = 'finished', finished = ?, slot = NULL WHERE id = ? AND hands >= target", (_now(), game_id))
                game = dict(con.execute("SELECT * FROM games WHERE id = ?", (game_id,)).fetchone())
            con.commit()
            return game

    # ------------------------------------------------------------------ games

    def pause_active(self):
        """Server start: games that were being played when it last stopped become resumable."""
        self._run("UPDATE games SET status = 'paused', slot = NULL WHERE status = 'active'")

    def new_game(self, uid: int, slot: int, agent: str, target: int) -> dict:
        gid = self._run("INSERT INTO games (user_id, slot, agent, target, started) VALUES (?, ?, ?, ?, ?)", (uid, slot, agent, target, _now()))
        return self.game(gid)

    def game(self, gid: int) -> dict | None:
        rows = self._all("SELECT * FROM games WHERE id = ?", (gid,))
        return rows[0] if rows else None

    def set_game(self, gid: int, status: str, slot: int | None):
        self._run("UPDATE games SET status = ?, slot = ? WHERE id = ? AND status != 'finished'", (status, slot, gid))

    def games(self, uid: int, status: str) -> list[dict]:
        return self._all("SELECT * FROM games WHERE user_id = ? AND status = ? ORDER BY id DESC", (uid, status))

    def finished_counts(self) -> dict[int, int]:
        return {r["user_id"]: r["n"] for r in self._all("SELECT user_id, COUNT(*) AS n FROM games WHERE status = 'finished' GROUP BY user_id")}

    def leaderboard(self, tests: bool) -> dict:
        """Finished games only. One unit of 'rate' is chips per hand, which equals bb/100 at a 100-chip big blind."""
        keep = "" if tests else "AND u.is_test = 0"
        users = self._all(
            f"SELECT u.id, u.name, u.is_test, COUNT(*) AS games, SUM(g.hands) AS hands, SUM(g.total) AS total, "
            f"MAX(g.total) AS best, MIN(g.total) AS worst FROM games g JOIN users u ON u.id = g.user_id "
            f"WHERE g.status = 'finished' {keep} GROUP BY u.id ORDER BY SUM(g.total) * 1.0 / SUM(g.hands) DESC")
        for r in users:
            r["rate"] = r["total"] / r["hands"]
        bots = self._all(
            f"SELECT g.agent, COUNT(*) AS games, SUM(g.hands) AS hands, -SUM(g.total) AS total FROM games g "
            f"JOIN users u ON u.id = g.user_id WHERE g.status = 'finished' {keep} GROUP BY g.agent ORDER BY g.agent")
        for r in bots:
            r["rate"] = r["total"] / r["hands"]
        games = self._all(
            f"SELECT g.id, u.name, u.is_test, g.agent, g.hands, g.total, g.started, g.finished FROM games g JOIN users u ON u.id = g.user_id "
            f"WHERE g.status = 'finished' {keep} ORDER BY g.total DESC LIMIT 50")
        real = self._all("SELECT COUNT(*) AS n FROM games g JOIN users u ON u.id = g.user_id WHERE g.status = 'finished' AND u.is_test = 0")[0]["n"]
        return {"users": users, "bots": bots, "games": games, "real_games": real}

    def purge_tests(self) -> int:
        """Delete every hand, note and game of test accounts; the accounts themselves stay."""
        with self._lock:
            con = self._con
            ids = "SELECT id FROM users WHERE is_test = 1"
            n = con.execute(f"SELECT COUNT(*) FROM hands WHERE user_id IN ({ids})").fetchone()[0]
            con.execute(f"DELETE FROM actions WHERE hand_id IN (SELECT id FROM hands WHERE user_id IN ({ids}))")
            con.execute(f"DELETE FROM notes WHERE hand_id IN (SELECT id FROM hands WHERE user_id IN ({ids}))")
            con.execute(f"DELETE FROM hands WHERE user_id IN ({ids})")
            con.execute(f"DELETE FROM games WHERE user_id IN ({ids})")
            con.commit()
            return n

    def hands(self, uid: int | None, limit: int = 100000) -> list[dict]:
        """Newest first. uid None = everybody (admin export)."""
        where, args = ("", ()) if uid is None else ("WHERE h.user_id = ?", (uid,))
        rows = self._all(
            f"SELECT h.id, h.user_id, u.name AS user_name, u.email AS user_email, h.agent, h.game_id, h.table_slot, h.record FROM hands h "
            f"JOIN users u ON u.id = h.user_id {where} ORDER BY h.id DESC LIMIT ?",
            (*args, limit),
        )
        notes = {}
        for n in self._all("SELECT n.*, u.name AS author FROM notes n JOIN users u ON u.id = n.user_id ORDER BY n.id"):
            notes.setdefault(n["hand_id"], []).append(n)
        out = []
        for r in rows:
            rec = json.loads(r["record"])
            rec.update(id=r["id"], user_id=r["user_id"], user_name=r["user_name"], user_email=r["user_email"],
                       agent=r["agent"], game_id=r["game_id"], table_slot=r["table_slot"], notes=notes.get(r["id"], []))
            out.append(rec)
        return out

    def hand_owner(self, hand_id: int) -> int | None:
        rows = self._all("SELECT user_id FROM hands WHERE id = ?", (hand_id,))
        return rows[0]["user_id"] if rows else None

    def add_note(self, hand_id: int, uid: int, street: str, text: str, repeatable: str):
        text = text.strip()
        if not (1 <= len(text) <= 2000):
            raise ValueError("評語請寫 1 到 2000 個字")
        self._run("INSERT INTO notes (hand_id, user_id, time, street, text, repeatable) VALUES (?, ?, ?, ?, ?, ?)",
                  (hand_id, uid, _now(), street[:10], text, repeatable[:10]))

    def stats(self, uid: int | None = None) -> dict:
        where, args = ("", ()) if uid is None else ("WHERE user_id = ?", (uid,))
        r = self._all(f"SELECT COUNT(*) AS n, COALESCE(SUM(winnings), 0) AS total, "
                      f"COALESCE(SUM(winnings * winnings), 0) AS sq FROM hands {where}", args)[0]
        n = r["n"]
        mean = r["total"] / n if n else 0.0
        ci = 1.96 * (max(r["sq"] / n - mean * mean, 0.0) ** 0.5) / n**0.5 if n > 1 else None
        return {"hands": n, "total": r["total"], "bb100": mean, "ci": ci}
