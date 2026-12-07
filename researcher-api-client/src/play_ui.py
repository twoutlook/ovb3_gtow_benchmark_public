"""Local web UI: people play heads-up against ovb3 under the benchmark's rules.

HUNL, blinds 50/100, 200bb stacks reset every hand, positions alternate. Runs on this
machine; it never contacts the GTO Wizard API and has no effect on the leaderboard.

E-mail registration and login. The server has 4 slots; any logged-in user can take a free
one (one user may hold several and multi-table). Taking a slot starts a game of 100 hands
against the chosen ovb3 version; finished games feed the leaderboard. Everyone else watches.
Every hand is stored in data/play.db.

    uv run python -m play_ui                  # then open http://127.0.0.1:8765
    uv run python -m play_ui --solver False   # play the v1 rules instead
"""

import asyncio
import json
import random
import secrets
import threading
import time
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from fire import Fire

from models import ActionRange, GameServiceResponse, GameState, Player
from ovb3_agent import RANKS, SUITS, Ovb3Agent, evaluate
from play_db import DATA, Db
from sim import GAME, STACK, STREETS

PAGE = Path(__file__).with_name("play_ui.html")
INVITE = DATA / "play_invite.txt"
MAX_SEATS = 4
GAME_HANDS = 100
DONE_SECONDS = 180  # a finished game keeps its slot this long so the result stays visible
QA_ACCOUNTS = DATA / "qa_accounts.json"
IDLE_SECONDS = 600
NAMES = {"you": "Player", "ovb3": "ovb3"}


def hand_text(r: dict) -> str:
    """One finished hand as a plain-text hand history."""
    who = r.get("user_name") or "Player"
    names = {"you": who, "ovb3": "ovb3"}
    sb, bb = (who, "ovb3") if r["position"] == "SB" else ("ovb3", who)
    lines = [
        f"Hand #{r['no']}  {r['time']}  HUNL 50/100, 200bb  SB/Button: {sb}  BB: {bb}"
        + (f"  [ovb3 {r['agent']}, game {r['game_id']} hand {r.get('game_no', '?')}, table {r['table_slot']}]" if r.get("game_id") else ""),
        f"{who}: {' '.join(r['hero_cards'])}    ovb3: {' '.join(r['villain_cards'])}",
    ]
    street = None
    for e in r["log"]:
        if e["street"] != street:
            street = e["street"]
            n = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[street]
            head = street.capitalize()
            if n:
                head += f" [{' '.join(r['board'][:n])}] (pot {int(r['pots'][street])})"
            lines.append(head + ":")
        note = f"  ({e['note']})" if e["note"] else ""
        lines.append(f"  {names[e['who']]}: {e['text']}{note}")
    if r["result"]["reason"] == "showdown":
        lines.append(f"Showdown, board [{' '.join(r['board'])}]")
    w = r["result"]["winnings"]
    outcome = "split pot" if w == 0 else (f"{who} wins {int(w)}" if w > 0 else f"{who} loses {int(-w)}")
    lines.append(f"Result: {outcome} ({r['result']['reason']}), final pot {int(r['pot'])}")
    for n in r.get("notes", []):
        lines.append(f"Note by {n['author']} [{n['street']}, repeatable: {n['repeatable']}]: {n['text']}")
    return "\n".join(lines)


def cards(cs) -> list[str]:
    return [RANKS[c >> 2] + SUITS[c & 3] for c in cs]


class Table:
    """One person against the agent. Seat 0 is the small blind, seat 1 the big blind."""

    def __init__(self, agent: Ovb3Agent, next_no: int, on_finish):
        self.agent = agent
        self.rng = random.Random()
        self.lock = threading.Lock()
        self.next_no = next_no  # number of the next hand within the game, from 1
        self.on_finish = on_finish
        self.last = time.time()
        self.thinking = False
        self.thinking_since = 0.0
        self.rev = 0  # grows with every change, so the page can drop stale answers
        self.h = None

    # ------------------------------------------------------------------ hand flow

    def new_hand(self):
        if self.h and not self.h["over"]:
            return
        deck = list(range(52))
        self.rng.shuffle(deck)
        self.h = {
            "no": self.next_no,
            "human": (self.next_no - 1) % 2,  # small blind on odd-numbered hands
            "holes": [deck[0:2], deck[2:4]],
            "board": deck[4:9],
            "history": [],
            "contrib": [50.0, 100.0],
            "bets": [50.0, 100.0],
            "street": 0,
            "actor": 0,
            "last_raise": 100.0,
            "acted": [False, False],
            "over": False,
            "result": None,
            "log": [],
            "pots": {},
        }
        self.rev += 1
        self.advance_bot()

    def legal(self):
        h = self.h
        a, o = h["actor"], 1 - h["actor"]
        stack, opp_stack = STACK - h["contrib"][a], STACK - h["contrib"][o]
        to_call = h["bets"][o] - h["bets"][a]
        legal = ["f", "c"] if to_call > 0 else ["k"]
        raise_range = None
        if stack > to_call and opp_stack > 0:
            legal.append("b")
            cap = min(h["bets"][a] + stack, h["bets"][o] + opp_stack)
            raise_range = ActionRange(min=min(h["bets"][o] + max(h["last_raise"], 100.0), cap), max=cap)
        return legal, raise_range, to_call

    def apply(self, action: str, amount=None, note: str = ""):
        h = self.h
        if h is None or h["over"]:
            raise ValueError("no hand in progress")
        self.rev += 1
        a, o = h["actor"], 1 - h["actor"]
        legal, raise_range, to_call = self.legal()
        if action not in legal:
            raise ValueError(f"action {action} is not legal now")
        who = "you" if a == h["human"] else "ovb3"
        closes = False
        if action == "f":
            self.log(who, "Fold", note)
            return self.finish(winner=o, reason="fold")
        if action == "b":
            amount = int(amount)
            if not (raise_range.min <= amount <= raise_range.max):
                raise ValueError(f"amount must be between {int(raise_range.min)} and {int(raise_range.max)}")
            verb = "Bet" if h["bets"][o] == 0 else "Raise to"
            if amount == raise_range.max:
                verb = "All-in"
            h["last_raise"] = amount - h["bets"][o]
            h["contrib"][a] += amount - h["bets"][a]
            h["bets"][a] = float(amount)
            h["history"].append(f"b{amount}")
            self.log(who, f"{verb} {amount}", note)
        elif action == "c":
            h["contrib"][a] += to_call
            h["bets"][a] = h["bets"][o]
            h["history"].append("c")
            self.log(who, f"Call {int(to_call)}", note)
            closes = not (h["street"] == 0 and a == 0 and h["bets"][a] == 100.0)  # a limp leaves the BB an option
        else:
            h["history"].append("k")
            self.log(who, "Check", note)
            closes = h["acted"][o]
        h["acted"][a] = True
        if not closes:
            h["actor"] = o
            return
        all_in = min(STACK - h["contrib"][0], STACK - h["contrib"][1]) <= 0
        if h["street"] == 3 or all_in:
            return self.finish(winner=None, reason="showdown")
        h["history"].append("_")
        h["street"] += 1
        h["pots"][STREETS[h["street"]]] = sum(h["contrib"])
        h["bets"] = [0.0, 0.0]
        h["last_raise"] = 100.0
        h["acted"] = [False, False]
        h["actor"] = 1

    def finish(self, winner, reason: str):
        h = self.h
        me = h["human"]
        if reason == "showdown":
            mine = evaluate((*h["holes"][me], *h["board"]))
            theirs = evaluate((*h["holes"][1 - me], *h["board"]))
            winner = me if mine > theirs else (1 - me if theirs > mine else None)
        won = 0.0 if winner is None else (h["contrib"][1 - me] if winner == me else -h["contrib"][me])
        h["over"] = True
        h["result"] = {"winnings": won, "reason": reason, "winner": None if winner is None else ("you" if winner == me else "ovb3")}
        shown = 5 if reason == "showdown" else (0, 3, 4, 5)[h["street"]]
        self.next_no += 1
        self.rev += 1
        self.on_finish({
            "game_no": h["no"],
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "position": "SB" if me == 0 else "BB",
            "hero_cards": cards(h["holes"][me]),
            "villain_cards": cards(h["holes"][1 - me]),
            "board": cards(h["board"][:shown]),
            "pots": h["pots"],
            "pot": sum(h["contrib"]),
            "tokens": h["history"],
            "log": h["log"],
            "result": h["result"],
        })

    def log(self, who: str, text: str, note: str = ""):
        self.h["log"].append({"street": STREETS[self.h["street"]], "who": who, "text": text, "note": note})

    # ------------------------------------------------------------------ the agent's turn

    def advance_bot(self):
        h = self.h
        while not h["over"] and h["actor"] != h["human"]:
            a, o = h["actor"], 1 - h["actor"]
            legal, raise_range, _ = self.legal()
            state = GameState(
                street=STREETS[h["street"]],
                common_pot=sum(h["contrib"]) - sum(h["bets"]),
                total_pot=sum(h["contrib"]),
                board_cards="".join(cards(h["board"][: (0, 3, 4, 5)[h["street"]]])),
                is_hand_over=False,
                players=[
                    Player(name="user", stack=STACK - h["contrib"][a], position="SB" if a == 0 else "BB", hole_cards="".join(cards(h["holes"][a]))),
                    Player(name="villain", stack=STACK - h["contrib"][o], position="BB" if a == 0 else "SB", hole_cards=None),
                ],
                legal_actions=legal,
                raise_range=raise_range,
                action_history=list(h["history"]),
                has_gto_wizard_folded=False,
                winnings=None,
                aivat_score=None,
            )
            start = time.time()
            self.thinking, self.thinking_since = True, start
            self.rev += 1
            try:
                request = asyncio.run(self.agent.act(GameServiceResponse(hand_id=0, game=GAME, game_state=state)))
            finally:
                self.thinking = False
                self.rev += 1
            seconds = time.time() - start
            note = f"real-time solve, {seconds:.1f}s" if h["street"] >= 2 and seconds > 0.5 else ""
            action, amount = request.action, request.amount
            if action == "b" and raise_range is not None:
                amount = int(max(raise_range.min, min(amount or 0, raise_range.max)))
            if action not in legal:
                action = "k" if "k" in legal else "c"
            self.apply(action, amount, note)

    # ------------------------------------------------------------------ what the page sees

    def view(self) -> dict | None:
        h = self.h
        if h is None:
            return None
        me = h["human"]
        showdown = h["over"] and h["result"]["reason"] == "showdown"
        hand = {
            "no": h["no"],
            "over": h["over"],
            "street": STREETS[h["street"]],
            "position": "SB" if me == 0 else "BB",
            "hero_cards": cards(h["holes"][me]),
            "villain_cards": cards(h["holes"][1 - me]) if h["over"] else None,
            "showdown": showdown,
            "board": cards(h["board"][: 5 if showdown else (0, 3, 4, 5)[h["street"]]]),
            "pot": sum(h["contrib"]),
            "hero_stack": STACK - h["contrib"][me],
            "villain_stack": STACK - h["contrib"][1 - me],
            "hero_bet": h["bets"][me],
            "villain_bet": h["bets"][1 - me],
            "log": h["log"],
            "result": h["result"],
            "legal": [],
            "turn": False,
        }
        if not h["over"] and h["actor"] == me and not self.thinking:
            hand["turn"] = True
            legal, raise_range, to_call = self.legal()
            hand.update(legal=legal, to_call=to_call, min_raise=raise_range.min if raise_range else None, max_raise=raise_range.max if raise_range else None)
        return hand

    def public(self) -> dict | None:
        """What a spectator may see: no hole cards until the hand is over."""
        h = self.h
        if h is None:
            return None
        v = self.view()
        return {
            "no": v["no"], "over": v["over"], "street": v["street"], "position": v["position"], "board": v["board"],
            "pot": v["pot"], "log": v["log"], "result": v["result"], "thinking": self.thinking,
            "hero_cards": v["hero_cards"] if v["over"] else None,
            "villain_cards": v["villain_cards"] if v["showdown"] else None,
        }




class Seat:
    """One slot while somebody plays a game on it."""

    def __init__(self, slot: int, user: dict, game: dict, table: Table):
        self.slot, self.uid, self.name = slot, user["id"], user["name"]
        self.game_id, self.version, self.target = game["id"], game["agent"], game["target"]
        self.hands, self.total = game["hands"], game["total"]
        self.table = table
        self.done = False
        self.done_at = 0.0
        self.released = False

    def info(self) -> dict:
        return {"id": self.game_id, "version": self.version, "hands": self.hands, "total": self.total,
                "target": self.target, "done": self.done}


class Room:
    """Slots, games, login sessions and storage shared by every connection."""

    def __init__(self, agents: dict[str, Ovb3Agent], db: Db, game_hands: int = GAME_HANDS):
        self.agents, self.db, self.game_hands = agents, db, game_hands
        self.default = "v2" if "v2" in agents else "v1"
        self.lock = threading.Lock()
        self.slots: dict[int, Seat | None] = {n: None for n in range(1, MAX_SEATS + 1)}
        self.seq = 0  # grows whenever a slot is taken or released
        self.boot = secrets.token_hex(4)
        db.pause_active()
        self.seen: dict[int, float] = {}
        self.failures: dict[str, list[float]] = {}
        if not INVITE.exists():
            INVITE.parent.mkdir(parents=True, exist_ok=True)
            INVITE.write_text(secrets.token_urlsafe(6), encoding="utf-8")

    def invite(self) -> str:
        return INVITE.read_text(encoding="utf-8").strip()

    def is_test_email(self, email: str) -> bool:
        try:
            accounts = json.loads(QA_ACCOUNTS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return email.strip().lower() in {a["email"].lower() for a in accounts}

    # ------------------------------------------------------------------ slots

    def _finished(self, seat: Seat, record: dict):
        game = self.db.save_hand(seat.uid, record, seat.version, seat.game_id, seat.slot)
        seat.hands, seat.total = game["hands"], game["total"]
        if game["status"] == "finished":
            seat.done, seat.done_at = True, time.time()

    def _reap(self):
        """Call with the room lock held. Idle players fold and give the slot back; old results are cleared."""
        now = time.time()
        for slot, seat in self.slots.items():
            if seat is None:
                continue
            if seat.done:
                if now - seat.done_at > DONE_SECONDS:
                    self._clear(seat)
            elif now - seat.table.last > IDLE_SECONDS and seat.table.lock.acquire(blocking=False):
                try:
                    self._close(seat, fold=True)
                finally:
                    seat.table.lock.release()

    def _clear(self, seat: Seat):
        seat.released = True
        if self.slots.get(seat.slot) is seat:
            self.slots[seat.slot] = None
            self.seq += 1

    def _close(self, seat: Seat, fold: bool):
        """Call with the table lock held. Ends the seat; an unfinished game becomes resumable."""
        if seat.released:
            return
        t = seat.table
        if fold and t.h is not None and not t.h["over"]:
            t.log("you", "Fold", "left the table")
            t.finish(winner=1 - t.h["human"], reason="fold")
        if not seat.done:
            self.db.set_game(seat.game_id, "paused", None)
        self._clear(seat)

    def take(self, user: dict, slot=None, version=None, game_id=None) -> Seat:
        with self.lock:
            self._reap()
            free = [n for n, s in self.slots.items() if s is None or s.done]
            if slot is not None:
                slot = int(slot)
                if slot not in free:
                    raise ValueError("這個位子已經有人了")
            elif not free:
                raise ValueError("四個位子都有人在玩，你目前是訪客，可以先觀戰，有空位再入座。")
            else:
                slot = free[0]
            if game_id is not None:
                game = self.db.game(int(game_id))
                if game is None or game["user_id"] != user["id"] or game["status"] != "paused":
                    raise ValueError("找不到可以繼續的這一局")
                if game["agent"] not in self.agents:
                    raise ValueError(f"ovb3 {game['agent']} 目前沒有啟用，無法繼續這一局")
                self.db.set_game(game["id"], "active", slot)
            else:
                version = version or self.default
                if version not in self.agents:
                    raise ValueError(f"沒有這個版本：{version}")
                game = self.db.new_game(user["id"], slot, version, self.game_hands)
            old = self.slots[slot]
            if old is not None:
                old.released = True
            seat = Seat(slot, user, game, None)
            seat.table = Table(self.agents[seat.version], seat.hands + 1, lambda rec: self._finished(seat, rec))
            self.slots[slot] = seat
            self.seq += 1
            return seat

    def seat(self, user: dict, slot=None) -> Seat | None:
        with self.lock:
            mine = [s for s in self.slots.values() if s is not None and s.uid == user["id"]]
            if slot is not None:
                mine = [s for s in mine if s.slot == int(slot)]
            if not mine:
                return None
            mine[0].table.last = time.time()
            return mine[0]

    def release(self, slot: int, fold: bool):
        """Blocks until ovb3 has finished thinking on that table."""
        with self.lock:
            seat = self.slots.get(int(slot))
        if seat is None:
            return
        with seat.table.lock:
            with self.lock:
                self._close(seat, fold)

    def leave(self, user: dict, slot=None):
        with self.lock:
            mine = [s.slot for s in self.slots.values() if s is not None and s.uid == user["id"] and (slot is None or s.slot == int(slot))]
        for n in mine:
            self.release(n, fold=True)

    def too_many_failures(self, ip: str) -> bool:
        recent = [t for t in self.failures.get(ip, []) if time.time() - t < 600]
        self.failures[ip] = recent
        return len(recent) >= 10

    # ------------------------------------------------------------------ what the page sees

    def _queue(self, seat: Seat) -> int:
        """How many other tables started waiting for ovb3 before this one."""
        t = seat.table
        return sum(1 for s in self.slots.values() if s is not None and s is not seat and s.table.thinking
                   and s.table.thinking_since < t.thinking_since) if t.thinking else 0

    def state(self, user: dict | None, full: bool = True) -> dict:
        now = time.time()
        if user:
            self.seen[user["id"]] = now
        with self.lock:
            self._reap()
            seats = [s for s in self.slots.values() if s is not None]
            seq = self.seq
        admin = bool(user and user["role"] == "admin")
        slots = []
        for n in self.slots:
            s = next((x for x in seats if x.slot == n), None)
            slots.append({"slot": n, "free": s is None or s.done} if s is None else {
                "slot": n, "free": s.done, "player": s.name, "you": bool(user and s.uid == user["id"]), "game": s.info(),
                "thinking": s.table.thinking})
        finished = self.db.finished_counts()
        playing = {}
        for s in seats:
            if not s.done:
                playing.setdefault(s.uid, []).append(f"桌 {s.slot}：第 {min(s.hands + 1, s.target)} / {s.target} 手（{s.version}）")
        lobby = [{"name": u["name"], "you": bool(user and u["id"] == user["id"]), "admin": u["role"] == "admin", "test": bool(u["is_test"]),
                  "playing": playing.get(u["id"], []), "games": finished.get(u["id"], 0)}
                 for u in self.db.users() if not u["disabled"] and (u["id"] in playing or now - self.seen.get(u["id"], 0) < 90)]
        out = {
            "me": user and {**{k: user[k] for k in ("id", "name", "email", "role")}, "finished": finished.get(user["id"], 0)},
            "admin": admin,
            "versions": sorted(self.agents),
            "default": self.default,
            "solver": "v2" in self.agents,
            "seq": seq,
            "boot": self.boot,
            "target": self.game_hands,
            "slots": slots,
            "lobby": lobby,
            "tables": [],
            "paused": [],
            "session": {"hands": 0, "total": 0, "bb100": 0, "ci": None},
        }
        if user:
            out["session"] = self.db.stats(user["id"])
            out["paused"] = [{"id": g["id"], "version": g["agent"], "hands": g["hands"], "total": g["total"], "target": g["target"],
                              "started": g["started"]} for g in self.db.games(user["id"], "paused") if g["hands"] < g["target"]][:8]
            out["tables"] = [{"slot": s.slot, "rev": s.table.rev, "game": s.info(), "hand": s.table.view(),
                              "thinking": s.table.thinking, "queue": self._queue(s)} for s in seats if s.uid == user["id"]]
            if full:
                out["history"] = [{"id": r["id"], "no": r["no"], "winnings": r["result"]["winnings"], "text": hand_text(r),
                                   "notes": len(r["notes"])} for r in self.db.hands(user["id"], 40)]
        # kept for callers written against the single-table version
        out["seated"] = bool(out["tables"])
        out["hand"] = out["tables"][0]["hand"] if out["tables"] else None
        return out

    def watch(self) -> list[dict]:
        with self.lock:
            self._reap()
            seats = [s for s in self.slots.values() if s is not None]
        return [{"player": s.name, "slot": s.slot, "game": s.info(), "hand": s.table.public()} for s in seats]


def serve(room: Room, port: int):
    db = room.db

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body: bytes, kind: str, status: int = 200, headers: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def json(self, payload, status: int = 200, headers: dict | None = None):
            self.reply(json.dumps(payload).encode(), "application/json", status, headers)

        def token(self) -> str | None:
            jar = SimpleCookie(self.headers.get("Cookie", ""))
            return jar["sid"].value if "sid" in jar else None

        def cookie(self, token: str, age: int) -> dict:
            secure = "; Secure" if self.headers.get("X-Forwarded-Proto") == "https" else ""
            return {"Set-Cookie": f"sid={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={age}{secure}"}

        def ip(self) -> str:
            return self.headers.get("CF-Connecting-IP") or self.client_address[0]

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            user = db.session_user(self.token())
            if url.path in ("/", "/index.html"):
                return self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/state":
                return self.json(room.state(user, full=query.get("lite") != ["1"]))
            if url.path == "/api/watch":
                return self.json({"tables": room.watch(), "max": MAX_SEATS})
            if url.path == "/api/leaderboard":
                return self.json({**db.leaderboard(tests=query.get("tests") == ["1"]), "target": room.game_hands})
            if user is None:
                return self.json({"error": "請先登入"}, 401)
            admin = user["role"] == "admin"
            if url.path == "/api/hands":
                everyone = admin and query.get("all") == ["1"]
                rows = db.hands(None if everyone else user["id"], 500)
                return self.json({"hands": [{"id": r["id"], "no": r["no"], "time": r["time"], "player": r["user_name"],
                                             "winnings": r["result"]["winnings"], "text": hand_text(r),
                                             "notes": r["notes"]} for r in rows]})
            if url.path.startswith("/api/export"):
                everyone = admin and query.get("all") == ["1"]
                rows = list(reversed(db.hands(None if everyone else user["id"])))
                stamp = time.strftime("%Y%m%d-%H%M")
                if url.path.endswith(".json"):
                    body, kind, name = json.dumps(rows, indent=1).encode(), "application/json", f"ovb3-hands-{stamp}.json"
                else:
                    text = "\n\n".join(hand_text(r) for r in rows) or "No finished hands yet."
                    body, kind, name = text.encode("utf-8"), "text/plain; charset=utf-8", f"ovb3-hands-{stamp}.txt"
                return self.reply(body, kind, 200, {"Content-Disposition": f'attachment; filename="{name}"'})
            if url.path == "/api/admin/users" and admin:
                return self.json({"users": [{**u, "stats": db.stats(u["id"])} for u in db.users()],
                                  "overall": db.stats(), "invite": room.invite()})
            self.json({"error": "not found"}, 404)

        def do_POST(self):
            url = urlparse(self.path)
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                return self.json({"error": "cross-site request refused"}, 403)
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > 20000:
                    raise ValueError("request too large")
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("bad request")
                user = db.session_user(self.token())

                if url.path == "/api/register":
                    if not hmac_equal(str(body.get("invite", "")).strip(), room.invite()):
                        raise ValueError("邀請碼不正確")
                    email = str(body.get("email", ""))
                    new = db.register(email, str(body.get("name", "")), str(body.get("password", "")), room.is_test_email(email))
                    return self.json(room.state(new), 200, self.cookie(db.open_session(new["id"]), 14 * 86400))
                if url.path == "/api/login":
                    if room.too_many_failures(self.ip()):
                        raise ValueError("嘗試次數太多，請 10 分鐘後再試")
                    found = db.check_login(str(body.get("email", "")), str(body.get("password", "")))
                    if found is None:
                        room.failures.setdefault(self.ip(), []).append(time.time())
                        raise ValueError("email 或密碼不正確")
                    return self.json(room.state(found), 200, self.cookie(db.open_session(found["id"]), 14 * 86400))
                if url.path == "/api/logout":
                    if user:
                        room.leave(user)
                        room.seen.pop(user["id"], None)
                    db.close_session(self.token())
                    return self.json(room.state(None), 200, self.cookie("", 0))

                if user is None:
                    return self.json({**room.state(None), "error": "請先登入"}, 401)
                admin = user["role"] == "admin"
                slot = body.get("table")
                if url.path == "/api/take":
                    seat = room.take(user, body.get("slot"), body.get("version"), body.get("game_id"))
                    with seat.table.lock:
                        seat.table.new_hand()
                elif url.path == "/api/new":
                    seat = room.seat(user, slot)
                    if seat is None:
                        if slot is not None:
                            raise ValueError("你不在這個位子上")
                        seat = room.take(user)
                    with seat.table.lock:
                        if seat.released:
                            raise ValueError("這個位子已經讓出")
                        if seat.done:
                            raise ValueError("這一局已經打完，請重新入座開新的一局")
                        seat.table.new_hand()
                elif url.path == "/api/act":
                    seat = room.seat(user, slot)
                    if seat is None:
                        raise ValueError("你目前沒有位子，請先入座")
                    with seat.table.lock:
                        if seat.released:
                            raise ValueError("這個位子已經讓出")
                        seat.table.apply(body.get("action"), body.get("amount"))
                        seat.table.advance_bot()
                elif url.path == "/api/leave":
                    room.leave(user, slot)
                elif url.path == "/api/note":
                    hand_id = int(body.get("hand_id"))
                    owner = db.hand_owner(hand_id)
                    if owner is None or (owner != user["id"] and not admin):
                        raise ValueError("找不到這手牌")
                    db.add_note(hand_id, user["id"], str(body.get("street", "")), str(body.get("text", "")), str(body.get("repeatable", "")))
                elif url.path == "/api/admin/user" and admin:
                    target = int(body.get("id"))
                    if target == user["id"]:
                        raise ValueError("不能修改自己的帳號")
                    db.set_user(target, body.get("role"), body.get("disabled"))
                    if body.get("disabled"):
                        room.leave({"id": target})
                elif url.path == "/api/admin/kick" and admin:
                    room.release(int(body.get("slot")), fold=False)  # the hand in progress is cancelled, the game can be resumed
                elif url.path == "/api/admin/purge_tests" and admin:
                    for n, s in list(room.slots.items()):
                        if s is not None and (db.user(s.uid) or {}).get("is_test"):
                            room.release(n, fold=False)
                    return self.json({**room.state(user, full=False), "purged": db.purge_tests()})
                else:
                    return self.json({"error": "not found"}, 404)
                return self.json(room.state(user, full=False))
            except (ValueError, TypeError) as e:
                return self.json({**room.state(db.session_user(self.token()), full=False), "error": str(e)}, 400)

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def hmac_equal(a: str, b: str) -> bool:
    import hmac

    return hmac.compare_digest(a.encode(), b.encode())


def main(port: int = 8765, solver: bool = True, browser: bool = True, db: str = "", game_hands: int = GAME_HANDS):
    agents = {"v1": Ovb3Agent(use_solver=False)}
    if solver:
        v2 = Ovb3Agent(use_solver=True)
        if v2._solver is not None:
            agents["v2"] = v2
            # v3 = v2 with the flop solved in real time; v2 stays the default until v3 is measured
            agents["v3"] = Ovb3Agent(use_solver=True, flop_ms=45000)
            # v4 = v3 with the turn and river solved on the ranges that the flop solution leads to
            agents["v4"] = Ovb3Agent(use_solver=True, flop_ms=45000, carry=True)
    room = Room(agents, Db(Path(db)) if db else Db(), game_hands)
    url = f"http://127.0.0.1:{port}"
    print(f"ovb3 {' and '.join(sorted(agents))} ready at {url}, {MAX_SEATS} slots, {game_hands} hands per game  (Ctrl+C to stop)", flush=True)
    print(f"invite code for registration is in {INVITE}", flush=True)
    if browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    serve(room, port)


if __name__ == "__main__":
    Fire(main)
