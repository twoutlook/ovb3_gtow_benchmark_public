"""Play ovb3 against Slumbot's public API (slumbot.com) as an offline strength check.

Slumbot plays the same game as the benchmark (HUNL, blinds 50/100, 200bb stacks reset
every hand), so the agent is driven through the same GameState it sees on the benchmark.
Nothing here touches the GTO Wizard API or the public leaderboard.

    uv run python -m slumbot --hands 500              # v2 (real-time solving)
    uv run python -m slumbot --hands 500 --solver False --tag v1
"""

import asyncio
import csv
import json
import re
import time
import urllib.request
from pathlib import Path

from fire import Fire

from models import ActionRange, GameServiceResponse, GameState, Player
from ovb3_agent import Ovb3Agent
from sim import GAME, STACK, STREETS

URL = "https://slumbot.com/api/"
RESULTS = Path(__file__).resolve().parents[2] / "results"


def post(endpoint: str, payload: dict, retries: int = 4) -> dict:
    body = json.dumps(payload).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(URL + endpoint, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 + 3 * attempt)


def tokens_of(action: str) -> list[str]:
    """Slumbot 'b200c/kb300' -> benchmark tokens ['b200', 'c', '_', 'k', 'b300']."""
    return ["_" if t == "/" else t for t in re.findall(r"b\d+|[kcf/]", action)]


def build_state(tokens: list[str], me: int, hole: list[str], board: list[str]) -> GameState:
    """me: 0 = small blind, 1 = big blind. Assumes it is `me` to act."""
    contrib = [50.0, 100.0]
    bets = [50.0, 100.0]
    street, actor, last_raise = 0, 0, 100.0
    for t in tokens:
        other = 1 - actor
        if t == "_":
            street += 1
            bets = [0.0, 0.0]
            last_raise = 100.0
            actor = 1
            continue
        if t[0] == "b":
            amount = float(t[1:])
            last_raise = amount - bets[other]
            contrib[actor] += amount - bets[actor]
            bets[actor] = amount
        elif t == "c":
            contrib[actor] += bets[other] - bets[actor]
            bets[actor] = bets[other]
        actor = other
    if actor != me:
        raise RuntimeError(f"not our turn: tokens={tokens} me={me}")
    other = 1 - me
    stack, opp_stack = STACK - contrib[me], STACK - contrib[other]
    to_call = bets[other] - bets[me]
    legal = ["f", "c"] if to_call > 0 else ["k"]
    raise_range = None
    if stack > to_call and opp_stack > 0:
        legal.append("b")
        cap = min(bets[me] + stack, bets[other] + opp_stack)
        raise_range = ActionRange(min=min(bets[other] + max(last_raise, 100.0), cap), max=cap)
    return GameState(
        street=STREETS[street],
        common_pot=sum(contrib) - sum(bets),
        total_pot=sum(contrib),
        board_cards="".join(board[: (0, 3, 4, 5)[street]]),
        is_hand_over=False,
        players=[
            Player(name="user", stack=stack, position="SB" if me == 0 else "BB", hole_cards="".join(hole)),
            Player(name="villain", stack=opp_stack, position="BB" if me == 0 else "SB", hole_cards=None),
        ],
        legal_actions=legal,
        raise_range=raise_range,
        action_history=tokens,
        has_gto_wizard_folded=False,
        winnings=None,
        aivat_score=None,
    )


async def play_hand(agent: Ovb3Agent, token: str | None) -> tuple[dict, str | None]:
    r = await asyncio.to_thread(post, "new_hand", {"token": token} if token else {})
    while True:
        if "error_msg" in r:
            raise RuntimeError(f"slumbot error: {r['error_msg']}")
        token = r.get("token", token)
        if "winnings" in r:
            return r, token
        me = 1 - r["client_pos"]  # Slumbot: client_pos 0 = big blind, 1 = small blind
        state = build_state(tokens_of(r["action"]), me, r["hole_cards"], r["board"])
        request = await agent.act(GameServiceResponse(hand_id=0, game=GAME, game_state=state))
        incr = f"b{int(request.amount)}" if request.action == "b" else request.action
        r = await asyncio.to_thread(post, "act", {"token": token, "incr": incr})


def summary(values: list[float]) -> str:
    n = len(values)
    if n < 2:
        return "n/a"
    mean = sum(values) / n
    std = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5
    return f"{mean:+.1f} bb/100 (+/- {1.96 * std / n**0.5:.1f})"


async def run(hands: int = 200, solver: bool = True, tag: str = "", seed: int | None = None, preflop: str = ""):
    tag = tag or ("v2" if solver else "v1")
    agent = Ovb3Agent(seed=seed, use_solver=solver, preflop=preflop or None)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"slumbot_{tag}.csv"
    new = not path.exists()
    raw, adjusted, errors, token = [], [], 0, None
    if not new:  # resume: earlier hands in the file count towards the target and the summary
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                raw.append(float(row["winnings"]))
                adjusted.append(float(row["winnings"]) - float(row["baseline_winnings"]))
        print(f"resuming {path.name} with {len(raw)} hands already played", flush=True)
    played_before = len(raw)
    start = time.time()
    with path.open("a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(["time", "client_pos", "hole", "board", "action", "bot_hole", "winnings", "baseline_winnings"])
        while len(raw) < hands and errors < 25:
            try:
                r, token = await play_hand(agent, token)
            except Exception as e:
                errors += 1
                token = None
                print(f"hand abandoned: {e}", flush=True)
                continue
            won, base = float(r["winnings"]), float(r.get("baseline_winnings", 0))
            raw.append(won)
            adjusted.append(won - base)
            out.writerow(
                [int(time.time()), r["client_pos"], "".join(r["hole_cards"]), "".join(r["board"]), r["action"],
                 "".join(r.get("bot_hole_cards", [])), won, base]
            )
            f.flush()
            if len(raw) % 100 == 0:
                print(f"{len(raw)} hands: raw {summary(raw)}, minus baseline {summary(adjusted)}", flush=True)
    n = len(raw)
    print(f"ovb3 {tag} vs slumbot: {n} hands, raw {summary(raw)}, minus baseline {summary(adjusted)}")
    print(f"abandoned hands: {errors}, {(time.time() - start) / max(n - played_before, 1) * 1000:.0f} ms/hand, solver: {agent.stats}")


if __name__ == "__main__":
    Fire(lambda **kwargs: asyncio.run(run(**kwargs)))
