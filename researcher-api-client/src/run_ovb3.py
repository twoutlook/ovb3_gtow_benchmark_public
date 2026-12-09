"""Play benchmark hands as ovb3, reading the API key from the .env file in D:/benchmark-gtow.

    uv run python run_ovb3.py --num-hands 100

Every hand played here counts on the public leaderboard.

Unlike the reference runner in main.py this one survives network trouble: a failed request is
retried, a hand whose state is unclear is looked up again under /hands/in-progress and played on,
and hands left open by an earlier run are finished first. It stops at the daily or monthly cap.
The log keeps one line per hand (id and chips) for bookkeeping only; benchmark data is not used
to tune the agent (Terms of Service 4.1).
"""

import asyncio
import csv
import time
from pathlib import Path

import httpx
from fire import Fire

from models import GameServiceResponse
from ovb3_agent import Ovb3Agent
from solver_client import gto_client
from version_eval import close_window, official, open_window

ROOT = Path(__file__).resolve().parents[2]
URL = "https://researcher.gtowizard.com"
GAME = "HUNL 200BB"
BUSY = (429, 502, 503, 504)
LOG = ROOT / "results" / "benchmark_hands.csv"
RUNLOG = ROOT / "results" / "run_ovb3.log"


class CapReached(Exception):
    pass


def _load_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("GTOW_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("GTOW_API_KEY not found in .env")


def say(text: str):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    try:  # own log file: a pipe may hold the console output back until the run ends
        with RUNLOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


class Runner:
    def __init__(self, client: httpx.AsyncClient, agent: Ovb3Agent, version: str):
        self.client, self.agent, self.version = client, agent, version
        self.done = 0
        self.chips = 0.0
        self.unknown = 0  # hands that ended while we could not see the result
        self.stop = False

    async def request(self, method: str, url: str, **kw) -> httpx.Response:
        """Retry network errors and 'engine busy' for up to about an hour; other errors are returned."""
        delay = 2.0
        for attempt in range(120):
            try:
                r = await self.client.request(method, url, **kw)
            except httpx.HTTPError as e:
                if attempt % 10 == 0:
                    say(f"network error {type(e).__name__} on {url}, retrying")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 32)
                continue
            if r.status_code in BUSY and "maximum number of hands" not in r.text:
                await asyncio.sleep(delay)
                delay = min(delay * 2, 32)
                continue
            return r
        raise RuntimeError(f"gave up on {url}")

    async def in_progress(self) -> dict:
        r = await self.request("GET", "/hands/in-progress", params={"game_name": GAME})
        r.raise_for_status()
        return {h["hand_id"]: GameServiceResponse(**h) for h in r.json()}

    async def finish(self, state: GameServiceResponse):
        """Play one hand from `state` to its end."""
        hand_id = state.hand_id
        while not state.game_state.is_hand_over:
            action = await self.agent.act(state)
            r = await self.request("POST", f"/hands/{hand_id}/act", json=action.model_dump())
            if r.status_code >= 400:  # our view of the hand may be stale: look it up again
                say(f"hand {hand_id}: act {action.action} -> {r.status_code} {r.text[:120]}")
                open_hands = await self.in_progress()
                if hand_id not in open_hands:
                    self.unknown += 1
                    self.record(hand_id, None)
                    return
                if open_hands[hand_id].game_state.action_history == state.game_state.action_history:
                    raise RuntimeError(f"hand {hand_id}: the same action is refused again: {r.text[:200]}")
                state = open_hands[hand_id]
                continue
            state = GameServiceResponse(**r.json())
        self.chips += state.game_state.winnings or 0.0
        self.record(hand_id, state.game_state.winnings)

    def record(self, hand_id: int, winnings):
        self.done += 1
        new = not LOG.exists()
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "version", "hand_id", "winnings"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), self.version, hand_id, "" if winnings is None else winnings])
        if self.done % 25 == 0:
            say(f"{self.done} hands, {self.chips / 100 / max(self.done - self.unknown, 1) * 100:+.1f} bb/100 raw (luck included), solver {self.agent.stats}")

    async def new_hand(self):
        r = await self.request("POST", "/hands", json={"game_name": GAME})
        if r.status_code in (409, 429) and "maximum number of hands" in r.text:
            raise CapReached(r.text[:200])
        r.raise_for_status()
        await self.finish(GameServiceResponse(**r.json()))

    async def worker(self, quota: list):
        while quota and not self.stop:
            quota.pop()
            try:
                await self.new_hand()
            except CapReached as e:
                say(f"cap reached, stopping: {e}")
                self.stop = True
            except Exception as e:
                say(f"hand failed: {type(e).__name__}: {e}")
                await asyncio.sleep(5)


async def main(num_hands: int, concurrent: int, preflop: str, version: str, flop_ms: int):
    agent = Ovb3Agent(use_solver=True, preflop=preflop or None, flop_ms=flop_ms, carry=version in ("v4", "v5", "v6"),
                      flop_solver=gto_client() if version in ("v5", "v6") else None, flop_fit=version == "v6")  # v5: flop on the GPU (GTOpen)
    if agent._solver is None:
        raise SystemExit("the solver service is not available; refusing to play real hands without it")
    limits = httpx.Limits(max_keepalive_connections=concurrent, max_connections=concurrent * 2)
    headers = {"X-API-Key": _load_key(), "User-Agent": "Mozilla/5.0"}
    async with httpx.AsyncClient(base_url=URL, headers=headers, timeout=180, limits=limits) as client:
        run = Runner(client, agent, version)
        left = await run.in_progress()
        if left:
            say(f"finishing {len(left)} hands left open by an earlier run")
            for state in left.values():
                try:
                    await run.finish(state)
                except Exception as e:
                    say(f"open hand {state.hand_id} failed: {type(e).__name__}: {e}")
        say(f"playing {num_hands} hands as ovb3 {version}, {concurrent} at a time")
        # one window per run in versions.json, so that versions can be compared by official result
        window = open_window(version, {"concurrent": concurrent, "flop_ms": flop_ms, "preflop": preflop})
        began = time.time()
        quota = list(range(num_hands))
        try:
            await asyncio.gather(*(run.worker(quota) for _ in range(concurrent)))
        finally:
            st = agent.stats
            close_window(window, {
                "hands": run.done, "unknown": run.unknown, "minutes": round((time.time() - began) / 60, 1),
                "turn_river_solves": st["solved"], "turn_river_ms": round(st["solve_ms"] / max(st["solved"], 1)),
                "turn_river_errors": st["solver_errors"], "flop_solves": st["flop_solved"],
                "flop_ms": round(st["flop_ms"] / max(st["flop_solved"], 1)), "flop_errors": st["flop_errors"],
                "flop_gap_pct_pot": round(st["flop_expl"] / max(st["flop_solved"], 1) * 100, 2),
                "carry": st["carry"], "carry_miss": st["carry_miss"],
                "gto": st["gto"], "gto_fallback": st["gto_fallback"], "last_error": st["last_error"],
            })
        try:
            say(f"official for this run: {official(window, None)}")
        except Exception as e:
            say(f"could not read the official result of this run: {e}")
        say(f"finished: {run.done} hands this run, {run.unknown} with unknown result, solver {agent.stats}")
        r = await run.request("GET", "/results", params={"game_name": GAME})
        say(f"official: {r.text[:600]}")


def run(num_hands: int = 100, num_concurrent_hands: int = 4, preflop: str = "", version: str = "v2", flop_ms: int = 0):
    """`flop_ms` > 0 plays v3 (flop solved in real time): use --num-concurrent-hands 1, because solves
    queue behind one another and every action has a 180 s limit."""
    asyncio.run(main(num_hands, num_concurrent_hands, preflop, version, flop_ms))


if __name__ == "__main__":
    Fire(run)
