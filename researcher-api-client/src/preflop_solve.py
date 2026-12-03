"""Solve 200bb heads-up preflop ranges with our own postflop solver.

Method (the usual "preflop solver" construction):
  1. Fix a small preflop tree (limp / raise / 3-bet / 4-bet / 5-bet / all-in).
  2. For every way of seeing a flop, solve the postflop game on a sample of flops with the
     current ranges and record each hand's expected value for both players.
  3. Run CFR on the preflop tree using those per-hand values at the leaves.
  4. Rebuild the ranges from the new strategy and repeat from 2.

    uv run python -m preflop_solve --iterations 3 --flops 30

Everything is cached under data/preflop/, so an interrupted run resumes where it stopped.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
from fire import Fire

from ovb3_agent import BB, COMBO_CLASS, COMBOS, RANKS, SB, SUITS, Hand, Ovb3Agent, evaluate, hand_class
from solver_client import SolverClient

DATA = Path(__file__).resolve().parents[2] / "data" / "preflop"
STACK = 20000
CLASSES = sorted(set(COMBO_CLASS))
INDEX = {c: i for i, c in enumerate(CLASSES)}
COMBO_INDEX = np.array([INDEX[c] for c in COMBO_CLASS])
PRIOR = np.bincount(COMBO_INDEX, minlength=169) / 1326.0
FLOOR = 0.002  # every hand keeps a trace of weight so the solver reports a value for it
SIZES = {"flop_sizes": ["50%", "100%"], "turn_sizes": ["66%", "a"], "river_sizes": ["75%", "a"]}

# name -> (benchmark-style tokens that reach the flop, pot at the flop)
POSTFLOP = {
    "limp": (["c", "k", "_"], 200),
    "lr": (["c", "b400", "c", "_"], 800),
    "l3b": (["c", "b400", "b1300", "c", "_"], 2600),
    "l4b": (["c", "b400", "b1300", "b3200", "c", "_"], 6400),
    "srp": (["b250", "c", "_"], 500),
    "3bp": (["b250", "b1000", "c", "_"], 2000),
    "4bp": (["b250", "b1000", "b2400", "c", "_"], 4800),
    "5bp": (["b250", "b1000", "b2400", "b5400", "c", "_"], 10800),
}


def N(player, *options):
    return {"player": player, "options": list(options)}


def fold(loser, lost):
    return {"fold": loser, "lost": lost}


def line(first, sizes, spots, start_lost):
    """A raising war: players alternate fold / call (see a flop) / raise, ending in an all-in."""
    # sizes: successive raise-to amounts after the first bet; spots: postflop spot when each is called
    def build(i, player, to_call_lost):
        raise_to = sizes[i] if i < len(sizes) else None
        options = [("f", fold(player, to_call_lost)), ("c", {"post": spots[i]} if i < len(spots) else {"allin": True})]
        if i < len(sizes):
            options.append((f"r{raise_to}", build(i + 1, 1 - player, first[i])))
        elif i == len(sizes):
            options.append(("allin", build(i + 1, 1 - player, first[i])))
        return N(player, *options)

    return build


# after SB raises to 250: BB may 3-bet to 1000, SB 4-bet to 2400, BB 5-bet to 5400, SB shove
_RAISED = line([250, 1000, 2400, 5400], [1000, 2400, 5400], ["srp", "3bp", "4bp", "5bp"], 100)
# after SB limps and BB raises to 400: SB 3-bet to 1300, BB 4-bet to 3200, SB shove
_LIMPED = line([400, 1300, 3200], [1300, 3200], ["lr", "l3b", "l4b"], 100)

TREE = N(
    SB,
    ("f", fold(SB, 50)),
    ("limp", N(BB, ("k", {"post": "limp"}), ("r400", _LIMPED(0, SB, 100)))),
    ("r250", _RAISED(0, BB, 100)),
)


def card_str(c: int) -> str:
    return RANKS[c >> 2] + SUITS[c & 3]


def card_of(s: str) -> int:
    return RANKS.index(s[0]) * 4 + SUITS.index(s[1])


# --------------------------------------------------------------------------- all-in equity


def equity_matrix(deals: int = 3_000_000) -> np.ndarray:
    """169 x 169 preflop all-in equity of the row class against the column class (Monte Carlo)."""
    path = DATA / "equity.npy"
    if path.exists():
        return np.load(path)
    rng = random.Random(11)
    win = np.zeros((169, 169))
    cnt = np.zeros((169, 169))
    deck = list(range(52))
    start = time.time()
    for n in range(deals):
        d = rng.sample(deck, 9)
        a = evaluate((d[0], d[1], *d[4:]))
        b = evaluate((d[2], d[3], *d[4:]))
        i, j = INDEX[hand_class(d[0], d[1])], INDEX[hand_class(d[2], d[3])]
        s = 1.0 if a > b else (0.0 if b > a else 0.5)
        win[i, j] += s
        win[j, i] += 1.0 - s
        cnt[i, j] += 1
        cnt[j, i] += 1
        if n and n % 500_000 == 0:
            print(f"  equity: {n} deals, {time.time() - start:.0f}s", flush=True)
    eq = np.where(cnt > 0, win / np.maximum(cnt, 1), 0.5)
    np.save(path, eq)
    return eq


# --------------------------------------------------------------------------- postflop values


def chart_reach() -> dict:
    """Starting ranges: the v1 preflop charts, as class reach for each postflop spot."""
    agent = Ovb3Agent(use_solver=False)
    out = {}
    for name, (tokens, _pot) in POSTFLOP.items():
        hand = Hand(tokens, "flop", float(STACK))
        pair = []
        for player in (SB, BB):
            w = np.array(agent._preflop_range(hand, player), dtype=float)
            cls = np.bincount(COMBO_INDEX, weights=w, minlength=169) / np.bincount(COMBO_INDEX, minlength=169)
            pair.append(cls / max(cls.max(), 1e-9))
        out[name] = pair
    return out


def solver_range(reach: np.ndarray, dead: set) -> list:
    top = max(reach.max(), 1e-9)
    return [
        (card_str(a) + card_str(b), round(max(float(reach[COMBO_INDEX[i]]) / top, FLOOR), 4))
        for i, (a, b) in enumerate(COMBOS)
        if a not in dead and b not in dead
    ]


def postflop_values(reach: dict, flops: list, folder: Path, client: SolverClient, names=None) -> dict:
    """Per-class expected value at the flop for both players in every postflop spot."""
    folder.mkdir(parents=True, exist_ok=True)
    values = {}
    for name in names or POSTFLOP:
        pot = POSTFLOP[name][1]
        total = [np.zeros(169), np.zeros(169)]
        weight = [np.zeros(169), np.zeros(169)]
        for flop in flops:
            file = folder / f"{name}_{''.join(card_str(c) for c in flop)}.json"
            if file.exists():
                rec = json.loads(file.read_text())
            else:
                start = time.time()
                reply = client.request({
                    "board": "".join(card_str(c) for c in flop),
                    "oop": solver_range(reach[name][BB], set(flop)),
                    "ip": solver_range(reach[name][SB], set(flop)),
                    "pot": pot, "stack": STACK - pot // 2, "history": [], "hero": 0, "hand": "",
                    **SIZES, "max_iter": 250, "target": 0.01, "max_memory_gb": 40.0, "dump": True,
                })
                rec = {"seconds": round(time.time() - start, 1), "exploitability": reply["exploitability"],
                       "memory_gb": reply["memory_gb"], "ev": {}}
                for solver_player, player in ((0, BB), (1, SB)):
                    s = np.zeros(169)
                    n = np.zeros(169)
                    for h, ev in zip(reply["hands"][solver_player], reply["root_ev"][solver_player]):
                        k = INDEX[hand_class(card_of(h[0:2]), card_of(h[2:4]))]
                        s[k] += ev
                        n[k] += 1
                    rec["ev"][str(player)] = [round(float(x), 2) for x in s / np.maximum(n, 1)]
                    rec.setdefault("live", {})[str(player)] = [int(x) for x in n]
                file.write_text(json.dumps(rec))
                print(f"  {name} {file.stem.split('_')[1]}: {rec['seconds']}s, {rec['memory_gb']:.1f} GB, "
                      f"exploitability {rec['exploitability'] / pot * 100:.2f}% pot", flush=True)
            for player in (SB, BB):
                live = np.array(rec["live"][str(player)]) > 0
                total[player] += np.where(live, rec["ev"][str(player)], 0.0)
                weight[player] += live
        values[name] = {p: total[p] / np.maximum(weight[p], 1) for p in (SB, BB)}
    return values


# --------------------------------------------------------------------------- preflop CFR


class Cfr:
    def __init__(self, values: dict, equity: np.ndarray):
        self.values, self.equity = values, equity
        self.regret, self.average = {}, {}

    def run(self, iterations: int = 3000):
        ones = np.ones(169)
        for t in range(1, iterations + 1):
            self.walk(TREE, "", [ones, ones], t)
        return self.strategy()

    def walk(self, node, path, reach, t):
        """Returns counterfactual values (per class) for SB and BB."""
        if "fold" in node:
            sign = -1.0 if node["fold"] == SB else 1.0  # from the small blind's point of view
            m = [float(PRIOR @ reach[SB]), float(PRIOR @ reach[BB])]
            return [np.full(169, sign * node["lost"] * m[BB]), np.full(169, -sign * node["lost"] * m[SB])]
        if "post" in node:
            pot = POSTFLOP[node["post"]][1]
            ev = self.values[node["post"]]
            m = [float(PRIOR @ reach[SB]), float(PRIOR @ reach[BB])]
            return [(ev[SB] - pot / 2) * m[BB], (ev[BB] - pot / 2) * m[SB]]
        if "allin" in node:
            e = (2 * self.equity - 1) * STACK
            return [e @ (PRIOR * reach[BB]), e @ (PRIOR * reach[SB])]
        p = node["player"]
        k = len(node["options"])
        regret = self.regret.setdefault(path, np.zeros((k, 169)))
        positive = np.maximum(regret, 0)
        norm = positive.sum(axis=0)
        sigma = np.where(norm > 0, positive / np.maximum(norm, 1e-12), 1.0 / k)
        child = []
        for a, (label, nxt) in enumerate(node["options"]):
            r = list(reach)
            r[p] = reach[p] * sigma[a]
            child.append(self.walk(nxt, f"{path}/{label}", r, t))
        mine = np.array([c[p] for c in child])
        value = (sigma * mine).sum(axis=0)
        self.regret[path] = np.maximum(regret + mine - value, 0)  # CFR+
        self.average[path] = self.average.get(path, np.zeros((k, 169))) + t * reach[p] * sigma
        out = [None, None]
        out[p] = value
        out[1 - p] = sum(c[1 - p] for c in child)
        return out

    def strategy(self) -> dict:
        out = {}
        for path, acc in self.average.items():
            norm = acc.sum(axis=0)
            out[path] = np.where(norm > 0, acc / np.maximum(norm, 1e-12), 1.0 / len(acc))
        return out


def reach_from(strategy: dict) -> dict:
    """Class reach of both players at every postflop spot under `strategy`."""
    out = {}

    def walk(node, path, reach):
        if "post" in node:
            out[node["post"]] = [reach[SB].copy(), reach[BB].copy()]
        if "player" not in node:
            return
        p = node["player"]
        for a, (label, nxt) in enumerate(node["options"]):
            r = list(reach)
            r[p] = reach[p] * strategy[path][a]
            walk(nxt, f"{path}/{label}", r)

    walk(TREE, "", [np.ones(169), np.ones(169)])
    return out


def describe(strategy: dict) -> str:
    """Overall frequencies at the main decision points, as percentages of the arriving range."""
    lines = []

    def walk(node, path, reach, depth):
        if "player" not in node:
            return
        p = node["player"]
        mass = float(PRIOR @ reach[p])
        parts = []
        for a, (label, _nxt) in enumerate(node["options"]):
            parts.append(f"{label} {float(PRIOR @ (reach[p] * strategy[path][a])) / max(mass, 1e-12) * 100:.1f}%")
        lines.append(f"  {'SB' if p == SB else 'BB'} at '{path or 'root'}': " + ", ".join(parts))
        for a, (label, nxt) in enumerate(node["options"]):
            r = list(reach)
            r[p] = reach[p] * strategy[path][a]
            walk(nxt, f"{path}/{label}", r, depth + 1)

    walk(TREE, "", [np.ones(169), np.ones(169)], 0)
    return "\n".join(lines)


def main(iterations: int = 3, flops: int = 30, seed: int = 2026, spots: str = ""):
    DATA.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    sample = [tuple(sorted(rng.sample(range(52), 3))) for _ in range(flops)]
    names = [s for s in spots.split(",") if s] or None
    client = SolverClient()
    reach = chart_reach()
    previous = None
    for it in range(iterations):
        start = time.time()
        print(f"iteration {it}: solving {len(names or POSTFLOP) * flops} flop spots", flush=True)
        values = postflop_values(reach, sample, DATA / f"iter{it}", client, names)
        if names:
            return
        equity = equity_matrix()
        strategy = Cfr(values, equity).run()
        (DATA / f"strategy_iter{it}.json").write_text(json.dumps(
            {"classes": CLASSES, "nodes": {p: {lab: [round(float(x), 4) for x in s[a]]
                                               for a, (lab, _n) in enumerate(node_at(p)["options"])}
                                           for p, s in strategy.items()}}))
        if previous is not None:
            change = max(float(np.abs(strategy[p] - previous[p]).mean()) for p in strategy)
            print(f"  largest mean change of any node vs the previous iteration: {change:.3f}", flush=True)
        previous = strategy
        print(describe(strategy), flush=True)
        new = reach_from(strategy)
        for name in reach:  # damped update of the ranges used for the next round of postflop solves
            for p in (SB, BB):
                reach[name][p] = new[name][p] if it == 0 else 0.5 * reach[name][p] + 0.5 * new[name][p]
        print(f"iteration {it} done in {(time.time() - start) / 60:.0f} min", flush=True)


def save_strategy(strategy: dict, file):
    file.write_text(json.dumps(
        {"classes": CLASSES, "nodes": {p: {lab: [round(float(x), 4) for x in s[a]]
                                           for a, (lab, _n) in enumerate(node_at(p)["options"])}
                                       for p, s in strategy.items()}}))


def load_strategy(file) -> dict:
    nodes = json.loads(file.read_text())["nodes"]
    return {p: np.array([nodes[p][lab] for lab, _n in node_at(p)["options"]]) for p in nodes}


def averaged(iterations: int = 10, flops: int = 12, seed: int = 2026, first: int = 3):
    """Continue after `main`, which swung from one extreme to the other between rounds.

    Each round solves a fresh sample of flops with the current ranges, then folds the new
    per-hand values and the new ranges into running averages with weight 1/(round+1), so
    every round moves the result less than the one before. Rounds 0..first-1 are the ones
    `main` already solved. State is kept in data/preflop/averaged.npz, so a stopped run
    continues where it was.
    """
    client = SolverClient()
    equity = equity_matrix()
    state = DATA / "averaged.npz"
    names = list(POSTFLOP)
    if state.exists():
        z = np.load(state)
        done, values_sum, reach_avg = int(z["done"]), z["values_sum"], z["reach_avg"]
    else:
        rng = random.Random(seed)
        sample = [tuple(sorted(rng.sample(range(52), 3))) for _ in range(30)]
        values_sum = np.zeros((len(names), 2, 169))
        reach_avg = np.zeros((len(names), 2, 169))
        for it in range(first):
            v = postflop_values(None, sample, DATA / f"iter{it}", client)  # all cached
            r = reach_from(load_strategy(DATA / f"strategy_iter{it}.json"))
            for i, name in enumerate(names):
                for p in (SB, BB):
                    values_sum[i, p] += v[name][p]
                    reach_avg[i, p] += r[name][p] / first
        done = first
        np.savez(state, done=done, values_sum=values_sum, reach_avg=reach_avg)
    previous = None
    for it in range(done, first + iterations):
        start = time.time()
        rng = random.Random(seed * 1000 + it)
        sample = [tuple(sorted(rng.sample(range(52), 3))) for _ in range(flops)]
        print(f"round {it}: solving {len(names) * flops} flop spots", flush=True)
        reach = {name: [reach_avg[i, SB], reach_avg[i, BB]] for i, name in enumerate(names)}
        v = postflop_values(reach, sample, DATA / f"iter{it}", client)
        for i, name in enumerate(names):
            for p in (SB, BB):
                values_sum[i, p] += v[name][p]
        values = {name: {p: values_sum[i, p] / (it + 1) for p in (SB, BB)} for i, name in enumerate(names)}
        strategy = Cfr(values, equity).run()
        save_strategy(strategy, DATA / f"strategy_avg{it}.json")
        new = reach_from(strategy)
        for i, name in enumerate(names):
            for p in (SB, BB):
                reach_avg[i, p] += (new[name][p] - reach_avg[i, p]) / (it + 1)
        np.savez(state, done=it + 1, values_sum=values_sum, reach_avg=reach_avg)
        if previous is not None:
            change = max(float(np.abs(strategy[p] - previous[p]).mean()) for p in strategy)
            print(f"  largest mean change of any node vs the previous round: {change:.3f}", flush=True)
        previous = strategy
        print(describe(strategy), flush=True)
        print(f"round {it} done in {(time.time() - start) / 60:.0f} min", flush=True)


def node_at(path: str) -> dict:
    node = TREE
    for label in [x for x in path.split("/") if x]:
        node = dict(node["options"])[label]
    return node


if __name__ == "__main__":
    Fire({"run": main, "averaged": averaged})
