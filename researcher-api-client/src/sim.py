"""Offline heads-up simulator that mimics the benchmark API's game state.

Used to check ovb3 for crashes / illegal actions and to measure it against baseline
agents without touching the public leaderboard:

    uv run python -m sim run --hands 2000 --opponent check_call
    uv run python -m sim duel --a v4 --b v3 --deals 100
"""

import asyncio
import random
import time

from fire import Fire

from models import ActionRange, GameModel, GameServiceResponse, GameState, Player
from ovb3_agent import RANKS, SUITS, Ovb3Agent, evaluate
from solver_client import SolverClient, gto_client
from poker_agent import AllinAgent, AlwaysFoldAgent, CheckCallAgent, RandomUniformAgent

STACK = 20000
GAME = GameModel(
    game_id=1, game_name="HUNL 200BB", game_format="HUNL", starting_stack=STACK, blinds=[50, 100], stack_reset_per_hand=True
)
STREETS = ("preflop", "flop", "turn", "river")
OPPONENTS = {
    "check_call": CheckCallAgent,
    "random": RandomUniformAgent,
    "allin": AllinAgent,
    "fold": AlwaysFoldAgent,
    "ovb3": Ovb3Agent,
    "v1": lambda: Ovb3Agent(use_solver=False),  # equity rules only, no real-time solving
}


def version(name: str, flop_ms: int, seed: int | None = None, own_solver: bool = False) -> Ovb3Agent:
    """v1 rules; v2 solves turn and river; v3 also solves the flop; v4 carries the flop ranges to the turn;
    v5 = v4 with the flop solved by GTOpen on the GPU; v6 = v5 with real bet sizes put into the GTOpen tree."""
    solver = SolverClient() if own_solver and name != "v1" else None
    return Ovb3Agent(seed=seed, use_solver=name != "v1", flop_ms=flop_ms if name in ("v3", "v4", "v5", "v6") else 0,
                     carry=name in ("v4", "v5", "v6"), solver=solver,
                     flop_solver=gto_client() if name in ("v5", "v6") else None, flop_fit=name == "v6")


def card_str(cards) -> str:
    return "".join(RANKS[c >> 2] + SUITS[c & 3] for c in cards)


async def play_hand(agents, rng, counters, deck=None) -> float:
    """agents[0] is the small blind. Returns chips won by agents[0]."""
    if deck is None:
        deck = list(range(52))
        rng.shuffle(deck)
    holes = [deck[0:2], deck[2:4]]
    full_board = deck[4:9]
    history = []
    contrib = [50.0, 100.0]  # total chips put in
    bets = [50.0, 100.0]  # this round
    street = 0
    actor = 0
    last_raise = 100.0
    acted = [False, False]
    while True:
        other = 1 - actor
        stack = STACK - contrib[actor]
        opp_stack = STACK - contrib[other]
        to_call = bets[other] - bets[actor]
        legal = ["f", "c"] if to_call > 0 else ["k"]
        raise_range = None
        if stack > to_call and opp_stack > 0:
            legal.append("b")
            cap = min(bets[actor] + stack, bets[other] + opp_stack)
            raise_range = ActionRange(min=min(bets[other] + max(last_raise, 100.0), cap), max=cap)
        board = full_board[: (0, 3, 4, 5)[street]]
        state = GameState(
            street=STREETS[street],
            common_pot=sum(contrib) - sum(bets),
            total_pot=sum(contrib),
            board_cards=card_str(board),
            is_hand_over=False,
            players=[
                Player(name="user", stack=stack, position="SB" if actor == 0 else "BB", hole_cards=card_str(holes[actor])),
                Player(name="villain", stack=opp_stack, position="BB" if actor == 0 else "SB", hole_cards=None),
            ],
            legal_actions=legal,
            raise_range=raise_range,
            action_history=list(history),
            has_gto_wizard_folded=False,
            winnings=None,
            aivat_score=None,
        )
        request = await agents[actor].act(GameServiceResponse(hand_id=0, game=GAME, game_state=state))
        action = request.action
        if action not in legal:
            counters["illegal"] += 1
            raise AssertionError(f"illegal action {action} (legal {legal}) history={history}")
        acted[actor] = True
        closes = False
        if action == "f":
            return contrib[1] if actor == 1 else -contrib[0]
        if action == "b":
            amount = request.amount
            if not (raise_range.min <= amount <= raise_range.max):
                counters["illegal"] += 1
                raise AssertionError(f"bad amount {amount} not in {raise_range} history={history}")
            last_raise = amount - bets[other]
            contrib[actor] += amount - bets[actor]
            bets[actor] = amount
            history.append(f"b{int(amount)}")
        elif action == "c":
            contrib[actor] += to_call
            bets[actor] = bets[other]
            history.append("c")
            closes = not (street == 0 and actor == 0 and bets[actor] == 100.0)  # limp leaves the BB an option
        else:
            history.append("k")
            closes = acted[other]
        if closes:
            all_in = min(STACK - contrib[0], STACK - contrib[1]) <= 0
            if street == 3 or all_in:
                a = evaluate((*holes[0], *full_board))
                b = evaluate((*holes[1], *full_board))
                return contrib[1] if a > b else (-contrib[0] if b > a else 0.0)
            history.append("_")
            street += 1
            bets = [0.0, 0.0]
            last_raise = 100.0
            acted = [False, False]
            actor = 1
        else:
            actor = other


async def run(hands: int = 1000, opponent: str = "check_call", seed: int = 1, solver: bool = True, preflop: str = "", flop_ms: int = 0):
    """`preflop`: solved preflop strategy file for the hero (v3); empty = built-in charts."""
    rng = random.Random(seed)
    hero = Ovb3Agent(seed=seed, use_solver=solver, preflop=preflop or None, flop_ms=flop_ms)
    villain = OPPONENTS[opponent]()
    counters = {"illegal": 0}
    total = 0.0
    squares = 0.0
    start = time.time()
    for n in range(hands):
        if n % 2 == 0:
            won = await play_hand([hero, villain], rng, counters)
        else:
            won = -await play_hand([villain, hero], rng, counters)
        total += won
        squares += won * won
    mean = total / hands
    std = (squares / hands - mean * mean) ** 0.5
    print(
        f"ovb3 vs {opponent}: {hands} hands, {mean:+.1f} bb/100 "
        f"(+/- {1.96 * std / hands**0.5:.1f}), illegal actions: {counters['illegal']}, "
        f"{(time.time() - start) / hands * 1000:.0f} ms/hand"
    )
    print(f"solver: {hero.stats}")


async def duel(a: str = "v4", b: str = "v3", deals: int = 100, seed: int = 1, flop_ms: int = 60000, log: str = ""):
    """Version `a` against version `b` on the same deals: every deal is played twice with the seats
    swapped, and the two results are added, which removes most of the luck of the cards.
    Each version has its own solver process. `log`: file that gets one line per deal."""
    rng = random.Random(seed)
    one, two = version(a, flop_ms, seed, True), version(b, flop_ms, seed + 1, True)
    counters = {"illegal": 0}
    total = squares = 0.0
    start = time.time()
    for n in range(1, deals + 1):
        deck = list(range(52))
        rng.shuffle(deck)
        won = await play_hand([one, two], rng, counters, deck) - await play_hand([two, one], rng, counters, deck)
        total += won
        squares += won * won
        if log:
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"{n},{won}" + chr(10))
        if n % 10 == 0 or n == deals:
            mean = total / n / 2  # chips per hand = bb/100
            std = (squares / n - (total / n) ** 2) ** 0.5 / 2
            print(f"{a} vs {b}: {n} deals ({2 * n} hands), {a} {mean:+.1f} bb/100 (+/- {1.96 * std / n**0.5:.1f}), "
                  f"illegal {counters['illegal']}, {(time.time() - start) / n / 2:.0f} s/hand", flush=True)
    print(f"{a}: {one.stats}")
    print(f"{b}: {two.stats}")


if __name__ == "__main__":
    Fire({"run": lambda **kwargs: asyncio.run(run(**kwargs)), "duel": lambda **kwargs: asyncio.run(duel(**kwargs))})
