"""ovb3 — heads-up no-limit hold'em agent for the GTO Wizard benchmark (HUNL 200BB).

Preflop: fixed 200bb heads-up range charts with mixed frequencies.
Postflop: the opponent's range is rebuilt from the action history on every decision
(preflop charts, then re-weighted by each postflop action), and the hand is played on
its equity against that weighted range (exact on the river, Monte Carlo before it).
Turn and river (v2): both ranges at the start of the turn are handed to a real-time solver
(postflop-solver via the ovb3-solver service), the tree is rebuilt with the bet sizes that
were actually used, and the agent samples from the solved strategy for its hand. The
equity rules remain as the flop strategy and as the fallback if the solver is unavailable.

The agent is stateless: everything is derived from the game state it is handed.
"""

import asyncio
import json
import random
import re
from itertools import combinations
from pathlib import Path

from models import ActRequest, GameServiceResponse
from solver_client import SolverClient

RANKS = "23456789TJQKA"
SUITS = "shdc"
SB, BB = 0, 1
SMALL_BLIND, BIG_BLIND = 50, 100

# --------------------------------------------------------------------------- evaluator


def _straight_high(mask: int) -> int:
    for high in range(12, 3, -1):
        need = 0b11111 << (high - 4)
        if mask & need == need:
            return high
    if mask & 0b1000000001111 == 0b1000000001111:  # wheel
        return 3
    return -1


def _top_bits(mask: int, n: int) -> int:
    out = 0
    for r in range(12, -1, -1):
        if mask >> r & 1:
            out |= 1 << r
            n -= 1
            if n == 0:
                break
    return out


def _draw_level(mask: int) -> int:
    """0 = nothing, 1 = gutshot, 2 = open-ended / double gutshot. 0 if already a straight."""
    if _straight_high(mask) >= 0:
        return 0
    ext = (mask << 1) | (mask >> 12 & 1)  # bit 0 = low ace
    outs = 0
    for r in range(13):
        if mask >> r & 1:
            continue
        if _straight_high(mask | 1 << r) >= 0:
            outs += 1
    del ext
    return 2 if outs >= 2 else outs


_STRAIGHT = [_straight_high(m) for m in range(8192)]
_TOP5 = [_top_bits(m, 5) for m in range(8192)]
_DRAW = [_draw_level(m) for m in range(8192)]


def evaluate(cards) -> int:
    """Strength of the best 5-card hand out of 5-7 cards. Higher is better."""
    rc = [0] * 13
    sc = [0, 0, 0, 0]
    sm = [0, 0, 0, 0]
    mask = 0
    for c in cards:
        r = c >> 2
        s = c & 3
        rc[r] += 1
        sc[s] += 1
        sm[s] |= 1 << r
        mask |= 1 << r
    for s in range(4):
        if sc[s] >= 5:
            fm = sm[s]
            st = _STRAIGHT[fm]
            if st >= 0:
                return (8 << 20) | st
            return (5 << 20) | _TOP5[fm]
    quad = -1
    trips = []
    pairs = []
    singles = []
    for r in range(12, -1, -1):
        n = rc[r]
        if n == 0:
            continue
        if n == 1:
            singles.append(r)
        elif n == 2:
            pairs.append(r)
        elif n == 3:
            trips.append(r)
        else:
            quad = r
    if quad >= 0:
        kicker = max([r for r in range(13) if rc[r] and r != quad], default=0)
        return (7 << 20) | (quad << 4) | kicker
    if trips and (len(trips) > 1 or pairs):
        second = trips[1] if len(trips) > 1 else -1
        if pairs and pairs[0] > second:
            second = pairs[0]
        return (6 << 20) | (trips[0] << 4) | second
    st = _STRAIGHT[mask]
    if st >= 0:
        return (4 << 20) | st
    if trips:
        return (3 << 20) | (trips[0] << 8) | (singles[0] << 4) | singles[1]
    if len(pairs) >= 2:
        kicker = singles[0] if singles else -1
        if len(pairs) > 2 and pairs[2] > kicker:
            kicker = pairs[2]
        return (2 << 20) | (pairs[0] << 8) | (pairs[1] << 4) | kicker
    if pairs:
        return (1 << 20) | (pairs[0] << 12) | (singles[0] << 8) | (singles[1] << 4) | singles[2]
    return _TOP5[mask]


# --------------------------------------------------------------------------- cards / ranges

_CARD_RE = re.compile(r"(10|[2-9TJQKA])([shdc])", re.IGNORECASE)


def _card_index(card: str) -> int:
    return RANKS.index(card[0]) * 4 + SUITS.index(card[1])


def parse_cards(text: str | None) -> list[int]:
    if not text:
        return []
    out = []
    for rank, suit in _CARD_RE.findall(text):
        rank = "T" if rank == "10" else rank.upper()
        out.append(RANKS.index(rank) * 4 + SUITS.index(suit.lower()))
    return out


def hand_class(c1: int, c2: int) -> str:
    r1, r2 = c1 >> 2, c2 >> 2
    if r1 < r2:
        r1, r2 = r2, r1
    if r1 == r2:
        return RANKS[r1] * 2
    return RANKS[r1] + RANKS[r2] + ("s" if (c1 & 3) == (c2 & 3) else "o")


def parse_range(text: str) -> frozenset[str]:
    out = set()
    for tok in text.replace(" ", "").split(","):
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-")
            if a[0] == a[1]:
                lo, hi = sorted((RANKS.index(a[0]), RANKS.index(b[0])))
                out.update(RANKS[r] * 2 for r in range(lo, hi + 1))
            else:
                lo, hi = sorted((RANKS.index(a[1]), RANKS.index(b[1])))
                out.update(a[0] + RANKS[r] + a[2] for r in range(lo, hi + 1))
        elif tok.endswith("+"):
            tok = tok[:-1]
            if tok[0] == tok[1]:
                out.update(RANKS[r] * 2 for r in range(RANKS.index(tok[0]), 13))
            else:
                out.update(tok[0] + RANKS[r] + tok[2] for r in range(RANKS.index(tok[1]), RANKS.index(tok[0])))
        else:
            out.add(tok)
    return frozenset(out)


COMBOS = list(combinations(range(52), 2))
COMBO_CLASS = [hand_class(a, b) for a, b in COMBOS]
ALL_CLASSES = frozenset(COMBO_CLASS)

# 200bb heads-up charts (approximate equilibrium ranges).
SB_OPEN = parse_range(
    "22+, A2s+, K2s+, Q2s+, J2s+, T2s+, 92s+, 82s+, 72s+, 62s+, 52s+, 42s+, 32s, "
    "A2o+, K2o+, Q2o+, J4o+, T6o+, 96o+, 86o+, 75o+, 65o, 54o"
)
BB_3BET_VALUE = parse_range("99+, AJs+, KQs, AQo+")
BB_3BET_BLUFF = parse_range("A2s-A5s, K5s-K8s, Q8s, J8s, T8s, 97s, 86s, 75s, 65s, 54s, ATo, KJo")
BB_CALL = parse_range(
    "22-88, A2s+, K2s+, Q2s+, J4s+, T6s+, 95s+, 85s+, 74s+, 64s+, 53s+, 43s, "
    "A2o+, K5o+, Q7o+, J7o+, T7o+, 97o+, 87o, 76o"
)
BB_CALL_TIGHT = parse_range("22+, A2s+, K7s+, Q8s+, J8s+, T8s+, 97s+, 86s+, 76s, 65s, A7o+, KTo+, QTo+, JTo")
BB_VS_BIG_OPEN_CALL = parse_range("88-JJ, ATs+, KQs, AQo")
BB_LIMP_RAISE = parse_range("77+, A8s+, K9s+, QTs+, JTs, T9s, 98s, 87s, 76s, 65s, 54s, ATo+, KJo+")
SB_4BET_VALUE = parse_range("QQ+, AKs, AKo")
SB_4BET_BLUFF = parse_range("A5s, A4s, A3s, K5s, AQo")
SB_CALL_3BET = parse_range(
    "22-JJ, A2s+, K9s+, Q9s+, J9s+, T8s+, 97s+, 86s+, 75s+, 65s, 54s, AQo, AJo, KQo"
)
SB_VS_BIG_3BET_CALL = parse_range("TT, JJ, AQs, AJs, KQs")
BB_CALL_4BET = parse_range("TT-QQ, AQs+, AKo, KQs, AJs, KJs, 76s, 65s, 54s")
PREMIUM = parse_range("TT+, AQs+, AKo")
MONSTERS = frozenset({"AA", "KK"})
NEAR_MONSTERS = frozenset({"QQ", "AKs"})


def _weights(*layers: tuple[frozenset[str], float], floor: float = 0.02) -> list[float]:
    table = {}
    for classes, weight in layers:  # later layers override earlier ones
        for c in classes:
            table[c] = weight
    return [table.get(c, floor) for c in COMBO_CLASS]


# --------------------------------------------------------------------------- history

_TOKEN_RE = re.compile(r"b\d+(?:\.\d+)?|[fck_]")
_STREETS = ("preflop", "flop", "turn", "river")


class Hand:
    """Replays the action history into pots, bets and a per-street event list."""

    def __init__(self, history: list[str], street_name: str, starting_stack: float):
        self.tokens = _TOKEN_RE.findall("".join(history))
        self.pot_prev = 0.0
        self.bets = [float(SMALL_BLIND), float(BIG_BLIND)]
        self.actor = SB
        self.street = 0
        self.events = []  # (street, actor, kind, amount_to, pot_before, to_call, facing_bet)
        self.last_raiser = [None, None, None, None]
        for tok in self.tokens:
            if tok == "_":
                self._next_street()
                continue
            other = 1 - self.actor
            pot_before = self.pot_prev + self.bets[0] + self.bets[1]
            to_call = self.bets[other] - self.bets[self.actor]
            amount = None
            if tok[0] == "b":
                amount = float(tok[1:])
                kind = "b"
                self.last_raiser[self.street] = self.actor
            else:
                kind = tok
            self.events.append((self.street, self.actor, kind, amount, pot_before, to_call, self.bets[other]))
            if kind == "b":
                self.bets[self.actor] = amount
            elif kind == "c":
                self.bets[self.actor] = self.bets[other]
            self.actor = other
        target = _STREETS.index(street_name)
        while self.street < target:  # history may omit the closing '_'
            self._next_street()
        self.starting_stack = starting_stack

    def _next_street(self):
        self.pot_prev += self.bets[0] + self.bets[1]
        self.bets = [0.0, 0.0]
        self.actor = BB
        self.street += 1

    @property
    def pot(self) -> float:
        return self.pot_prev + self.bets[0] + self.bets[1]


# --------------------------------------------------------------------------- solved preflop

class PreflopBook:
    """Solved preflop strategy (written by preflop_solve.save_strategy).

    `nodes` maps a tree path such as "/r250/r1000" to {label: 169 probabilities}; "" is the
    small blind's first decision. Labels: f, c, k, limp, r<raise-to>, allin. The player to act
    alternates along the path, small blind first.
    """

    BAND = (0.7, 1.5)  # a real raise is read as the tree's raise only inside this size ratio

    def __init__(self, file):
        data = json.loads(Path(file).read_text())
        self.index = {c: i for i, c in enumerate(data["classes"])}
        self.nodes = data["nodes"]

    def walk(self, hand: "Hand"):
        """Map the preflop history onto the tree: (path, scale, steps), or None when it leaves the tree.

        scale = last real raise / the tree's raise, used to size our own next raise.
        steps = [(actor, path, label)] for every preflop action.
        """
        path, scale, steps = "", 1.0, []
        for street, actor, kind, amount, *_ in hand.events:
            if street != 0:
                break
            node = self.nodes.get(path)
            if node is None:
                return None
            if kind == "b":
                label = next((x for x in node if x == "allin" or x[0] == "r"), None)
                if label is None:
                    return None
                target = hand.starting_stack if label == "allin" else float(label[1:]) * scale
                if not self.BAND[0] <= amount / target <= self.BAND[1]:
                    return None
                if label != "allin":
                    scale = amount / float(label[1:])
            elif kind == "c":
                label = "limp" if "limp" in node else "c"
            else:
                label = kind
            if label not in node:
                return None
            steps.append((actor, path, label))
            path = f"{path}/{label}"
        return path, scale, steps

    def choose(self, hand: "Hand", cls: str, rng: random.Random):
        """(label, scale) sampled from the strategy at the current node, or None off the tree."""
        found = self.walk(hand)
        if found is None:
            return None
        path, scale, _ = found
        node = self.nodes.get(path)
        if node is None:
            return None
        i = self.index[cls]
        labels = list(node)
        probs = [max(0.0, node[x][i]) for x in labels]
        probs = [0.0 if q < 0.03 else q for q in probs]  # drop solver noise
        if sum(probs) <= 0:
            return None
        return rng.choices(labels, probs)[0], scale

    def range(self, hand: "Hand", player: int, floor: float = 0.02):
        """Per-combo weights of `player` after the preflop action, or None off the tree."""
        found = self.walk(hand)
        if found is None:
            return None
        reach = [1.0] * len(self.index)
        for actor, path, label in found[2]:
            if actor == player:
                reach = [r * q for r, q in zip(reach, self.nodes[path][label])]
        top = max(reach)
        if top <= 0:
            return None
        return [max(reach[self.index[c]] / top, floor) for c in COMBO_CLASS]


# --------------------------------------------------------------------------- agent


class Ovb3Agent:
    _shared_solver: SolverClient | None = None

    def __init__(self, samples: int = 900, seed: int | None = None, use_solver: bool = True, preflop: str | None = None,
                 flop_ms: int = 0, carry: bool = False, solver: SolverClient | None = None,
                 flop_solver: SolverClient | None = None, flop_fit: bool = False):
        """`preflop`: path of a solved preflop strategy file; without it the built-in charts are used.
        `flop_ms`: time budget for solving the flop in real time (v3); 0 keeps the flop rules of v1.
        `carry`: solve the turn and river with the ranges that the flop solution leads to (v4).
        `solver`: a solver process of its own instead of the shared one.
        `flop_solver`: another engine for the flop tree (v5: GTOpen on the GPU); a bet size that is not in its tree
        goes to the normal solver, which adds the size and solves again."""
        self._flop_fit = flop_fit  # v6: a real bet that is not in the flop tree is put into it and solved
        self._flop_solver = flop_solver if flop_solver is not None and flop_solver.available else None
        self._flop_ms = flop_ms if use_solver else 0
        self._carry = carry and self._flop_ms > 0
        self._carried = {}  # (hole, flop and turn cards, actions before the turn) -> ranges at the start of the turn
        self._samples = samples
        self._rng = random.Random(seed)
        self._solver = None
        self._book = PreflopBook(preflop) if preflop else None
        self.stats = {"solved": 0, "solver_errors": 0, "solve_ms": 0, "last_error": None, "book": 0, "book_miss": 0,
                      "flop_solved": 0, "flop_ms": 0, "flop_errors": 0, "flop_expl": 0.0,
                      "carry": 0, "carry_ms": 0, "carry_miss": 0, "gto": 0, "gto_fallback": 0}
        if use_solver and solver is not None:
            self._solver = solver if solver.available else None
        elif use_solver:
            if Ovb3Agent._shared_solver is None:
                Ovb3Agent._shared_solver = SolverClient()
            if Ovb3Agent._shared_solver.available:
                self._solver = Ovb3Agent._shared_solver

    async def act(self, game_state: GameServiceResponse) -> ActRequest:
        state = game_state.game_state
        try:
            return await asyncio.to_thread(self._decide, game_state)
        except Exception:  # never forfeit a hand to a bug: fall back to the safest legal action
            legal = state.legal_actions
            return ActRequest(action="k" if "k" in legal else ("f" if "f" in legal else "c"))

    # ----------------------------------------------------------------- top level

    def _decide(self, response: GameServiceResponse) -> ActRequest:
        state = response.game_state
        legal = state.legal_actions
        hand = Hand(state.action_history, state.street, response.game.starting_stack)
        me = hand.actor
        hole = []
        for player in state.players:
            cards = parse_cards(player.hole_cards)
            if len(cards) == 2:
                hole = cards
                break
        board = parse_cards(state.board_cards)
        ctx = _Context(hand, me, legal, state.raise_range, hole, board)
        if len(hole) != 2:
            return ctx.passive()
        if hand.street == 0:
            return self._preflop(ctx)
        return self._postflop(ctx)

    # ----------------------------------------------------------------- preflop

    def _preflop(self, ctx: "_Context") -> ActRequest:
        cls = hand_class(*ctx.hole)
        rng = self._rng
        if self._book is not None:
            picked = self._book.choose(ctx.hand, cls, rng)
            if picked is None:
                self.stats["book_miss"] += 1  # history left the solved tree: charts below
            else:
                self.stats["book"] += 1
                label, scale = picked
                if label == "f":
                    return ctx.fold()
                if label == "k":
                    return ctx.check()
                if label in ("c", "limp"):
                    return ctx.call()
                if label == "allin":
                    return ctx.raise_to(ctx.max_raise) if ctx.can_raise else ctx.call()
                return ctx.raise_to(round(float(label[1:]) * scale / 50) * 50)
        raises = sum(1 for e in ctx.hand.events if e[2] == "b")
        facing = ctx.opp_bet  # opponent's cumulative preflop bet
        price = ctx.to_call / (ctx.pot + ctx.to_call) if ctx.to_call > 0 else 0.0
        all_in_pressure = facing >= 0.3 * ctx.hand.starting_stack

        def stack_off() -> ActRequest:
            if cls in MONSTERS:
                return ctx.raise_to(ctx.max_raise) if ctx.can_raise else ctx.call()
            if cls in NEAR_MONSTERS and price < 0.36:
                return ctx.call()
            return ctx.fold()

        if ctx.me == SB:
            if raises == 0 and ctx.to_call > 0:  # first to act
                return ctx.raise_to(250) if cls in SB_OPEN else ctx.fold()
            if raises == 2:  # facing a 3-bet
                if all_in_pressure:
                    return stack_off()
                if facing > 1600:
                    if cls in SB_4BET_VALUE:
                        return ctx.raise_to(2.3 * facing)
                    return ctx.call() if cls in SB_VS_BIG_3BET_CALL else ctx.fold()
                if cls in SB_4BET_VALUE:
                    if cls == "AA" and rng.random() < 0.25:
                        return ctx.call()
                    return ctx.raise_to(2.3 * facing)
                if cls in SB_4BET_BLUFF and rng.random() < 0.4:
                    return ctx.raise_to(2.3 * facing)
                if cls in SB_CALL_3BET or (cls == "AQo"):
                    return ctx.call()
                return ctx.fold()
            if raises >= 3:
                return stack_off()
            return ctx.passive()

        # big blind
        if raises == 0:  # SB limped
            if cls in BB_LIMP_RAISE and ctx.can_raise:
                return ctx.raise_to(400)
            return ctx.check()
        if raises == 1:  # facing an open
            if all_in_pressure:
                return stack_off()
            if facing > 600:
                if cls in SB_4BET_VALUE:
                    return ctx.raise_to(2.6 * facing)
                return ctx.call() if cls in BB_VS_BIG_OPEN_CALL else ctx.fold()
            size = round(4.4 * facing / 50) * 50
            if facing > 350:
                if cls in BB_3BET_VALUE:
                    return ctx.raise_to(size)
                return ctx.call() if cls in BB_CALL_TIGHT else ctx.fold()
            if cls in BB_3BET_VALUE:
                return ctx.raise_to(size)
            if cls in BB_3BET_BLUFF and rng.random() < 0.5:
                return ctx.raise_to(size)
            if cls in BB_CALL or cls in BB_3BET_BLUFF:
                return ctx.call()
            return ctx.fold()
        if raises == 2:  # limp / raise / re-raise
            if all_in_pressure:
                return stack_off()
            if cls in SB_4BET_VALUE:
                return ctx.raise_to(2.3 * facing)
            return ctx.call() if cls in SB_CALL_3BET and price < 0.34 else ctx.fold()
        if raises == 3:  # facing a 4-bet
            if all_in_pressure:
                return stack_off()
            if cls in MONSTERS:
                return ctx.raise_to(2.2 * facing)
            if cls in BB_CALL_4BET and price < 0.36:
                return ctx.call()
            return ctx.fold()
        return stack_off()

    def _preflop_range(self, hand: Hand, opp: int) -> list[float]:
        if self._book is not None:
            solved = self._book.range(hand, opp)
            if solved is not None:
                return solved
        pre = [e for e in hand.events if e[0] == 0]
        opp_raises = sum(1 for e in pre if e[1] == opp and e[2] == "b")
        my_raises = sum(1 for e in pre if e[1] != opp and e[2] == "b")
        if opp == SB:
            limped = bool(pre) and pre[0][2] == "c"
            if limped:
                if opp_raises:
                    return _weights((SB_CALL_3BET, 0.1), (BB_3BET_VALUE, 1.0))
                return _weights((ALL_CLASSES, 1.0), (PREMIUM, 0.3))
            if opp_raises <= 1:
                if my_raises == 0:
                    return _weights((SB_OPEN, 1.0))
                return _weights((SB_CALL_3BET, 1.0), (SB_4BET_BLUFF, 0.6), (SB_4BET_VALUE, 0.3))
            if opp_raises == 2:
                return _weights((SB_4BET_BLUFF, 0.5), (SB_4BET_VALUE, 1.0), floor=0.01)
            return _weights((NEAR_MONSTERS, 0.3), (MONSTERS, 1.0), floor=0.005)
        if opp_raises == 0:
            if my_raises == 0:
                return _weights((ALL_CLASSES, 1.0), (BB_LIMP_RAISE, 0.35))
            return _weights((BB_CALL, 1.0), (BB_3BET_BLUFF, 0.5), (BB_3BET_VALUE, 0.25), floor=0.03)
        if opp_raises == 1:
            if my_raises == 0:
                return _weights((BB_CALL, 0.1), (BB_LIMP_RAISE, 1.0))
            if my_raises == 1:
                return _weights((BB_3BET_BLUFF, 0.5), (BB_3BET_VALUE, 1.0))
            return _weights((BB_CALL_4BET, 1.0), (MONSTERS, 0.4), floor=0.01)
        return _weights((NEAR_MONSTERS | {"A5s"}, 0.3), (MONSTERS, 1.0), floor=0.005)

    # ----------------------------------------------------------------- range tracking

    def _opponent_range(self, ctx: "_Context"):
        """Weighted opponent range after replaying every postflop action."""
        return self._range(ctx, 1 - ctx.me, set(ctx.hole) | set(ctx.board), ctx.hand.street)

    def _range(self, ctx: "_Context", opp: int, dead: set, last_street: int):
        """Weighted range of player `opp` after replaying postflop actions up to `last_street`."""
        hand = ctx.hand
        weights = self._preflop_range(hand, opp)
        live = [i for i, (a, b) in enumerate(COMBOS) if a not in dead and b not in dead and weights[i] > 0]
        ranks = {}
        for street in range(1, last_street + 1):
            board = ctx.board[: street + 2]
            if len(board) < street + 2:
                break
            suit_count = [0, 0, 0, 0]
            board_mask = 0
            for c in board:
                suit_count[c & 3] += 1
                board_mask |= 1 << (c >> 2)
            board_draw = _DRAW[board_mask]
            ranks = {}
            draws = {}
            for i in live:
                a, b = COMBOS[i]
                ranks[i] = evaluate((a, b, *board))
                if street < 3:
                    flush_draw = (suit_count[a & 3] + (1 if (a & 3) == (b & 3) else 0) == 3) or (
                        suit_count[a & 3] == 3 or suit_count[b & 3] == 3
                    )
                    straight_draw = _DRAW[board_mask | 1 << (a >> 2) | 1 << (b >> 2)]
                    draws[i] = flush_draw or (straight_draw == 2 and board_draw < 2)
                else:
                    draws[i] = False
            for ev_street, actor, kind, amount, pot_before, to_call, facing_bet in hand.events:
                if ev_street != street or actor != opp or kind == "f":
                    continue
                if kind == "b":
                    size = (amount - facing_bet) / max(pot_before + to_call, 1.0)
                    self._reweight(live, weights, ranks, draws, "raise" if facing_bet > 0 else "bet", size, street)
                elif kind == "c":
                    size = to_call / max(pot_before - to_call, 1.0)
                    self._reweight(live, weights, ranks, draws, "call", size, street)
                else:
                    self._reweight(live, weights, ranks, draws, "check", 0.0, street)
        if not ranks:
            ranks = {i: evaluate((*COMBOS[i], *ctx.board)) for i in live}
        return live, weights, ranks

    # ----------------------------------------------------------------- real-time solving

    _SIZES = ["33%, 75%, 150%", "60%"]  # [bets, raises] as pot fractions; the solver adds all-in

    _FLOP_TREE = {"flop_sizes": ["50%", "100%"], "turn_sizes": ["66%", "a"], "river_sizes": ["75%", "a"]}

    def _solver_range(self, ctx: "_Context", player: int, root: int = 2) -> list:
        """Range of `player` at the start of street `root`, in the solver's (hand, weight) format."""
        live, weights, _ = self._range(ctx, player, set(ctx.board[:3]), root - 1)
        top = max((weights[i] for i in live), default=0.0)
        if top <= 0:
            return []
        hero = tuple(sorted(ctx.hole)) if player == ctx.me else None
        out = []
        for i in live:
            w = weights[i] / top
            if COMBOS[i] == hero:
                w = max(w, 0.1)  # the hand actually held must be in the range
            if w >= 0.02:
                a, b = COMBOS[i]
                out.append((RANKS[a >> 2] + SUITS[a & 3] + RANKS[b >> 2] + SUITS[b & 3], round(w, 3)))
        return out

    def _spot(self, ctx: "_Context", root: int, end: int | None = None) -> dict:
        """Solver request for the tree that starts at street `root` (1 = flop, 2 = turn), with the real
        actions and dealt cards up to now, or only up to the start of street `end`."""
        hand = ctx.hand

        def card(c: int) -> str:
            return RANKS[c >> 2] + SUITS[c & 3]

        # pot at the root = everything committed on the streets before it
        pot = self._pot_at_street(hand, root)
        stack = hand.starting_stack - pot / 2
        if stack < 1 or pot < 1:
            raise RuntimeError("nothing left to solve")
        last = hand.street if end is None else end
        history = []
        current = root
        for street, _actor, kind, amount, *_ in hand.events:
            if street < root or (end is not None and street >= end):
                continue
            while current < street:  # the next board card was dealt
                history.append({"t": "d", "card": card(ctx.board[current + 2])})
                current += 1
            history.append({"t": "b", "amt": int(amount)} if kind == "b" else {"t": kind})
        while current < last:
            history.append({"t": "d", "card": card(ctx.board[current + 2])})
            current += 1
        if root == 1:
            tree = {**self._FLOP_TREE, "max_iter": 300, "target": 0.005, "max_memory_gb": 12.0, "max_ms": self._flop_ms}
        else:
            tree = {"turn_sizes": self._SIZES, "river_sizes": self._SIZES, "max_iter": 300, "target": 0.004,
                    "max_memory_gb": 8.0}
        return {
            "board": "".join(card(c) for c in ctx.board[: root + 2]),
            "oop": self._solver_range(ctx, BB, root),
            "ip": self._solver_range(ctx, SB, root),
            "pot": int(pot),
            "stack": int(stack),
            "history": history,
            "hero": 0 if ctx.me == BB else 1,
            "hand": card(ctx.hole[0]) + card(ctx.hole[1]),
            **tree,
        }

    def _carried_ranges(self, ctx: "_Context"):
        """Both ranges at the start of the turn, read from the flop solution: how often each hand takes
        the flop line that was actually played. None when the flop solution cannot be used."""
        hand = ctx.hand
        key = (tuple(ctx.hole), tuple(ctx.board[:4]), tuple(e[:4] for e in hand.events if e[0] < 2))
        if key not in self._carried:
            if len(self._carried) > 50:
                self._carried.clear()
            try:
                reply = self._flop_request({**self._spot(ctx, 1, 2), "ranges": True})
                self.stats["carry_ms"] += reply["solve_ms"]
                held = "".join(RANKS[c >> 2] + SUITS[c & 3] for c in sorted(ctx.hole))
                ranges = []
                for player in (0, 1):  # 0 = out of position (big blind)
                    weights = reply["weights"][player]
                    top = max(weights, default=0.0)
                    if top <= 1e-6:
                        raise RuntimeError("the flop solution never takes this line")
                    rng = {h: w / top for h, w in zip(reply["hands"][player], weights)}
                    if player == (0 if ctx.me == BB else 1):  # the hand actually held must be in the range
                        name = next((h for h in rng if "".join(sorted((h[:2], h[2:]), key=_card_index)) == held), None)
                        if name is None:
                            raise RuntimeError("held hand missing from the flop solution")
                        rng[name] = max(rng[name], 0.05)
                    ranges.append([(h, round(w, 3)) for h, w in rng.items() if w >= 0.01])
                self._carried[key] = ranges
                self.stats["carry"] += 1
            except Exception as e:
                self._carried[key] = None
                self.stats["carry_miss"] += 1
                self.stats["last_error"] = f"carry: {e}"
        return self._carried[key]

    def _flop_request(self, spot: dict) -> dict:
        """Flop tree request: the flop engine if there is one and the real line is in its tree, else the normal solver."""
        if self._flop_solver is not None:
            try:
                # 45 s at most here: if the line turns out to be off-tree, the normal solver still needs its own time
                reply = self._flop_solver.request({**spot, "max_ms": min(spot.get("max_ms") or 45000, 45000), "fit_sizes": self._flop_fit})
                if not reply.get("translated"):
                    self.stats["gto"] += 1
                    return reply
            except Exception as e:
                self.stats["last_error"] = f"flop engine: {e}"
            self.stats["gto_fallback"] += 1
        return self._solver.request(spot)

    def _solve(self, ctx: "_Context", root: int = 2) -> ActRequest:
        """Solve from the start of street `root` (1 = flop, 2 = turn) with the real action history;
        sample hero's strategy. The flop tree is coarse so that it fits the time budget."""
        spot = self._spot(ctx, root)
        pot = spot["pot"]
        if root == 2 and self._carry:
            ranges = self._carried_ranges(ctx)
            if ranges:
                spot["oop"], spot["ip"] = ranges
        reply = self._flop_request(spot) if root == 1 else self._solver.request(spot)
        if root == 1:
            self.stats["flop_solved"] += 1
            self.stats["flop_ms"] += reply["solve_ms"]
            if not reply["cached"]:
                self.stats["flop_expl"] += reply["exploitability"] / pot
        else:
            self.stats["solved"] += 1
            self.stats["solve_ms"] += reply["solve_ms"]
        actions = [tuple(a) for a in reply["actions"]]
        probs = [p if p >= 0.04 else 0.0 for p in reply["probs"]]
        if sum(probs) <= 0:
            probs = reply["probs"]
        if sum(probs) <= 0:
            raise RuntimeError("solver returned an empty strategy")
        kind, amount = self._rng.choices(actions, weights=probs, k=1)[0]
        if kind == "f":
            return ctx.fold()
        if kind == "k":
            return ctx.check()
        if kind == "c":
            return ctx.call()
        if not ctx.can_raise:
            return ctx.call() if ctx.to_call > 0 else ctx.check()
        target = ctx.max_raise if kind == "a" else amount
        target = max(ctx.min_raise, min(target, ctx.max_raise))
        return ActRequest(action="b", amount=int(target))

    @staticmethod
    def _pot_at_street(hand: Hand, street: int) -> float:
        """Total pot when `street` began (1 = flop, 2 = turn, 3 = river)."""
        bets = [float(SMALL_BLIND), float(BIG_BLIND)]
        pot = 0.0
        current = 0
        for ev_street, actor, kind, amount, *_ in hand.events:
            while current < ev_street:
                pot += bets[0] + bets[1]
                bets = [0.0, 0.0]
                current += 1
            if current >= street:
                break
            if kind == "b":
                bets[actor] = amount
            elif kind == "c":
                bets[actor] = bets[1 - actor]
        while current < street:
            pot += bets[0] + bets[1]
            bets = [0.0, 0.0]
            current += 1
        return pot

    @staticmethod
    def _reweight(live, weights, ranks, draws, kind, size, street):
        total = sum(weights[i] for i in live)
        if total <= 0:
            return
        order = sorted(live, key=ranks.__getitem__)
        bluff_boost = (1.0, 1.6, 1.3, 1.0)[street]
        cum = 0.0
        for i in order:
            w = weights[i]
            p = (cum + w / 2) / total  # strength percentile inside the current range
            cum += w
            draw = draws[i] and p < 0.6
            if kind == "bet":
                if size <= 0.45:  # small bets are wide and merged
                    mult = 1.0 if p >= 0.45 else (0.9 if draw else 0.4)
                else:
                    value = 0.40 if size < 0.9 else (0.28 if size < 1.3 else 0.20)
                    bluff_mass = value * size / (1 + size) * bluff_boost
                    if p >= 1 - value:
                        mult = 1.0
                    elif draw:
                        mult = 0.8
                    elif p < 0.4:
                        mult = min(1.0, bluff_mass / 0.4)
                    else:
                        mult = 0.08
            elif kind == "raise":
                if p >= 0.85:
                    mult = 1.0
                elif draw:
                    mult = 0.5
                elif p < 0.4:
                    mult = 0.15 * bluff_boost
                else:
                    mult = 0.03
            elif kind == "call":
                fold_frac = 0.9 * size / (1 + size)
                if p < fold_frac and not draw:
                    mult = 0.08
                elif p >= 0.88:
                    mult = 0.35 if street == 3 else 0.5
                else:
                    mult = 1.0
            else:  # check
                mult = 0.55 if p >= 0.85 else 1.0
            weights[i] = w * mult

    def _equity(self, ctx: "_Context", live, weights, ranks) -> float:
        board, hole = ctx.board, ctx.hole
        total = sum(weights[i] for i in live)
        if total <= 0:
            weights = {i: 1.0 for i in live}
            total = float(len(live))
        if len(board) == 5:
            mine = evaluate((*hole, *board))
            won = 0.0
            for i in live:
                r = ranks[i]
                if mine > r:
                    won += weights[i]
                elif mine == r:
                    won += weights[i] / 2
            return won / total
        rng = self._rng
        picks = rng.choices(live, weights=[weights[i] for i in live], k=self._samples)
        deck = [c for c in range(52) if c not in hole and c not in board]
        need = 5 - len(board)
        won = 0.0
        for i in picks:
            a, b = COMBOS[i]
            while True:
                runout = rng.sample(deck, need)
                if a not in runout and b not in runout:
                    break
            full = (*board, *runout)
            mine = evaluate((*hole, *full))
            theirs = evaluate((a, b, *full))
            if mine > theirs:
                won += 1.0
            elif mine == theirs:
                won += 0.5
        return won / len(picks)

    # ----------------------------------------------------------------- postflop

    def _postflop(self, ctx: "_Context") -> ActRequest:
        rng = self._rng
        hand = ctx.hand
        street = hand.street
        if street >= 2 and self._solver is not None:
            try:
                return self._solve(ctx)
            except Exception as e:  # fall back to the equity rules
                self.stats["solver_errors"] += 1
                self.stats["last_error"] = str(e)
        elif street == 1 and self._flop_ms and self._solver is not None:
            try:
                return self._solve(ctx, 1)
            except Exception as e:  # fall back to the equity rules
                self.stats["flop_errors"] += 1
                self.stats["last_error"] = str(e)
        live, weights, ranks = self._opponent_range(ctx)
        equity = self._equity(ctx, live, weights, ranks)
        in_position = ctx.me == SB
        preflop_aggressor = hand.last_raiser[0] == ctx.me
        river = street == 3

        strong_draw = False
        if not river:
            suit_count = [0, 0, 0, 0]
            mask = 0
            for c in (*ctx.hole, *ctx.board):
                suit_count[c & 3] += 1
                mask |= 1 << (c >> 2)
            board_mask = 0
            for c in ctx.board:
                board_mask |= 1 << (c >> 2)
            flush_draw = any(suit_count[c & 3] == 4 for c in ctx.hole)
            strong_draw = flush_draw or (_DRAW[mask] == 2 and _DRAW[board_mask] < 2)

        pot = ctx.pot
        if ctx.to_call <= 0:
            if not ctx.can_raise:
                return ctx.check()
            opp_led_street = hand.last_raiser[street - 1] == 1 - ctx.me
            if street == 1 and not in_position and not preflop_aggressor and hand.last_raiser[0] is not None:
                return ctx.check()  # check to the preflop raiser
            if equity >= 0.82:
                if not in_position and not river and rng.random() < 0.15:
                    return ctx.check()
                frac = 0.9 if river else 0.75
                if street >= 2 and equity >= 0.92 and rng.random() < 0.3:
                    frac = 1.35
                return ctx.bet(frac * pot, equity)
            if equity >= 0.64:
                return ctx.bet((0.33 if street == 1 else 0.5) * pot, equity)
            if street == 1 and preflop_aggressor and equity >= 0.5:
                return ctx.bet(0.33 * pot, equity)
            if strong_draw and rng.random() < 0.6:
                return ctx.bet(0.6 * pot, equity)
            if equity < 0.33:
                if street == 1 and preflop_aggressor:
                    if rng.random() < 0.55:
                        return ctx.bet(0.33 * pot, equity)
                elif river:
                    if equity < 0.2 and rng.random() < (0.3 if in_position else 0.18):
                        return ctx.bet(0.75 * pot, equity)
                elif not opp_led_street and rng.random() < (0.3 if in_position else 0.15):
                    return ctx.bet(0.66 * pot, equity)
            return ctx.check()

        # facing a bet or raise
        call = ctx.to_call
        required = call / (pot + call)
        bet_frac = call / max(pot - call, 1.0)
        committing = call >= 0.4 * ctx.my_stack
        raise_to = ctx.opp_bet + 0.75 * (pot + call)
        if river or committing:
            if ctx.can_raise and equity >= 0.9 and rng.random() < 0.85:
                return ctx.raise_for_value(raise_to, equity)
            return ctx.call() if equity >= required + 0.03 else ctx.fold()
        if ctx.can_raise and equity >= 0.8 and rng.random() < 0.65:
            return ctx.raise_for_value(raise_to, equity)
        if ctx.can_raise and strong_draw and equity >= 0.4 and bet_frac <= 1.0 and rng.random() < 0.2:
            return ctx.raise_for_value(raise_to, equity, bluff=True)
        margin = 0.02 if in_position else 0.05
        if strong_draw and bet_frac <= 0.8:
            margin -= 0.04
        return ctx.call() if equity >= required + margin else ctx.fold()


class _Context:
    """Legal-action aware helpers for one decision."""

    def __init__(self, hand: Hand, me: int, legal, raise_range, hole, board):
        self.hand = hand
        self.me = me
        self.legal = legal
        self.hole = hole
        self.board = board
        self.pot = hand.pot
        self.my_bet = hand.bets[me]
        self.opp_bet = hand.bets[1 - me]
        self.to_call = max(0.0, self.opp_bet - self.my_bet)
        self.can_raise = "b" in legal and raise_range is not None
        self.min_raise = raise_range.min if raise_range else 0.0
        self.max_raise = raise_range.max if raise_range else 0.0
        contributed = (hand.pot - self.opp_bet - self.my_bet) / 2 + self.my_bet
        self.my_stack = max(hand.starting_stack - contributed, 1.0)

    def fold(self) -> ActRequest:
        if "k" in self.legal:
            return ActRequest(action="k")
        return ActRequest(action="f" if "f" in self.legal else "c")

    def check(self) -> ActRequest:
        return ActRequest(action="k" if "k" in self.legal else ("f" if "f" in self.legal else "c"))

    def call(self) -> ActRequest:
        return ActRequest(action="c" if "c" in self.legal else "k")

    def passive(self) -> ActRequest:
        return self.check()

    def raise_to(self, amount: float) -> ActRequest:
        if not self.can_raise:
            return self.call() if self.to_call > 0 else self.check()
        amount = int(round(amount))
        if amount >= 0.7 * self.max_raise:
            amount = int(self.max_raise)
        amount = max(int(-(-self.min_raise // 1)), min(amount, int(self.max_raise)))
        return ActRequest(action="b", amount=amount)

    def bet(self, amount: float, equity: float) -> ActRequest:
        target = self.my_bet + amount
        if target >= 0.7 * self.max_raise and equity < 0.85:
            target = min(target, 0.5 * self.max_raise)  # do not pile in with a medium hand
        if target < self.min_raise:
            target = self.min_raise
        if target >= 0.7 * self.max_raise:
            target = self.max_raise
        target = max(self.min_raise, min(target, self.max_raise))
        return ActRequest(action="b", amount=int(target))

    def raise_for_value(self, target: float, equity: float, bluff: bool = False) -> ActRequest:
        if target >= 0.7 * self.max_raise or target < self.min_raise:
            if target < self.min_raise:
                target = self.min_raise
            if target >= 0.7 * self.max_raise:
                if bluff or equity < 0.9:
                    return self.call()  # not strong enough to play for stacks
                target = self.max_raise
        target = max(self.min_raise, min(target, self.max_raise))
        return ActRequest(action="b", amount=int(target))
