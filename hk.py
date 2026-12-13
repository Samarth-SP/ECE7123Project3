"""Hong Kong mahjong engine for 4-seat self-play, plus shanten, faan scoring, rendering and baseline agents.

Tiles 0-8 characters (m), 9-17 dots (p), 18-26 bamboo (s), 27-30 winds E S W N, 31-33 dragons red green white.
Bonus tiles 34-37 flowers 1-4, 38-41 seasons 1-4 (set aside on draw, replacement from the back of the wall).

Rule simplifications (documented in README): one hand per episode, prevailing wind always East, no robbing the kong,
no seven pairs / thirteen orphans, kongs only right after a draw, faan capped at LIMIT.
"""
from functools import lru_cache
import numpy as np

N_TILES, N_PLANES = 34, 18
# actions
DISCARD, SELF_KONG = 0, 34          # +tile
TSUMO, PASS, CHOW, PUNG, KONG, RON = 68, 69, 70, 73, 74, 75   # CHOW +0/1/2: claimed tile is low/middle/high
N_ACTIONS = 76
LIMIT = 10
POINTS = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128]   # faan -> points (half-spicy table)

UNI = ([chr(0x1F007 + i) for i in range(9)] + [chr(0x1F019 + i) for i in range(9)] + [chr(0x1F010 + i) for i in range(9)]
       + [chr(0x1F000 + i) for i in range(4)] + [chr(0x1F004), chr(0x1F005), chr(0x1F006)]
       + [chr(c) for c in (0x1F022, 0x1F023, 0x1F025, 0x1F024, 0x1F026, 0x1F027, 0x1F028, 0x1F029)])
ASCII = ([f"{i+1}{s}" for s in "mps" for i in range(9)] + ["E", "S", "W", "N", "Rd", "Gd", "Wh"]
         + [f"f{i}" for i in range(1, 5)] + [f"s{i}" for i in range(1, 5)])


def parse(s):
    """'123m55z' -> tile ids. z1-4 winds, z5-7 red/green/white."""
    out, buf = [], ""
    for ch in s:
        if ch.isdigit():
            buf += ch
        else:
            out += [{"m": 0, "p": 9, "s": 18, "z": 27}[ch] + int(d) - 1 for d in buf]
            buf = ""
    return out


def counts(tiles):
    c = np.zeros(N_TILES, int)
    np.add.at(c, tiles, 1)
    return c


# ---------------------------------------------------------------- shanten

def _pareto(opts):
    return frozenset(o for o in opts if not any(p != o and p[0] >= o[0] and p[1] >= o[1] for p in opts))


@lru_cache(maxsize=None)
def _suit_opts(c):
    """Pareto set of (sets, partial sets) one suit (9 counts) can be split into."""
    i = next((k for k, v in enumerate(c) if v), None)
    if i is None:
        return frozenset({(0, 0)})
    res = set()

    def go(rm, dm, dt):
        l = list(c)
        for k in rm:
            l[k] -= 1
        res.update((m + dm, t + dt) for m, t in _suit_opts(tuple(l)))

    go([i], 0, 0)
    if c[i] >= 3: go([i] * 3, 1, 0)
    if c[i] >= 2: go([i] * 2, 0, 1)
    if i + 2 < 9 and c[i + 1] and c[i + 2]: go([i, i + 1, i + 2], 1, 0)
    if i + 1 < 9 and c[i + 1]: go([i, i + 1], 0, 1)
    if i + 2 < 9 and c[i + 2]: go([i, i + 2], 0, 1)
    return _pareto(res)


@lru_cache(maxsize=1 << 18)
def _shanten(c, n_melds):
    best = 8
    for h in [None] + [t for t in range(N_TILES) if c[t] >= 2]:
        cc = list(c)
        if h is not None:
            cc[h] -= 2
        combos = {(n_melds, 0)}
        for s in range(3):
            so = _suit_opts(tuple(cc[9 * s:9 * s + 9]))
            combos = _pareto({(m1 + m2, t1 + t2) for m1, t1 in combos for m2, t2 in so})
        hm = sum(v >= 3 for v in cc[27:])
        ht = sum(v == 2 for v in cc[27:])
        for m, t in combos:
            m = min(m + hm, 4)
            t = min(t + ht, 4 - m)
            best = min(best, 8 - 2 * m - t - (h is not None))
    return best


def shanten(c, n_melds=0):
    """Tiles away from ready (0) / complete (-1) for a standard 4 sets + pair hand.
    ponytail: ignores the 'all copies already used' edge case, so it can be off by one on rare hands."""
    return _shanten(tuple(int(x) for x in c), n_melds)


# ---------------------------------------------------------------- scoring

def _sets(c):
    i = next((k for k in range(N_TILES) if c[k]), None)
    if i is None:
        return [[]]
    res = []
    if c[i] >= 3:
        c[i] -= 3
        res += [[("pung", i)] + r for r in _sets(c)]
        c[i] += 3
    if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
        c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
        res += [[("chow", i)] + r for r in _sets(c)]
        c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
    return res


def decompositions(c):
    out = []
    for h in range(N_TILES):
        if c[h] >= 2:
            cc = list(c)
            cc[h] -= 2
            out += [(h, s) for s in _sets(cc)]
    return out


def score(c, melds, seat, flowers, self_draw=False, last_tile=False, kong_repl=False):
    """Best (faan, [names]) over decompositions of a complete hand, or (-1, []) if not complete.
    c: concealed counts including the winning tile; melds: [(kind, tile, concealed)]."""
    best = (-1, [])
    for pair, sets in decompositions(c):
        allsets = [(k, t) for k, t, _ in melds] + sets
        f = []
        if self_draw: f.append(("self-drawn", 1))
        if all(cc for _, _, cc in melds): f.append(("concealed hand", 1))
        if all(k == "chow" for k, _ in allsets): f.append(("all chows", 1))
        if all(k != "chow" for k, _ in allsets): f.append(("all pungs", 3))
        tiles = [t for _, t in allsets] + [pair]
        suits = {t // 9 for t in tiles if t < 27}
        honors = any(t >= 27 for t in tiles)
        if not suits: f.append(("all honors", 10))
        elif len(suits) == 1: f.append(("mixed one suit", 3) if honors else ("pure one suit", 7))
        dragons = sum(k != "chow" and t >= 31 for k, t in allsets)
        if dragons == 3: f.append(("great dragons", 8))
        elif dragons == 2 and pair >= 31: f.append(("small dragons", 5))
        elif dragons: f.append(("dragon pung", dragons))
        if ("pung", 27 + seat) in allsets or ("kong", 27 + seat) in allsets: f.append(("seat wind", 1))
        if ("pung", 27) in allsets or ("kong", 27) in allsets: f.append(("prevailing wind", 1))
        if not flowers: f.append(("no flowers", 1))
        own = sum(b - 34 in (seat, seat + 4) for b in flowers)
        if own: f.append(("own flower", own))
        if last_tile: f.append(("last tile", 1))
        if kong_repl: f.append(("kong replacement", 1))
        faan = min(sum(v for _, v in f), LIMIT)
        if faan > best[0]:
            best = (faan, [n for n, _ in f])
    return best


# ---------------------------------------------------------------- game

class Game:
    """reset() and step(a) return (obs, mask, rewards, done) for self.player, the seat that must act next.
    Each seat sees only its own hand. rewards (points, zero-sum) are nonzero only when done."""

    def __init__(self, min_faan=3, seed=None):
        self.min_faan = min_faan
        self.rng = np.random.default_rng(seed)

    def seat(self, p):
        return (p - self.dealer) % 4

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.wall = [t for t in range(N_TILES) for _ in range(4)] + list(range(34, 42))
        self.rng.shuffle(self.wall)
        self.hands = np.zeros((4, N_TILES), int)
        self.melds = [[] for _ in range(4)]
        self.discards = [[] for _ in range(4)]
        self.flowers = [[] for _ in range(4)]
        self.dealer = int(self.rng.integers(4))
        self.done, self.result, self.last = False, None, None
        for p in range(4):
            for _ in range(13):
                self._take(p)
        self.player = self.dealer
        return self._draw(self.dealer)

    # --- internals
    def _take(self, p, back=False):
        while self.wall:
            t = self.wall.pop(0) if back else self.wall.pop()
            if t < N_TILES:
                self.hands[p, t] += 1
                return t
            self.flowers[p].append(t)
            back = True
        return None

    def _draw(self, p, back=False):
        self.player, self.phase = p, "turn"
        if self._take(p, back) is None:
            return self._end(np.zeros(4), None)
        self.can_tsumo, self.can_kong, self.kong_repl = True, True, back
        return self._out()

    def _score(self, p, c, self_draw):
        if shanten(c, len(self.melds[p])) != -1:
            return -1, []
        return score(c, self.melds[p], self.seat(p), self.flowers[p], self_draw,
                     last_tile=not self.wall, kong_repl=self_draw and self.kong_repl)

    def _options(self, q):
        """Legal responses of seat q to the last discard."""
        d, t = self.last
        h, m = self.hands[q], np.zeros(N_ACTIONS, bool)
        m[PASS] = True
        m[PUNG] = h[t] >= 2
        m[KONG] = h[t] >= 3 and bool(self.wall)
        if q == (d + 1) % 4 and t < 27:
            for v in range(3):
                lo = t - v
                if lo // 9 == t // 9 and lo % 9 <= 6 and all(h[x] for x in (lo, lo + 1, lo + 2) if x != t):
                    m[CHOW + v] = True
        c = h.copy(); c[t] += 1
        m[RON] = self._score(q, c, False)[0] >= self.min_faan
        return m

    def legal(self):
        if self.phase == "respond":
            return self._options(self.player)
        p, h, m = self.player, self.hands[self.player], np.zeros(N_ACTIONS, bool)
        m[DISCARD:DISCARD + N_TILES] = h > 0
        if self.can_kong and self.wall:
            pungs = {t for k, t, _ in self.melds[p] if k == "pung"}
            for t in range(N_TILES):
                m[SELF_KONG + t] = h[t] == 4 or (h[t] >= 1 and t in pungs)
        m[TSUMO] = self.can_tsumo and self._score(p, h, True)[0] >= self.min_faan
        return m

    def _out(self, rewards=None):
        if self.done:
            return None, None, rewards, True
        self.mask = self.legal()
        return self.obs(self.player), self.mask, np.zeros(4), False

    def _end(self, rewards, result):
        self.done, self.result, self.rewards = True, result, rewards
        return self._out(rewards)

    def _win(self, p, discarder):
        c = self.hands[p]
        faan, names = self._score(p, c, discarder is None)
        pts = POINTS[faan]
        r = np.zeros(4)
        if discarder is None:   # self-drawn: every other seat pays half
            r[:] = -pts / 2; r[p] = 1.5 * pts
        else:                   # discarder pays it all
            r[discarder] = -pts; r[p] = pts
        return self._end(r, dict(winner=p, discarder=discarder, faan=faan, hand=names))

    def step(self, a):
        assert not self.done and self.mask[a], f"illegal action {a}"
        p = self.player
        if self.phase == "turn":
            if a == TSUMO:
                return self._win(p, None)
            if a >= SELF_KONG:
                t = a - SELF_KONG
                if self.hands[p, t] == 4:
                    self.hands[p, t] = 0
                    self.melds[p].append(("kong", t, True))
                else:
                    self.hands[p, t] -= 1
                    self.melds[p] = [("kong", t, False) if (k, x) == ("pung", t) else (k, x, c) for k, x, c in self.melds[p]]
                return self._draw(p, back=True)
            self.hands[p, a] -= 1
            self.discards[p].append(a)
            self.last = (p, a)
            self.queue = [q for q in ((p + i) % 4 for i in (1, 2, 3)) if self._options(q).sum() > 1]
            self.responses = {}
            if not self.queue:
                return self._draw((p + 1) % 4)
            self.phase, self.player = "respond", self.queue[0]
            return self._out()

        # respond phase: collect every responder's choice, then resolve by priority
        self.responses[p] = a
        self.queue.pop(0)
        if self.queue:
            self.player = self.queue[0]
            return self._out()
        d, t = self.last
        rs = self.responses
        ron = [q for q, x in rs.items() if x == RON]
        if ron:
            q = min(ron, key=lambda q: (q - d) % 4)   # head bump: first seat after discarder wins
            self.discards[d].pop()
            self.hands[q, t] += 1
            return self._win(q, d)
        claim = [(q, x) for q, x in rs.items() if x in (PUNG, KONG)] or [(q, x) for q, x in rs.items() if CHOW <= x < CHOW + 3]
        if not claim:
            return self._draw((d + 1) % 4)
        q, x = claim[0]
        self.discards[d].pop()
        if x == KONG:
            self.hands[q, t] -= 3
            self.melds[q].append(("kong", t, False))
            return self._draw(q, back=True)
        if x == PUNG:
            self.hands[q, t] -= 2
            self.melds[q].append(("pung", t, False))
        else:
            lo = t - (x - CHOW)
            for y in (lo, lo + 1, lo + 2):
                if y != t:
                    self.hands[q, y] -= 1
            self.melds[q].append(("chow", lo, False))
        self.player, self.phase = q, "turn"
        self.can_tsumo = self.can_kong = False
        return self._out()

    # --- what seat p is allowed to see
    def obs(self, p):
        o = np.zeros((N_PLANES, N_TILES), np.float32)
        for k in range(4):
            o[k] = self.hands[p] > k
        for r in range(4):
            q = (p + r) % 4
            for kind, t, concealed in self.melds[q]:
                if concealed and r:
                    continue   # other seats' concealed kongs stay face down
                tiles = [t, t + 1, t + 2] if kind == "chow" else [t] * (4 if kind == "kong" else 3)
                np.add.at(o[4 + r], tiles, 0.25)
            np.add.at(o[8 + r], self.discards[q], 0.25)
        if self.phase == "respond":
            o[12, self.last[1]] = 1
            o[16] = 1
        o[13, 27 + self.seat(p)] = 1
        o[14, 27] = 1
        o[15] = len(self.wall) / 144
        o[17] = sum(b - 34 in (self.seat(p), self.seat(p) + 4) for b in self.flowers[p]) / 2
        return o

    def render(self, reveal=True, uni=True):
        names = UNI if uni else ASCII
        tl = lambda ts: " ".join(names[t] for t in ts)
        lines = []
        for p in range(4):
            hand = [t for t in range(N_TILES) for _ in range(self.hands[p, t])]
            melds = " | ".join(tl([t, t + 1, t + 2] if k == "chow" else [t] * (4 if k == "kong" else 3)) + ("*" if c else "")
                               for k, t, c in self.melds[p])
            lines.append(f"{'>' if p == self.player and not self.done else ' '} P{p} {'ESWN'[self.seat(p)]}  "
                         f"{tl(hand) if reveal or p == self.player else '? ' * len(hand)}"
                         f"{'   [' + melds + ']' if melds else ''}{'   ' + tl(self.flowers[p]) if self.flowers[p] else ''}")
            lines.append(f"       discards: {tl(self.discards[p])}")
        lines.append(f"wall {len(self.wall)}" + (f"   P{self.last[0]} discarded {names[self.last[1]]}" if self.last else ""))
        if self.done:
            r = self.result
            lines.append("draw game" if r is None else
                         f"P{r['winner']} wins {'self-drawn' if r['discarder'] is None else 'off P%d' % r['discarder']}: "
                         f"{r['faan']} faan ({', '.join(r['hand'])})")
        return "\n".join(lines)


# ---------------------------------------------------------------- baseline agents

def random_agent(game, rng):
    return int(rng.choice(np.flatnonzero(game.mask)))


def greedy_agent(game, rng=None):
    """Wins whenever legal, otherwise minimises shanten. Ignores faan, so it often ends up ready on a hand that can't win."""
    m, p = game.mask, game.player
    h, k = game.hands[p].copy(), len(game.melds[p])
    if m[TSUMO]: return TSUMO
    if m[RON]: return RON

    def best_discard(h, k):
        def key(t):
            h[t] -= 1; s = shanten(h, k); h[t] += 1
            near = sum(h[x] for x in (t - 2, t - 1, t + 1, t + 2) if t < 27 and 0 <= x < 34 and x // 9 == t // 9)
            return s, near + 2 * (h[t] - 1)
        t = min((t for t in range(N_TILES) if h[t]), key=key)
        return t, key(t)[0]

    if game.phase == "turn":
        return DISCARD + best_discard(h, k)[0]
    cur = shanten(h, k)
    t = game.last[1]
    for a in [PUNG] + [CHOW + v for v in range(3)]:
        if m[a]:
            hh = h.copy()
            if a == PUNG: hh[t] -= 2
            else:
                lo = t - (a - CHOW)
                for y in (lo, lo + 1, lo + 2):
                    if y != t: hh[y] -= 1
            if best_discard(hh, k + 1)[1] < cur:
                return a
    return PASS


def play(game, agents, rng):
    """Run one episode; agents is a list of 4 callables (game, rng) -> action."""
    _, _, r, done = game.reset()
    n = 0
    while not done:
        _, _, r, done = game.step(agents[game.player](game, rng))
        n += 1
    return r, n


# ---------------------------------------------------------------- self-check

if __name__ == "__main__":
    import sys, time
    if sys.argv[1:2] == ["watch"]:   # python hk.py watch [seconds per move]: greedy self-play, redrawn each move
        g, rng = Game(), np.random.default_rng()
        _, _, _, done = g.reset()
        while True:
            print("\033[2J\033[H" + g.render() + "\n", flush=True)
            if done:
                break
            time.sleep(float(sys.argv[2]) if len(sys.argv) > 2 else 0.4)
            _, _, _, done = g.step(greedy_agent(g, rng))
        sys.exit()
    assert shanten(counts(parse("123m456p789s11122z"))) == -1
    assert shanten(counts(parse("123m456p789s1122z"))) == 0
    assert shanten(counts(parse("19m19p19s1234567z"))) == 8
    assert shanten(counts(parse("12m")), 4) == 0           # 4 melds, waiting on a pair
    f, n = score(counts(parse("11123456789999m")), [], 0, [], self_draw=True)
    assert "pure one suit" in n and f == LIMIT, (f, n)
    f, n = score(counts(parse("111m222p333s55577z")), [], 1, [35])    # seat S, flower 2 is S's own
    assert set(n) == {"concealed hand", "all pungs", "dragon pung", "own flower"} and f == 6, (f, n)
    assert score(counts(parse("123m456p789s1122z")), [], 0, []) == (-1, [])

    rng = np.random.default_rng(0)
    for i in range(300):   # random play: no crashes, tiles conserved
        g = Game(min_faan=0)
        _, _, r, done = g.reset(seed=i)
        while not done:
            _, _, r, done = g.step(random_agent(g, rng))
            meld_tiles = sum(4 if k == "kong" else 3 for ms in g.melds for k, _, _ in ms)
            assert g.hands.sum() + meld_tiles + sum(map(len, g.discards)) + len(g.wall) + sum(map(len, g.flowers)) == 144
        assert abs(r.sum()) < 1e-9
    print("self-check ok")

    for name, agent in [("random", random_agent), ("greedy", greedy_agent)]:
        for mf in (0, 3):
            g, t0, wins, faan, steps, N = Game(min_faan=mf), time.time(), 0, 0, 0, 200
            for i in range(N):
                g.reset(seed=i)
                _, n = play(g, [agent] * 4, rng)
                steps += n
                if g.result:
                    wins += 1; faan += g.result["faan"]
            dt = time.time() - t0
            print(f"{name:6s} min_faan={mf}: {wins / N:5.1%} games won, avg faan {faan / max(wins, 1):.1f}, "
                  f"{N / dt:.0f} games/s, {steps / dt:.0f} decisions/s")
    print()
    print(g.render())
