"""Failure analysis: play each run's best checkpoint in seat 0 against 3 greedy agents and record how it wins and loses.

Every model plays the same deals (seeds 10**6 + i), so differences come from the policy, not the cards.
After each of seat 0's discards we check whether its hand is ready (shanten 0), and if so whether any winning tile
reaches min_faan ("live ready") or none does ("dead ready": waiting on a hand that can never legally win).

python analyze.py [hands_per_model]     -> table on stdout + runs/analysis.json
"""
import json, os, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np
import torch
from hk import Game, N_TILES, DISCARD, shanten, score, greedy_agent
from train import Net

MIN_FAAN = 3


def ready_kind(g, p):
    h, melds = g.hands[p], g.melds[p]
    k = len(melds)
    if shanten(h, k) != 0:
        return None
    best = -1
    for x in range(N_TILES):
        if h[x] < 4:
            c = h.copy(); c[x] += 1
            if shanten(c, k) == -1:
                best = max(best, score(c, melds, g.seat(p), g.flowers[p], self_draw=True)[0])
    return "live" if best >= MIN_FAAN else "dead"


def play(args):
    path, seeds = args
    torch.set_num_threads(1)
    net = None
    if path:
        net = Net(); net.load_state_dict(torch.load(path)); net.eval()
    rng = np.random.default_rng(seeds[0])
    out = []
    for s in seeds:
        g = Game(MIN_FAAN)
        g.reset(seed=s)
        ready = Counter()
        while not g.done:
            p = g.player
            if p != 0:
                g.step(greedy_agent(g, rng)); continue
            if net is None:
                a = greedy_agent(g, rng)
            else:
                with torch.no_grad():
                    logits, _ = net(torch.from_numpy(g.obs(0))[None], torch.from_numpy(g.mask)[None])
                a = int(logits.argmax())
            turn = g.phase == "turn"
            g.step(a)
            if turn and DISCARD <= a < DISCARD + N_TILES:
                kind = ready_kind(g, 0)
                if kind:
                    ready[kind] += 1
        r = g.result
        out.append(dict(points=float(g.rewards[0]), won=bool(r) and r["winner"] == 0, dealin=bool(r) and r["discarder"] == 0,
                        draw=r is None, faan=r["faan"] if r and r["winner"] == 0 else None,
                        hand=r["hand"] if r and r["winner"] == 0 else [],
                        live=ready["live"], dead=ready["dead"],
                        open=any(not c for _, _, c in g.melds[0])))
    return out


ROUTES = [("flush", {"pure one suit", "mixed one suit", "all honors"}), ("all pungs", {"all pungs"}),
          ("dragons", {"great dragons", "small dragons", "dragon pung"}), ("winds", {"seat wind", "prevailing wind"})]


def route(names):
    """Main source of a winning hand's faan, checked from biggest to smallest; 'minor' = only 1-faan extras."""
    return next((r for r, s in ROUTES if s & set(names)), "minor")


def summarize(hands):
    n = len(hands)
    wins = [h for h in hands if h["won"]]
    rs = sum(h["live"] + h["dead"] for h in hands)
    names = Counter(x for h in wins for x in h["hand"])
    return dict(
        hands=n,
        points=float(np.mean([h["points"] for h in hands])),
        points_se=float(np.std([h["points"] for h in hands]) / np.sqrt(n)),
        win=len(wins) / n, dealin=np.mean([h["dealin"] for h in hands]).item(), draw=np.mean([h["draw"] for h in hands]).item(),
        avg_faan=float(np.mean([h["faan"] for h in wins])) if wins else 0.0,
        ever_ready=np.mean([h["live"] + h["dead"] > 0 for h in hands]).item(),
        only_dead_ready=np.mean([h["dead"] > 0 and h["live"] == 0 for h in hands]).item(),
        dead_share=sum(h["dead"] for h in hands) / rs if rs else 0.0,
        open_hand=np.mean([h["open"] for h in hands]).item(),
        win_types={k: v / max(len(wins), 1) for k, v in names.most_common()},
        routes={r: np.mean([route(h["hand"]) == r for h in wins]).item() if wins else 0.0 for r, _ in ROUTES + [("minor", None)]},
    )


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    names = [l.split()[0] for l in open("queue.txt") if l.strip() and not l.startswith("#") and not l.startswith("smoke")]
    models = [("greedy (reference)", None)]
    for n in names:
        for f in ("model_best.pt", "model.pt"):
            if os.path.exists(f"runs/{n}/{f}"):
                models.append((n + ("" if f == "model_best.pt" else " [final]"), f"runs/{n}/{f}"))
                break
    W = max(1, (os.cpu_count() or 2) - 2)
    seeds = [list(range(10 ** 6 + w, 10 ** 6 + N, W)) for w in range(W)]
    res = {}
    with Pool(W) as pool:
        for name, path in models:
            res[name] = summarize([h for part in pool.map(play, [(path, s) for s in seeds]) for h in part])
            r = res[name]
            print(f"{name:26s} pts {r['points']:+.2f}±{r['points_se']:.2f}  win {r['win']:.3f}  deal-in {r['dealin']:.3f}  draw {r['draw']:.2f}  "
                  f"faan {r['avg_faan']:.1f}  ready {r['ever_ready']:.2f}  dead-only {r['only_dead_ready']:.3f}  dead-share {r['dead_share']:.2f}  "
                  f"open {r['open_hand']:.2f}  | routes " + ", ".join(f"{k} {v:.0%}" for k, v in r["routes"].items()), flush=True)
    json.dump(res, open("runs/analysis.json", "w"), indent=1)
