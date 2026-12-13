"""PPO self-play for Hong Kong mahjong: one shared network plays all 4 seats, each seeing only its own hand.

The only true reward is the game's points (divided by REWARD_SCALE). Optional potential-based shaping
(Ng et al. 1999) adds coef * (gamma * phi(s') - phi(s)) between a seat's consecutive decisions, phi(terminal) = 0:
  none     no shaping (sparse baseline)
  shanten  phi = -shanten
  live     phi = -shanten + live / (live + 20), live = unseen copies of tiles that would lower shanten
  faan     phi = live - max(0, min_faan - faan_prospect)
Every phi uses only what the acting seat can see (its hand, melds, and the visible tile counts in its observation).

python train.py --phi shanten --name shanten_s0
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn as nn
from hk import Game, N_PLANES, N_TILES, N_ACTIONS, shanten, greedy_agent, random_agent

REWARD_SCALE = 8.0   # a 3-faan win is worth 8 points -> reward 1


# ---------------------------------------------------------------- potentials

def _phi13(h, k, unseen, kind):
    s = shanten(h, k)
    if kind == "shanten":
        return -s
    live = 0
    cand = {x for t in np.flatnonzero(h) for x in ([t] if t >= 27 else range(max(t - 2, t // 9 * 9), min(t + 3, t // 9 * 9 + 9)))}
    for x in cand:
        if unseen[x] > 0:
            h[x] += 1
            if shanten(h, k) < s:
                live += unseen[x]
            h[x] -= 1
    return -s + live / (live + 20)


def faan_prospect(g, p):
    """Faan the hand is already on course for (crude, hand-written)."""
    h, melds, seat = g.hands[p], g.melds[p], g.seat(p)
    allc = h.copy()
    for kind, t, _ in melds:
        if kind == "chow": allc[t:t + 3] += 1
        else: allc[t] += 3
    f = 0
    if all(c for *_, c in melds): f += 1
    suits = {t // 9 for t in np.flatnonzero(allc[:27])}
    honors = allc[27:].any()
    if not suits: f += 10
    elif len(suits) == 1: f += 3 if honors else 7
    f += sum(allc[t] >= 3 for t in (31, 32, 33, 27, 27 + seat))
    if all(k != "chow" for k, *_ in melds) and (h >= 2).sum() + len(melds) >= 5: f += 3
    own = sum(b - 34 in (seat, seat + 4) for b in g.flowers[p])
    f += own + (not g.flowers[p])
    return f


def potential(g, p, obs, kind):
    if kind == "none":
        return 0.0
    h, k = g.hands[p].copy(), len(g.melds[p])
    unseen = 4 - h - np.rint(obs[4:12].sum(0) * 4).astype(int)   # visible melds + discards of every seat
    if h.sum() % 3 == 1:
        phi = _phi13(h, k, unseen, kind)
    else:   # mid-turn (holding an extra tile): value of the best discard
        s = {t: shanten(h - np.eye(N_TILES, dtype=int)[t], k) for t in np.flatnonzero(h)}
        best = min(s.values())
        phi = -1e9
        for t in (t for t, v in s.items() if v == best):
            h[t] -= 1
            phi = max(phi, _phi13(h, k, unseen, kind))
            h[t] += 1
    if kind == "faan":
        phi -= max(0, g.min_faan - faan_prospect(g, p))
    return float(phi)


# ---------------------------------------------------------------- network

class Net(nn.Module):
    def __init__(self, ch=64, hid=256):
        super().__init__()
        conv = lambda i: [nn.Conv1d(i, ch, 3, padding=1), nn.ReLU()]
        self.body = nn.Sequential(*conv(N_PLANES), *conv(ch), *conv(ch), nn.Flatten(), nn.Linear(ch * N_TILES, hid), nn.ReLU())
        self.pi, self.v = nn.Linear(hid, N_ACTIONS), nn.Linear(hid, 1)

    def forward(self, x, mask):
        z = self.body(x)
        return self.pi(z).masked_fill(~mask, -1e9), self.v(z).squeeze(-1)


# ---------------------------------------------------------------- rollouts

def run(net, n_games, cfg, rng, learner_seats=(0, 1, 2, 3), opponent=None, greedy=False, collect=False):
    """Play n_games with the net on learner_seats (opponent elsewhere), batching the net across concurrent games.
    Returns (training arrays or None, per-game stats)."""
    games, started, stats = [Game(cfg.min_faan) for _ in range(min(cfg.batch_games, n_games))], 0, []
    buf = {k: [] for k in ("obs", "mask", "act", "logp", "adv", "ret")}

    def start(g):
        nonlocal started
        g.reset(seed=int(rng.integers(2 ** 31)))
        g.traj = [[] for _ in range(4)]
        started += 1

    def finish(g):
        stats.append(dict(rewards=g.rewards.tolist(), result=g.result))
        if not collect:
            return
        for p in learner_seats:
            tr = g.traj[p]
            if not tr:
                continue
            o, m, a, lp, v, phi = map(np.array, zip(*tr))
            phi1 = np.append(phi[1:], 0.0)
            r = cfg.shape_coef * (cfg.gamma * phi1 - phi)
            r[-1] += g.rewards[p] / REWARD_SCALE
            v1, adv, last = np.append(v[1:], 0.0), np.zeros(len(r)), 0.0
            delta = r + cfg.gamma * v1 - v
            for t in reversed(range(len(r))):
                adv[t] = last = delta[t] + cfg.gamma * cfg.lam * last
            for k, x in zip(buf, (o, m, a, lp, adv, adv + v)):
                buf[k].append(x)

    for g in games:
        start(g)
    live = list(games)
    while live:
        batch = []
        for g in list(live):
            while True:
                while not g.done and g.player not in learner_seats:
                    g.step(opponent(g, rng))
                if not g.done:
                    batch.append(g)
                    break
                finish(g)
                if started >= n_games:
                    live.remove(g)
                    break
                start(g)
        if not batch:
            break
        obs = np.stack([g.obs(g.player) for g in batch])
        mask = np.stack([g.mask for g in batch])
        with torch.no_grad():
            logits, v = net(torch.from_numpy(obs), torch.from_numpy(mask))
            dist = torch.distributions.Categorical(logits=logits)
            act = logits.argmax(-1) if greedy else dist.sample()
            logp = dist.log_prob(act)
        for i, g in enumerate(batch):
            p, a = g.player, int(act[i])
            if collect:
                g.traj[p].append((obs[i], mask[i], a, float(logp[i]), float(v[i]), potential(g, p, obs[i], cfg.phi)))
            g.step(a)
    data = {k: np.concatenate(v) for k, v in buf.items()} if collect else None
    return data, stats


def _worker(args):
    sd, n, cfg, seed, mode = args
    torch.set_num_threads(1)
    net = Net()
    net.load_state_dict(sd)
    net.eval()
    rng = np.random.default_rng(seed)
    if mode == "train":
        return run(net, n, cfg, rng, collect=True)
    opp = {"greedy": greedy_agent, "random": random_agent}[mode]
    return run(net, n, cfg, rng, learner_seats=(0,), opponent=opp, greedy=True)[1]


def selfplay_stats(stats):
    res = [s["result"] for s in stats]
    wins = [r for r in res if r]
    return dict(sp_win_rate=len(wins) / len(res), sp_faan=float(np.mean([r["faan"] for r in wins])) if wins else 0.0)


def eval_stats(stats, name):
    res = [s["result"] for s in stats]
    return {f"{name}_points": float(np.mean([s["rewards"][0] for s in stats])),
            f"{name}_win": float(np.mean([bool(r) and r["winner"] == 0 for r in res])),
            f"{name}_dealin": float(np.mean([bool(r) and r["discarder"] == 0 for r in res]))}


# ---------------------------------------------------------------- PPO

def ppo_update(net, opt, d, cfg, device, ent_coef):
    t = {k: torch.as_tensor(v.astype(np.float32) if v.dtype == np.float64 else v).to(device) for k, v in d.items()}
    t["adv"] = (t["adv"] - t["adv"].mean()) / (t["adv"].std() + 1e-8)
    n, log = len(t["act"]), []
    for _ in range(cfg.epochs):
        for idx in torch.randperm(n, device=device).split(cfg.minibatch):
            logits, v = net(t["obs"][idx], t["mask"][idx])
            dist = torch.distributions.Categorical(logits=logits)
            ratio = (dist.log_prob(t["act"][idx]) - t["logp"][idx]).exp()
            adv = t["adv"][idx]
            pg = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            vf = (v - t["ret"][idx]).pow(2).mean()
            ent = dist.entropy().mean()
            loss = pg + cfg.vf_coef * vf - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            log.append([pg.item(), vf.item(), ent.item(), (ratio - 1 - ratio.log()).mean().item()])
    return dict(zip(("pg_loss", "v_loss", "entropy", "kl"), np.mean(log, 0).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run")
    ap.add_argument("--phi", default="none", choices=["none", "shanten", "live", "faan"])
    ap.add_argument("--shape-coef", type=float, default=0.1)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--ent-end", type=float, default=None, help="if set, ent coef decays linearly from --ent-coef to this")
    ap.add_argument("--min-faan", type=int, default=3)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--games-per-iter", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-games", type=int, default=400)
    ap.add_argument("--batch-games", type=int, default=32, help="concurrent games per worker")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    cfg = ap.parse_args()

    out = os.path.join("runs", cfg.name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(cfg), open(os.path.join(out, "config.json"), "w"), indent=1)
    torch.manual_seed(cfg.seed)
    net = Net().to(cfg.device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    W = cfg.workers
    split = lambda n: [n // W + (w < n % W) for w in range(W)]
    best = -float("inf")

    with Pool(W) as pool, open(os.path.join(out, "log.jsonl"), "a") as logf:
        for it in range(1, cfg.iters + 1):
            ent_coef = cfg.ent_coef if cfg.ent_end is None else cfg.ent_coef + (cfg.ent_end - cfg.ent_coef) * (it - 1) / max(cfg.iters - 1, 1)
            t0 = time.time()
            sd = {k: v.cpu() for k, v in net.state_dict().items()}
            jobs = [(sd, n, cfg, cfg.seed * 10 ** 6 + it * 1000 + w, "train") for w, n in enumerate(split(cfg.games_per_iter))]
            res = pool.map(_worker, jobs)
            data = {k: np.concatenate([r[0][k] for r in res]) for k in res[0][0]}
            stats = [s for r in res for s in r[1]]
            t1 = time.time()
            net.train()
            row = dict(iter=it, hands=it * cfg.games_per_iter, samples=len(data["act"]),
                       **selfplay_stats(stats), **ppo_update(net, opt, data, cfg, cfg.device, ent_coef), ent_coef=ent_coef,
                       rollout_s=round(t1 - t0, 1), update_s=round(time.time() - t1, 1))
            if it % cfg.eval_every == 0 or it == cfg.iters:
                sd = {k: v.cpu() for k, v in net.state_dict().items()}
                for opp in ("greedy", "random"):
                    jobs = [(sd, n, cfg, 7 * 10 ** 6 + w, opp) for w, n in enumerate(split(cfg.eval_games))]
                    row.update(eval_stats([s for r in pool.map(_worker, jobs) for s in r], opp))
                torch.save(net.state_dict(), os.path.join(out, "model.pt"))
                if row["greedy_points"] > best:   # ponytail: best of noisy 400-hand evals is optimistic; report averaged curves
                    best = row["greedy_points"]
                    torch.save(net.state_dict(), os.path.join(out, "model_best.pt"))
            logf.write(json.dumps(row) + "\n")
            logf.flush()
            print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
