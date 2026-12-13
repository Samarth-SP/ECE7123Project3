# ECE-GY 7123 Project 3: RL Hong Kong Mahjong

Open-ended project, due 2026-12-22 23:59 (report ≤ 8 pages + GitHub repo). Report: `report/report.pdf`.
Focus: reward shaping and exploration for self-play in a sparse-reward, 4-player, imperfect-information game.

## Setup

```
uv venv -p 3.13 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python hk.py      # self-check + baseline benchmark + sample final table
```

## `hk.py`

Hong Kong mahjong engine written for this project, plus shanten, faan scoring, rendering and baseline agents.

- **Self-play API:** `obs, mask, rewards, done = game.reset()` / `game.step(action)`.
  `game.player` is the seat that acts next. `obs` is `(18, 34)` tile planes from that seat's view:
  its own hand, every seat's visible melds and discards, winds, wall size and flowers. Other hands are hidden.
  `mask` marks the legal actions (76 total). `rewards` holds zero-sum points for the 4 seats at the end of the hand.
- **Actions:** 0-33 discard, 34-67 self kong, 68 self-drawn win, 69 pass, 70-72 chow, 73 pung, 74 exposed kong, 75 win on discard.
  After a discard, every seat that can claim is asked in turn (without seeing the others' answers).
  Claims are then resolved by priority: win (first seat after the discarder) > pung/kong > chow.
- **Rules:** 144 tiles including flowers and seasons. A win needs at least `min_faan` faan (default 3, 10-faan limit).
  Points follow a half-spicy table (`POINTS`). On a discard win the discarder pays all of it; on a self-drawn win each other seat pays half.
  Faan: self-drawn, concealed hand, all chows, all pungs, mixed/pure one suit, all honors, dragon pungs, small/great dragons,
  seat/prevailing wind, no flowers, own flower/season, last tile, kong replacement.
- **Simplifications:** one hand per episode (random dealer), prevailing wind always East, no robbing the kong,
  no seven pairs or thirteen orphans, kongs only right after a draw.
- `shanten(counts, n_melds)`: how many tiles a hand is from ready (0) or complete (-1). This is the basis for reward shaping.
- `game.render()`: text table using Unicode mahjong tiles (pass `uni=False` for ASCII), showing the result and faan breakdown.
- Agents: `random_agent`, `greedy_agent` (wins when legal, otherwise discards to minimise shanten and claims when that helps).

## Baselines (200 hands, 4 identical agents, one core of an M3 Max)

| Agent | min faan | hands won | avg faan | decisions/s |
|---|---|---|---|---|
| random | 0 | 2.0% | 2.2 | ~12.9k |
| random | 3 | 1.0% | 3.0 | ~12.6k |
| greedy (shanten) | 0 | 100% | 1.6 | ~4.9k |
| greedy (shanten) | 3 | 61.5% | 3.7 | ~8.1k |

A random policy almost never sees a nonzero reward, so learning from the win/loss signal alone has very little to go on.

## `train.py`

PPO self-play: one network (3 conv layers over the 34 tile types + MLP; policy and value heads) plays all 4 seats.
The true reward is the game's points / 8 (a 3-faan win = 1).
`--phi` adds potential-based shaping `coef * (γ·φ(s') − φ(s))` between a seat's consecutive decisions, with φ(terminal) = 0:

| `--phi` | φ |
|---|---|
| `none` | 0 (sparse baseline) |
| `shanten` | −shanten |
| `live` | −shanten + live/(live+20), live = unseen copies of tiles that would lower shanten (uses visible discards and melds) |
| `faan` | `live` − max(0, min_faan − faan prospect of the hand) |

Other knobs: `--shape-coef`, `--ent-coef` (exploration), `--ent-end` (linear entropy anneal to this value), `--min-faan`, `--seed`.

Hyperparameters (defaults, used by every run): Adam lr 3e-4, γ 0.99, GAE λ 0.95, clip 0.2, value coef 0.5, 4 epochs, minibatch 4096,
grad-norm clip 0.5, 256 hands per iteration. The network has 605k parameters. Every run's exact arguments are in `queue.txt` and `runs/<name>/config.json`.
Rollouts run in parallel worker processes (`--workers`), each batching the network over 32 concurrent games.
Every `--eval-every` iterations the greedy policy plays seat 0 against 3 greedy and 3 random agents (points, win and deal-in rates).
Evaluation deals use fixed seeds (7·10^6 + i), and `model_best.pt` is the checkpoint with the best points against greedy on them.
Output: `runs/<name>/{config.json, log.jsonl, model.pt, model_best.pt}`.

```
.venv/bin/python train.py --name shanten_s0 --phi shanten --iters 500 --seed 0
```

Speed (M3 Max, 12 workers, 256 hands ≈ 13.6k decisions per iteration): ~1.9 s/iter for `none`, ~2.2 s for `shanten`, roughly 4-5 s for `live` and `faan` (computing live tiles is the cost).

## Run queue (`runq.py`, `queue.txt`)

`queue.txt` lists `train.py` runs, one per line. `caffeinate -is .venv/bin/python runq.py` works through them one at a time.
It re-reads the file before every run, and after each run pauses up to 10 minutes for review (`touch runs/.next` skips the wait).
`.venv/bin/python runq.py status` prints every run's state and latest metrics.
Events go to `runs/queue_events.log`, and review notes from between runs go to `runs/NOTES.md`.

## Failure analysis (`analyze.py`)

`.venv/bin/python analyze.py 2000` plays each queued run's best checkpoint (`model_best.pt`, else `model.pt`) in seat 0 against 3 greedy agents.
Every model gets the same 2000 deals. It reports points, win, deal-in and draw rates, faan, winning hand types, open-hand rate,
and how often the hand was ready, split into live waits and dead waits (no winning tile reaches 3 faan).
Output: `runs/analysis.txt`, `runs/analysis.json`. Takes ~8 min on 12 cores.

## Saved results

The repo includes every reported run in `runs/`: config, training log, best checkpoint and `done` marker. It also includes the held-out analysis
(`runs/analysis.{txt,json}`) and the experiment notes written between runs (`runs/NOTES.md`). To reproduce all 27 runs, run the queue
(`queue.txt`, about 35 h on an M3 Max with 12 rollout workers and MPS updates). MPS updates are not bitwise deterministic, so reruns
with the same seed can differ.

## Report

```
.venv/bin/python analyze.py 2000               # held-out behaviour of every run -> runs/analysis.{txt,json}
.venv/bin/python plots.py                    # figures + tables -> report/figs, report/tables
cd report && latexmk -pdf report.tex   # -> report/report.pdf
```
