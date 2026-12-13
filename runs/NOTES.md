# Overnight run notes

## Night 1 (started 2026-12-10 21:46)

- 21:47 smoke tests: all 4 potentials ran 3 iters + eval without errors. Releasing pilot_none (2000 iters).
- 22:17 pilot_none at iter 949/2000 (1.78 s/iter). Self-play win rate climbs 1% -> ~20% by iter 200, then oscillates 8-15%.
  Vs 3 greedy: points swing between about -1.4 and +0.5 per hand, win 4-8%, deal-in 6-10%: no clear trend after iter 200.
  Wins average 6-7 faan, so the agent is going for big hands and completing few. Plateau/instability from ~iter 200.
  Decision: keep main runs at 1000 iters (enough to show the plateau; shaped runs may keep improving longer).
  Letting the pilot finish: a 2000-iter unshaped curve shows whether there's any late takeoff.
- 22:50 pilot_none done (63 min, 2000 iters = 512k hands). 250-iter window means:
  self-play win 8.5% -> 10-13.6%; entropy 1.54 -> ~1.38 (flat after 500); vs greedy points -0.3 -> about 0 (+0.84 in the last window, noisy);
  vs greedy win ~5%, deal-in ~7%; vs random win ~7-10%, +3.3 to +5.2 points.
  Plateau from ~iter 300, no late takeoff (the last window's uptick is within noise). The unshaped agent beats random but stays at roughly break-even with greedy.
  Decision: 1000 iters for the main runs stands. Released none_s0.
- 23:16 none_s0 at iter 788. IMPORTANT: it has the same config and seed as pilot_none (my oversight, I meant it as a separate run).
  Iter 1 self-play matches exactly (same deals), but the losses already differ at iter 1: the MPS update is not deterministic, so the runs diverge.
  They ended up in very different places: none_s0 broke through around iter 250-400 (self-play win ~42%, entropy ~1.0,
  vs greedy +3 to +5 points/hand, win ~15%, deal-in ~7%) while the pilot stayed stuck (~11% self-play win, ~0 vs greedy) for 2000 iters.
  => Outcomes look bimodal (breakthrough vs stuck), and run-to-run variance is large. Single seeds are meaningless here.
     A better metric may be "fraction of runs that break through, and when". Needs >=3, probably 5, runs per condition.
  => Pilot counts as an extra unshaped run (seed 0, second attempt), not wasted.
  To do in the day (not mid-queue, it would compete for CPU): check whether training on the CPU is deterministic and not much slower; reproducibility is graded.
- 23:20 Queue reordered: seed 1 now runs before the shanten strength sweep, and none_s2 + shanten_s2 are added. Seeds matter more than a single-seed sweep given the variance.
- 23:25 none_s0 done (33 min). It peaked around iters 450-850 (vs greedy +4 to +5 points/hand, win ~15%, self-play win ~40-48%),
  then regressed over the last ~100 iters (vs greedy +1.2, win 6.5%; entropy 0.93 -> 1.15, self-play win down to ~20%).
  Self-play instability: the final checkpoint is a poor summary. For the report, use metrics averaged over a window of evals plus the peak, not just the last one.
  Change: train.py now also saves model_best.pt (best greedy_points eval). Training is unchanged, so earlier runs stay comparable.
  Released shanten_s0.
- 23:46 shanten_s0 at ~iter 550; model_best.pt is being written. Vs greedy rising slowly (-1.4 at 200 -> +1.3 at 500, win 10%); self-play win ~11%, no breakthrough yet.
- 00:06 shanten_s0 done (41.5 min). Mean of evals vs greedy (points/hand), by 250-iter window:
    pilot_none  -0.32 / -0.06 / +0.07 / -0.26  (peak +1.89)  stuck
    none_s0     -0.48 / +2.82 / +3.30 / +2.94  (peak +5.60)  broke through ~iter 250
    shanten_s0  -0.87 / +0.75 / +1.75 / +1.38  (peak +3.37)  steady climb, no sharp breakthrough; self-play win only ~14%
  shanten_s0 lands between the two unshaped runs. Too early to say anything with n=1. Released live_s0.
- 00:16 live_s0 runs at ~6.0 s/iter (estimate was 4.5), so live/faan take ~105 min each. Projected: faan_s0 done ~03:40, seed 1 block ~08:35, none_s2 ~09:10, shanten_s2 ~09:50.
  The strength sweep won't fit tonight. Early sign: live_s0 at iter 100 is already +0.42 vs greedy, win 9.5% (the others were below 0 at this point). n=1.
- 00:47 live_s0 at iter 353 (~7 s/iter including evals, done ~02:05). Vs greedy +0.4 -> +0.9 over iters 100-300; self-play win ~8%, no breakthrough.
- 02:06 live_s0 done (120 min). Vs greedy by window: +0.27 / +0.88 / +0.87 / +0.64 (peak +3.44).
  It's the best of the four early (positive from the first window), then flat; self-play win stays ~9%. So far: shaping = faster start, lower ceiling than the lucky unshaped run (n=1 each).
  Correction: every run settles at ~25k decisions/iter after the first ~100 iters (my 13.6k figure was from early iters). live's extra cost is the potential.
  New projection: faan_s0 ~04:10, none_s1 ~04:45, shanten_s1 ~05:30, live_s1 ~07:30, faan_s1 ~09:30. none_s2/shanten_s2 likely won't fit tonight.
  Kept the order: every condition at 2 seeds beats more seeds of the cheap conditions. Released faan_s0.
- 03:17 faan_s0 at iter 667: broke through ~iter 300-400 like none_s0 (self-play win 36-37%, vs greedy +2.9 at 400 and +3.8 at 600, win ~13%). First shaped run to break through. Done ~04:00.
- 03:50 faan_s0 done (104 min). Vs greedy by window: -0.31 / +2.33 / +2.61 / +3.50 (peak +6.14). Last 250: win 14.5%, deal-in 5.9%, self-play win 38%.
  Best of the 5 runs so far and still improving at iter 1000 (no late regression, unlike none_s0).
  Seed-0 picture: two breakthroughs (none_s0, faan_s0), three without (pilot, shanten, live). The faan potential is the only shaped run that broke through.
  Seed 1 decides whether that's luck. Released none_s1.
- 04:24 none_s1 done (33 min). Vs greedy: -1.38 / +0.98 / +2.31 / +1.81 (peak +3.85); self-play win 0.06 / 0.18 / 0.35 / 0.31.
  Broke through around iters 300-500, later and lower than none_s0. Unshaped tally: 2 of 3 runs broke through. Released shanten_s1.
- 05:05 shanten_s1 done (41 min). Vs greedy: -0.01 / +0.33 / +0.36 / +0.49 (peak +1.96); self-play win flat at ~7-8% the whole run. No breakthrough.
  Tally: unshaped 2/3 broke through, shanten 0/2, live 0/1, faan 1/1.
  Hypothesis worth testing in the day: shanten shaping rewards getting close to ready on any hand, including hands that can't reach 3 faan
  (the failure we predicted). The faan potential fixes exactly that. Check by playing model_best.pt and logging the ready-but-under-3-faan rate per run.
  Released live_s1 (~2 h). Projection: faan_s1 ~08:55, none_s2 ~09:30, shanten_s2 ~10:10.
- 05:47 live_s1 at iter 377. Same shape as live_s0: fast start (vs greedy +2.17 at iter 100, the best iter-100 score of any run), then fading (+1.63 at 200, +0.03 at 300); self-play win 8-17%.
- 07:02 live_s1 done (117 min). Vs greedy: +0.32 / +0.36 / +0.30 / +0.03 (peak +2.47); self-play win 11% falling to 7%. No breakthrough; it decays after the early peak.
  Tally: none 2/3, shanten 0/2, live 0/2, faan 1/1. Shanten-only shaping (shanten, live) never broke through in 4 runs,
  while unshaped and faan-aware did. Released faan_s1 (~1h45, done ~08:50).
- 08:53 faan_s1 done (111 min). Vs greedy: -0.58 / +0.60 / +1.00 / +1.80 (peak +3.23). No sharp breakthrough (self-play win 18%), but it climbed every window and was still rising at iter 1000.
  Last-250-window mean vs greedy (points/hand), per condition:
    none     -0.26 (pilot), +2.94, +1.81   -> mean +1.50
    shanten  +1.38, +0.49                  -> mean +0.94
    live     +0.64, +0.03                  -> mean +0.34
    faan     +3.50, +1.80                  -> mean +2.65
  Readings (n = 2-3, so hypotheses for the report, not conclusions):
   1. Shaping that only measures hand distance (shanten, live) speeds up the start (live is the best early) but lowers the ceiling and never broke through (0/4).
   2. Adding faan awareness removes that penalty: both faan runs are still improving at 1000, with the best final window and peak of any condition.
   3. Unshaped has the widest spread (stuck vs breakthrough).
  Released none_s2 (~35 min, done ~09:30). shanten_s2 follows (~10:10), past the 12 h window; stop it if you need the machine.
- 09:26 none_s2 done (33 min). Vs greedy: -0.02 / +0.36 / -0.62 / -1.49 (peak +2.07); self-play win falls 9% -> 4%; vs greedy win only 2.2% at the end.
  Stuck, then got worse. Unshaped now 2/4 broke through; last-window mean over the 4 runs = +0.75 (spread -1.49 to +2.94).
  So "no shaping" is high variance with a mean below faan's (+2.65, n=2). Released shanten_s2 (~40 min, done ~10:07); it's the last job queued.
- 10:07 shanten_s2 done (41 min): last250 +0.50, self-play win 10%, no breakthrough. Queue empty; the runner idles 30 min and then exits.

## Night 1 summary (13 runs, ~12.3 h)

Points per hand vs 3 greedy agents (mean of evals; "broke through" = self-play win > 25% in the last 250 iters):

| shaping | n | first 250 iters | last 250 iters (mean ± sd) | broke through |
|---|---|---|---|---|
| none    | 4 | -0.55 | +0.75 ± 1.99 | 2/4 |
| shanten | 3 | -0.31 | +0.79 ± 0.52 | 0/3 |
| live    | 2 | +0.29 | +0.33 ± 0.43 | 0/2 |
| faan    | 2 | -0.45 | +2.65 ± 1.20 | 1/2 (the other still climbing) |

Takeaways (hypotheses, small n):
1. Unshaped training is a coin flip: either a breakthrough (+1.8 to +2.9) or stuck/degrading (-1.5 to -0.3).
2. Hand-distance-only shaping (shanten, live) is reliable but caps the agent: low variance, never breaks through. live gives the fastest start.
3. faan-aware shaping has the best mean and both runs end on an upward trend. The extra term (being on course for 3 faan) seems to be what matters.

Suggested next steps (day):
- Failure analysis: play each model_best.pt and measure how often it's ready on a hand under 3 faan, its winning-hand types, and its deal-in rate. This tests hypothesis 2.
- Check whether training on the CPU is deterministic (reproducibility).
- Night 2: faan seeds 2-3, live seed 2, entropy sweep (exploration), min_faan 0 vs 3; shaping strength only if time allows.
- 10:17 Correction: the queue was NOT empty. The two shanten strength-sweep jobs (c03, c1) were still queued, and shanten_c03_s0 started at 10:16 (~40 min), then shanten_c1_s0 (~40 min), done ~11:40.
- 10:57 shanten_c03_s0 done (40 min). Vs greedy: -0.28 / +1.50 / +1.98 / +3.51 (peak +6.26); self-play win 9% -> 56%; last 250: win 17.6%, deal-in 7.0%.
  Broke through around iters 500-750 and is the best run of all on last-250 mean, peak, and win rate (faan_s0 was +3.50 / +6.14 / 14.5%).
  Same seed as shanten_s0 (+1.38) at coef 0.1 => the strength matters a lot. This weakens takeaway 2 from the night summary:
  "hand-distance shaping caps the agent" may really be "coef 0.1 is too weak". n=1, needs seeds. Released shanten_c1_s0.
- 11:38 shanten_c1_s0 done (41 min). Vs greedy: -0.74 / +1.07 / +1.74 / +2.38 (peak +4.30); self-play win 19% at the end, no breakthrough.
  Strength sweep on shanten, seed 0 (last-250 vs greedy): 0.1 -> +1.38, 0.3 -> +3.51, 1.0 -> +2.38. 0.3 is the best of the three; too strong hurts, too weak caps.
  Runner stopped after the last job (user leaving).
  Next: live and faan at coef 0.3 (2-3 seeds), plus shanten 0.3 seeds 1-2 to check that c03 wasn't luck.

## Failure analysis (12:00, analyze.py, 2000 identical deals per model, seat 0 vs 3 greedy) -> runs/analysis.txt / analysis.json
- Greedy reference: ready in 86% of hands, but 73% of its ready states are dead waits (no winning tile reaches 3 faan); 49% of hands are dead-ready only. Predicted failure confirmed, for greedy.
- Learned agents (every condition) mostly avoid it: dead share 3-18%. The true win/lose reward teaches that, with or without shaping.
  => The hypothesis "shanten shaping leads to dead waits" is REFUTED (shanten runs 3-7% dead share, faan runs 11-13%).
- The learned agents' actual failure is the opposite: they get ready too rarely (14-44% of hands vs greedy 86%), chase flushes (mixed one suit in 63-87% of wins, ~5.6-6.2 faan per win), and 36-44% of hands are draws.
- Across the 15 models, points vs greedy correlate with: win rate r=+0.96, ever-ready r=+0.91, draw r=-0.80, open hand r=+0.67; avg faan r=+0.05.
  The best agent (shanten_c03, +4.97 ± 0.54) is ready most often (44%) and almost always open (93%): it wins by getting ready faster, not by bigger hands.
- Deal-in is 6-8% for every agent, the same as greedy (r=-0.34). None of them learned defence; that's a limitation to discuss.
- Caveat: pilot_none and none_s0 predate model_best.pt, so they use their final checkpoint.
- 12:25 Winning-hand breakdown (analyze.py now records every faan name and a main route per win: flush > all pungs > dragons > winds > minor).
  Every learned agent collapses onto one route: flush (mixed/pure one suit) is the main route of 92-98% of wins in all 14 models, independent of shaping, strength and seed.
  Greedy spreads its wins: minor 38%, dragons 27%, flush 14%, all pungs 13%, winds 9%. Route entropy: greedy 2.12 bits, learned mean 0.30 (max 2.32).
  Rare hands are almost absent: all honors 0.3%, great dragons 0.3%, small dragons 1.1% of learned wins. All pungs appears in 11.5%, but mostly as a bonus on a flush.
  Flush share vs points r=-0.10: since every agent flushes, strength differences come from speed (ready rate), not from route choice.
  => Exploration story for the report: the policy locks onto the first route that reliably pays (one-suit hands are easy to learn: just discard two suits)
     and never explores alternatives. Test in night 2: does a higher entropy coef raise route entropy and/or points?

## Night 2 (started 2026-12-11 15:11)

- 15:11 smoke2 (faan, coef 0.3, ent 0.1) ran 3 iters + eval cleanly. Released shanten_c03_s1.
- 15:54 shanten_c03_s1 done (42 min). Vs greedy: -1.25 / +1.10 / +1.43 / +0.78 (peak +4.45); self-play win 19% at the end; no breakthrough. Last 250: win 7.4%, entropy 1.19.
  Compare shanten_c03_s0: +3.51 (broke through). So coef 0.3's big night-1 result was at least partly seed luck. Its shanten seed 1 at coef 0.1 got +0.49, so 0.3 is still ahead. Released shanten_c03_s2.
- 16:39 shanten_c03_s2 done (44 min). Vs greedy: +0.12 / +1.21 / +1.24 / +2.06 (peak +3.43); self-play win 16%; no sharp breakthrough, but still climbing.
  Shanten strength, 3 seeds (last-250 vs greedy): coef 0.1 = +1.38, +0.49, +0.50 (mean +0.79); coef 0.3 = +3.51, +0.78, +2.06 (mean +2.12).
  Paired by seed, 0.3 beats 0.1 every time (+2.13, +0.29, +1.56), and in the 251-750 windows too. First result that holds across seeds. Released faan_c03_s0.
- 17:41 faan_c03_s0 at iter 581: slow start (-2.4 at 100, -1.9 at 200), then broke through between 300 and 400. At 500: self-play win 52%, vs greedy +5.85 (win 21%), the best single eval of any run so far.
- 17:47 Paused at the user's request: the 7 remaining jobs are prefixed "#PAUSED " in queue.txt. The runner stops after faan_c03_s0.
- 18:21 faan_c03_s0 done (102 min). Vs greedy: -1.58 / +2.33 / +5.01 / +5.52 (peak +8.01); self-play win 4% -> 69%; last 250: win 20.8%, entropy 0.78.
  Best run so far on every measure (prev best: faan_s0 +3.50, shanten_c03_s0 +3.51). Held its gain to the end, with no late regression.
  Seed 0, faan: coef 0.1 -> +3.50, coef 0.3 -> +5.52. n=1 for faan at 0.3; faan_c03_s1/s2 are queued (paused).
  Runner stopped at the user's request (exit 144 = my kill, expected). Resume: sed -i '' 's/^#PAUSED //' queue.txt, then relaunch.
- 12-12 01:14 Resumed. Moved faan_c03_s1 to the front (most decision-relevant). Order: faan_c03_s1, 4 entropy runs, live_c03_s0, faan_c03_s2 (~8.5 h).
- 02:14 faan_c03_s1 at iter 590: broke through ~iter 300-500, same shape as faan_c03_s0. At 500: self-play win 45%, vs greedy +6.14 (win 16%).
- 02:53 faan_c03_s1 done (98 min). Vs greedy: -1.42 / +2.25 / +4.28 / +6.17 (peak +8.75, new best); self-play win 58%; last 250: win 20.0%.
  faan at coef 0.3, 2 seeds: +5.52, +6.17 (mean +5.85) vs coef 0.1: +3.50, +1.80 (mean +2.65). Paired: +2.02, +4.37. Both 0.3 runs broke through, both still rising at the end.
  The 0.3 runs start worse (first 250: -1.5 vs -0.4) but overtake by iters 251-500. A consistent cost-then-payoff pattern. Released shanten_c03_e03_s0.
- 03:33 shanten_c03_e03_s0 done (40.5 min). Vs greedy: -1.02 / +0.25 / +1.65 / +1.45 (peak +3.58); self-play win 18%; entropy stays high (1.63 vs 0.79 at ent 0.01).
  Seed 0: ent 0.01 -> +3.51, ent 0.03 -> +1.45. More entropy kept the policy more random and slower; no breakthrough.
  Route diversity (the actual exploration question) needs analyze.py at the end. Released shanten_c03_e1_s0.
- 04:14 shanten_c03_e1_s0 done (40 min). Vs greedy: -1.73 / -0.91 / -0.99 / -1.32 (peak +0.83); win 2.8%; entropy 1.90 (close to uniform over legal moves). Never learned.
  Seed 0 entropy sweep (last-250 vs greedy): 0.01 -> +3.51, 0.03 -> +1.45, 0.1 -> -1.32. Monotonic: more entropy bonus = worse; at 0.1 the bonus swamps the reward.
  Continuing with seed 1 of both as planned (needed to call the trend reliable). Released shanten_c03_e03_s1.
- 04:15 Queue change: dropped shanten_c03_e1_s1 (ent 0.1 is degenerate, so a second seed is low value) and added shanten_c03_e003_s0 (ent 0.003) to bracket the sweep from below. Is less than the default better?
- 04:55 shanten_c03_e03_s1 done (40 min). Vs greedy: -1.51 / +0.04 / +1.49 / +1.68 (peak +3.79); entropy 1.63.
  Seed 1: ent 0.01 -> +0.78, ent 0.03 -> +1.68 (better this time). Seed 0 was the reverse (+3.51 vs +1.45). So 0.01 vs 0.03 is inconclusive (seed noise > effect);
  only "0.1 is clearly too much" is solid. ent 0.03 consistently keeps entropy at ~1.63 and slows early learning (window 251-500: +0.25/+0.04 vs +1.50/+1.10). Released shanten_c03_e003_s0.
- 05:35 shanten_c03_e003_s0 done (40 min). Vs greedy: -0.63 / -0.26 / +0.19 / +0.72 (peak +2.30); entropy collapsed to 0.34 (the lowest of any run); self-play win 13%.
  Seed 0 entropy sweep, last-250 vs greedy: 0.003 -> +0.72 | 0.01 -> +3.51 | 0.03 -> +1.45 | 0.1 -> -1.32. An inverted U:
  too little bonus = premature convergence (entropy 0.34, stuck), too much = stays random (entropy 1.90). The default 0.01 sits near the top.
  Seeds: 0.01 and 0.03 have 2 each (inconclusive between them); 0.003 and 0.1 have 1 each. Released live_c03_s0.
- 07:29 live_c03_s0 done (113.5 min). Vs greedy: -0.15 / +0.82 / +0.79 / +1.06 (peak +2.82); self-play win ~10%; no breakthrough.
  Strength barely helped live (0.1 -> +0.64, 0.3 -> +1.06), unlike shanten and faan. live is now 0/3 breakthroughs, the only condition never to break through.
  Seed 0 at coef 0.3: shanten +3.51, live +1.06, faan +5.52. So the live-tile term seems to hurt on its own, while adding the faan term on top of it gives the best results.
  Possible reason: the live bonus rewards keeping many waits open (a broad, flexible hand), which works against committing to the flush plan that wins. Released faan_c03_s2 (last job).
- 08:15 faan_c03_s2 at iter 464: broke through ~iter 300-400 (self-play win 45% at 400, vs greedy +2.36). Same shape as faan_c03 s0/s1: worse start, takeoff around 300-400.
- 08:59 faan_c03_s2 done (90 min). Vs greedy: -1.30 / +2.16 / +4.25 / +5.16 (peak +7.13); self-play win 67%; last 250: win 18.3%.
  Queue finished; runner stopped by me (exit 144 expected).

## Night 2 summary (10 runs)

Last-250-iteration mean, points per hand vs 3 greedy agents:

| condition | seeds | runs | mean | broke through |
|---|---|---|---|---|
| faan, coef 0.3     | 3 | +5.52, +6.17, +5.16 | **+5.62** | 3/3 |
| faan, coef 0.1     | 2 | +3.50, +1.80        | +2.65 | 1/2 |
| shanten, coef 0.3  | 3 | +3.51, +0.78, +2.06 | +2.12 | 1/3 |
| shanten, coef 0.1  | 3 | +1.38, +0.49, +0.50 | +0.79 | 0/3 |
| none               | 4 | -0.26, +2.94, +1.81, -1.49 | +0.75 | 2/4 |
| live, coef 0.3     | 1 | +1.06 | | 0/1 |
| live, coef 0.1     | 2 | +0.64, +0.03 | +0.34 | 0/2 |

Entropy sweep (shanten 0.3): 0.003 -> +0.72 (s0) | 0.01 -> +3.51, +0.78 | 0.03 -> +1.45, +1.68 | 0.1 -> -1.32 (s0). Inverted U; 0.01 vs 0.03 not separable.

Headline: faan-aware shaping at coef 0.3 is the only condition that broke through on every seed, with the lowest spread (+5.16 to +6.17) and the highest mean.
Strength 0.1 -> 0.3 helps shanten (3/3 seeds) and faan (2/2 seeds), but barely helps live.

## Failure analysis rerun (09:20, 23 models, 2000 identical deals each) -> runs/analysis.txt / analysis.json
- faan coef 0.3 on fresh deals: +5.96 ± 0.56, +4.44 ± 0.52, +6.24 ± 0.61 (the training-time evals hold up). These are the fastest agents: ready in 43-47% of hands (others 14-31%),
  fewest draws (33-34%), open 90-91%. Still ~96% flush wins.
- Entropy bonus vs route diversity (route entropy in bits, greedy = 2.12): 0.003 -> 0.09 (99% flush) | 0.01 -> 0.20-0.65 | 0.03 -> 0.32, 0.59 | 0.1 -> 1.48 (61% flush).
  More exploration does widen the routes, but only at 0.1, where the agent can't win (-0.67). Across all 23 models, route diversity vs points r = -0.25.
  => This supports the user's point: committing to the easiest route is good play here. The flush "collapse" is a sensible specialisation, not the failure.
- Points vs ready rate r = +0.96 (23 models). Speed to ready is the single behaviour that separates good agents from bad.
- Deal-in 6-8% everywhere, including the best agents (r = -0.09 with points). No defence learned: the main limitation.

## Night 3 (12-12, started 11:09)
Motivation: faan_c03 runs still rising at iter 900-999 (s0 +5.64, s1 +6.80, s2 +5.46 per-100 window), unlike the
none pilot which plateaued ~300. Breakthrough coincides with entropy drop 1.5 -> 1.0 at iter 300-400.
- Added `--ent-end` to train.py: ent coef decays linearly from --ent-coef to --ent-end; logged as `ent_coef`.
- smoke3 ok (0.03 -> 0.0165 -> 0.003 over 3 iters).
- Queue: faan_c03_long_s1 (3000 iters, ~5 h), then faan_c03_anneal_s0/s1/s2 (0.03 -> 0.003, 1000 iters, ~4.5 h).

### faan_c03_long_s1 done 16:03 (293.6 min). 250-iter windows of greedy_points / dealin / entropy:
0-249 -1.61/.070/1.57 | 500-749 +2.02/.066/1.24 | 1000-1249 +5.25/.068/0.86 | 1250-1499 +6.08/.062/0.87
1750-1999 +6.70/.050/0.85 | 2000-2249 +6.74/.049/0.85 | 2500-2749 +6.03/.054/0.79 | 2750-2999 +5.52/.056/0.79
Best eval 9.56 @ iter 2070 (model_best.pt). Plateau ~iter 1750-2250 at ~+6.7, then mild regression (self-play drift).
Late-breaking (this seed broke through later than faan_c03_s1), so 1000-iter numbers understate the asymptote.
Deal-in falls 7% -> 5% after iter 1500: first sign of (weak) defence, only with long training.
- 17:46 faan_c03_anneal_s0 done (103 min). 250-iter windows greedy_points/entropy/sp_win:
  anneal: -1.33/1.76/.06 | +0.95/1.51/.22 | +4.40/1.12/.44 | +4.60/0.82/.53
  fixed (faan_c03_s0): -1.58/1.57/.04 | +2.33/1.22/.31 | +5.01/0.90/.63 | +5.52/0.78/.69
  Broke through, but later and lower than fixed 0.01 on seed 0 (n=1). The high early bonus delays the entropy drop
  (1.51 vs 1.22 at 251-500), and the breakthrough follows it. Released faan_c03_anneal_s1.
- 19:55 faan_c03_anneal_s1 done (129 min). anneal: -0.17/1.74/.09 | +1.89/1.51/.13 | +1.76/1.26/.18 | +2.09/0.85/.26
  fixed (faan_c03_s1): -1.42/1.52/.05 | +2.25/1.16/.29 | +4.28/0.87/.49 | +6.17/0.85/.58
  Better start (best first-250 of any faan-0.3 run), then stalls; borderline breakthrough (sp_win 0.26). Worse than fixed by ~4 points.
  Anneal 2 seeds: +4.60, +2.09 vs fixed +5.52, +6.17. The schedule hurts so far. Released faan_c03_anneal_s2 (last job, done ~21:45).
- 22:01 faan_c03_anneal_s2 done (126 min). anneal: -0.67/1.76/.08 | +1.60/1.56/.16 | +2.82/1.30/.29 | +5.03/0.85/.51
  fixed (faan_c03_s2): -1.30/1.57/.05 | +2.16/1.17/.34 | +4.25/0.87/.58 | +5.16/0.83/.67
  Night 3 queue finished; runner stopped by me (exit 144 expected).

## Night 3 summary: entropy annealing 0.03 -> 0.003 vs fixed 0.01 (faan 0.3), last-250 vs greedy
  seed 0: +4.60 vs +5.52 | seed 1: +2.09 vs +6.17 | seed 2: +5.03 vs +5.16  -> mean +3.91 vs +5.62. Worse on every seed.
  Anneal starts better (first 250: -1.33/-0.17/-0.67 vs -1.58/-1.42/-1.30) but keeps entropy high through iters 250-750
  (~1.5 vs ~1.2), and the breakthrough waits for entropy to fall. Commitment, not extra early exploration, drives learning here.
