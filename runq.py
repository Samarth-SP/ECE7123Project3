"""Run train.py jobs from queue.txt one at a time.

python runq.py [grace_min]   run the queue. queue.txt is re-read before every job, so it can be edited while running.
                             After each job it pauses until runs/.next exists (touched after review) or grace_min
                             minutes pass (default 10; 0 = no pause). Exits after 30 idle minutes with an empty queue.
python runq.py status        state and latest metrics of every queued run

queue.txt: one job per line, `name --train-py-args ...`, # comments. A job is finished once runs/<name>/done exists;
delete that file to rerun it. Events (START / DONE / FAILED / QUEUE EMPTY / EXIT) go to runs/queue_events.log.
"""
import json, os, shlex, subprocess, sys, time

EVENTS = "runs/queue_events.log"


def jobs():
    out = []
    for line in open("queue.txt"):
        line = line.split("#")[0].strip()
        if line:
            name, *args = shlex.split(line)
            out.append((name, args))
    return out


def event(msg):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(EVENTS, "a") as f:
        f.write(line + "\n")


def run(grace_min):
    idle = 0
    while True:
        pending = [(n, a) for n, a in jobs() if not os.path.exists(f"runs/{n}/done")]
        if not pending:
            if idle == 0:
                event("QUEUE EMPTY")
            if idle >= 30:
                event("EXIT")
                return
            idle += 1
            time.sleep(60)
            continue
        idle = 0
        name, args = pending[0]
        d = f"runs/{name}"
        os.makedirs(d, exist_ok=True)
        if os.path.exists(f"{d}/log.jsonl"):
            os.remove(f"{d}/log.jsonl")   # partial log from an interrupted attempt
        event(f"START {name} {' '.join(args)}")
        t = time.time()
        with open(f"{d}/stdout.log", "w") as f:
            rc = subprocess.call([sys.executable, "train.py", "--name", name, *args], stdout=f, stderr=subprocess.STDOUT)
        with open(f"{d}/done", "w") as f:
            f.write("ok\n" if rc == 0 else f"failed rc={rc}\n")
        event(f"{'DONE' if rc == 0 else 'FAILED'} {name} rc={rc} {(time.time() - t) / 60:.1f}min")
        deadline = time.time() + grace_min * 60
        while time.time() < deadline and not os.path.exists("runs/.next"):
            time.sleep(5)
        if os.path.exists("runs/.next"):
            os.remove("runs/.next")


def status():
    keys = ["sp_win_rate", "greedy_points", "greedy_win", "greedy_dealin", "random_points", "random_win"]
    print(f"{'run':24s} {'state':12s} {'iter':>5s} " + " ".join(f"{k:>13s}" for k in keys))
    for name, _ in jobs():
        d = f"runs/{name}"
        st = open(f"{d}/done").read().strip() if os.path.exists(f"{d}/done") else "running?" if os.path.exists(f"{d}/log.jsonl") else "pending"
        rows = [json.loads(l) for l in open(f"{d}/log.jsonl")] if os.path.exists(f"{d}/log.jsonl") else []
        ev = [r for r in rows if "greedy_points" in r]
        last = {**(ev[-1] if ev else {}), **(rows[-1] if rows else {})}
        print(f"{name:24s} {st:12s} {last.get('iter', ''):>5} " + " ".join(f"{last[k]:13.3f}" if k in last else f"{'':13s}" for k in keys))


if __name__ == "__main__":
    os.makedirs("runs", exist_ok=True)
    if sys.argv[1:2] == ["status"]:
        status()
    else:
        run(float(sys.argv[1]) if len(sys.argv) > 1 else 10)
