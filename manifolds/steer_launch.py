"""Run the manifold-steering pipeline across every visible GPU.

Captures each (model, task) first, then splits steering into shards that a
queue hands to free GPUs, then writes reports on the CPU. Logs go to
<output>/logs/. Extra arguments after `--` are passed to every steer.py call.

  python manifolds/steer_launch.py --models-root /workspace/models
  python manifolds/steer_launch.py --models ouro --tasks weekdays -- --waypoints 25
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "steer.py"
DIRECTORIES = {"ouro": "ouro-2.6b", "huginn": "huginn", "standard": "qwen3-4b-base"}


def gpu_count():
    try:
        import torch

        return torch.cuda.device_count()
    except ImportError:
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(DIRECTORIES), default=["ouro", "huginn", "standard"])
    parser.add_argument("--tasks", nargs="+", choices=("weekdays", "age", "mod7"), default=["weekdays", "age", "mod7"])
    parser.add_argument("--models-root", type=Path, default=HERE.parent / "models")
    parser.add_argument("--output", type=Path, default=HERE / "results_steer")
    parser.add_argument("--gpus", nargs="+", type=int, help="GPU indices (default: all visible).")
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument("--shards", type=int, help="Steering shards per (model, task); default = number of GPU slots.")
    parser.add_argument("passthrough", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    extra = args.passthrough[1:] if args.passthrough[:1] == ["--"] else args.passthrough

    gpus = args.gpus if args.gpus is not None else list(range(gpu_count()))
    if not gpus:
        parser.error("No CUDA GPUs visible.")
    slots = [g for g in gpus for _ in range(args.jobs_per_gpu)]
    shards = args.shards or len(slots)
    logs = args.output / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def command(stage, model, task, *more):
        return [
            sys.executable, str(SCRIPT), stage,
            "--model", model, "--task", task,
            "--model-dir", str(args.models_root / DIRECTORIES[model]),
            "--output", str(args.output),
            *more, *extra,
        ]

    jobs = []  # (name, command, dependency names)
    for model in args.models:
        for task in args.tasks:
            capture = f"capture-{model}-{task}"
            jobs.append((capture, command("capture", model, task), []))
            for shard in range(shards):
                jobs.append(
                    (f"steer-{model}-{task}-{shard}of{shards}",
                     command("steer", model, task, "--shard", f"{shard}/{shards}"), [capture])
                )

    pending, running, done, failed = list(jobs), {}, set(), set()
    free = list(slots)
    started = time.time()
    while pending or running:
        for name, (process, gpu, handle) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            handle.close()
            free.append(gpu)
            del running[name]
            (done if code == 0 else failed).add(name)
            print(f"[{time.time() - started:7.0f}s] {'done' if code == 0 else f'FAILED ({code})'}: {name}", flush=True)
        for job in list(pending):
            name, cmd, needs = job
            if any(n in failed for n in needs):
                pending.remove(job)
                failed.add(name)
                print(f"skipped (dependency failed): {name}", flush=True)
                continue
            if not free or not all(n in done for n in needs):
                continue
            gpu = free.pop(0)
            handle = open(logs / f"{name}.log", "w")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            running[name] = (subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, env=env), gpu, handle)
            pending.remove(job)
            print(f"[{time.time() - started:7.0f}s] start on GPU {gpu}: {name}", flush=True)
        time.sleep(2)

    for model in args.models:
        for task in args.tasks:
            if any(n.startswith(f"steer-{model}-{task}-") for n in failed):
                print(f"report skipped for {model}/{task}: a shard failed", flush=True)
                continue
            name = f"report-{model}-{task}"
            with open(logs / f"{name}.log", "w") as handle:
                code = subprocess.call(command("report", model, task, "--device", "cpu"), stdout=handle, stderr=subprocess.STDOUT)
            (done if code == 0 else failed).add(name)
            print(f"{'done' if code == 0 else 'FAILED'}: {name}", flush=True)
    print(f"finished in {time.time() - started:.0f}s; {len(failed)} failed: {sorted(failed)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
