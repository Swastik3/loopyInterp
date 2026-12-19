"""
Inkling 2 Mini Exp2 steering on Modal (transfer + multiloop for the top behaviors).

Volumes (Modal v2):
  loopy-inkling-hf    HF cache with thinkingmachines/Inkling-2-Mini (pinned revision, no MTP head)
  loopy-inkling-runs  /runs/v1: config_inkling.json, vectors/inkling, baseline/inkling (controls),
                      exp2/inkling (splits, baseline sweep, selection.json); results are written here
Secret: loopy-openai (OPENAI_API_KEY) for the judge.

Every GPU job runs exp2_steer.py in-process with CHECKPOINT = volume commit, so each saved chunk
(one batch of 64 answers) is persisted; a preempted or crashed container is retried and resumes from
the saved rows. GPU containers are capped at MAX_GPUS (account limit is 10).

  modal run steering/modal_inkling.py::setup          # download weights into the HF volume
  modal run steering/modal_inkling.py::smoke          # 2-question transfer + multiloop on one behavior
  modal run --detach steering/modal_inkling.py::main  # full run; survives the laptop disconnecting
  modal run steering/modal_inkling.py::merge          # rebuild summaries from saved rows (no GPU)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
REPO_ID = "thinkingmachines/Inkling-2-Mini"
REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"   # weights unchanged since release; later commits edit the card
MULTIPLIERS = ["-32", "-16", "-8", "-4", "4", "8", "16", "32"]   # same grid as the baseline sweep
MAX_GPUS = 6
RUN_DIR = "/runs/v1"

app = modal.App("loopy-inkling-exp2")
hf_vol = modal.Volume.from_name("loopy-inkling-hf", create_if_missing=True, version=2)
runs_vol = modal.Volume.from_name("loopy-inkling-runs", create_if_missing=True, version=2)
openai_secret = modal.Secret.from_name("loopy-openai")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.27.1", "openai>=1.60", "tqdm", "accelerate", "numpy", "tiktoken",
                 "huggingface_hub")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "8",
          "PYTHONUNBUFFERED": "1"})
    .add_local_dir(HERE, "/root/steering", ignore=["runs", "**/__pycache__", "*.pyc", ".DS_Store"])
)
VOLUMES = {"/hf": hf_vol, "/runs": runs_vol}


def _exp2(hook_commit: bool):
    """Import exp2_steer from the baked-in code with the volume commit as its checkpoint."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, "/root/steering")
    os.chdir("/root/steering")
    import logging
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO, force=True)
    import exp2_steer as E
    if hook_commit:
        E.CHECKPOINT = runs_vol.commit
    return E


@app.function(image=image, volumes=VOLUMES, cpu=4, memory=8192, timeout=3600)
def download():
    from huggingface_hub import snapshot_download
    path = snapshot_download(REPO_ID, revision=REVISION, ignore_patterns=["mtp.safetensors", ".eval_results/*"])
    # Offline loads resolve "main"; a download by commit hash does not write that ref, so point it at the pin.
    refs = Path(path).parents[1] / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(REVISION)
    hf_vol.commit()
    return path


@app.function(image=image, volumes=VOLUMES, secrets=[openai_secret], gpu="A100-80GB", cpu=8, memory=98304,
              timeout=24 * 3600, max_containers=MAX_GPUS,
              retries=modal.Retries(max_retries=5, initial_delay=30.0, backoff_coefficient=1.0))
def run(argv: list[str]) -> str:
    runs_vol.reload()
    E = _exp2(hook_commit=True)
    t0 = time.time()
    E.main(argv)
    runs_vol.commit()
    return f"{' '.join(argv)}: done in {(time.time() - t0) / 60:.1f} min"


@app.function(image=image, volumes=VOLUMES, secrets=[openai_secret], cpu=2, memory=8192, timeout=3600)
def summarize(argv: list[str]) -> str:
    """Rebuild a stage's summaries from saved rows only; refuses to generate (no GPU here)."""
    runs_vol.reload()
    E = _exp2(hook_commit=True)

    def no_model(*a, **k):
        raise RuntimeError("rows missing: this stage still needs generation on a GPU")
    E.LoopedLM = no_model
    E.main(argv)
    runs_vol.commit()
    return f"{' '.join(argv)}: summarized"


@app.function(image=image, volumes=VOLUMES, cpu=1, memory=2048, timeout=600)
def prepare_smoke(out_name: str):
    """A throwaway out dir with the real splits and selection, so smoke rows never mix with real ones."""
    import shutil
    runs_vol.reload()
    src, dst = Path(RUN_DIR) / "exp2" / "inkling", Path(RUN_DIR) / out_name / "inkling"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in ("splits.json", "selection.json"):
        shutil.copy(src / f, dst / f)
    runs_vol.commit()


def args_for(stage: str, behavior: str | None = None, out_name: str = "exp2", extra: list[str] = ()) -> list[str]:
    a = ["--run_dir", RUN_DIR, "--model", "inkling", "--stage", stage, "--out_name", out_name,
         "--multipliers", *MULTIPLIERS, *extra]
    return a + (["--behaviors", behavior] if behavior else [])


def top_behaviors() -> list[str]:
    import json
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["modal", "volume", "get", "--force", "loopy-inkling-runs", "v1/exp2/inkling/selection.json", d],
                       check=True, capture_output=True)
        return json.load(open(Path(d) / "selection.json"))["top"]


@app.function(image=image, cpu=1, memory=1024, timeout=24 * 3600)
def orchestrate(behaviors: list[str]) -> list[str]:
    """Remote driver so a detached run does not depend on the laptop: 3 transfer + 3 multiloop GPU jobs."""
    jobs = [args_for("transfer", b) for b in behaviors] + [args_for("multiloop", b) for b in behaviors]
    assert len(jobs) <= MAX_GPUS, jobs
    out = [str(r) for r in run.map(jobs, return_exceptions=True)]
    out += [summarize.remote(args_for("transfer")), summarize.remote(args_for("multiloop"))]
    return out


@app.local_entrypoint()
def setup():
    print("weights at", download.remote())


@app.local_entrypoint()
def smoke():
    b = top_behaviors()[0]
    prepare_smoke.remote("exp2_modalsmoke")
    extra = ["--max_q", "2", "--chunk", "16"]
    for r in run.map([args_for("transfer", b, "exp2_modalsmoke", extra),
                      args_for("multiloop", b, "exp2_modalsmoke", extra)], return_exceptions=True):
        print(r)
    # A second pass over the same out dir must find every row saved and generate nothing.
    print(summarize.remote(args_for("multiloop", b, "exp2_modalsmoke", extra)))


@app.local_entrypoint()
def main():
    behaviors = top_behaviors()
    print("top behaviors:", behaviors)
    for r in orchestrate.remote(behaviors):
        print(r)


@app.local_entrypoint()
def merge():
    print(summarize.remote(args_for("transfer")))
    print(summarize.remote(args_for("multiloop")))
