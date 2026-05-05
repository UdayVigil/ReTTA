#!/usr/bin/env python3
"""
Modal runner for TEA/HF CIFAR-10-C suite on rented GPUs.

Quick start:
  # 1) install + auth
  pip install -U modal
  modal setup

  # 2) upload dataset once (needs CIFAR-10-C folder and labels.npy)
  modal volume create tea-cifar10c-data
  modal volume put tea-cifar10c-data \
    /Users/vasu/Downloads/files/data/CIFAR-10-C /CIFAR-10-C

  # 3) cheap smoke test (HF only, 500 examples, severity=5)
  modal run modal_run_cifar10c_suite.py --mode smoke --methods hf_ws_tta

  # 4) sev-5 + clean, all baselines in parallel (5 GPUs)
  modal run modal_run_cifar10c_suite.py::sev5_baseline_compare

  # 4b) full run
  modal run modal_run_cifar10c_suite.py --mode full --methods hf_ws_tta

  # 5) download logs/results
  modal volume get tea-cifar10c-results / ./modal_results
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "tea-cifar10c-suite"
DATA_VOL_NAME = "tea-cifar10c-data"
RESULTS_VOL_NAME = "tea-cifar10c-results"
REMOTE_PROJECT_DIR = "/root/tea_base"
REMOTE_DATA_DIR = "/vol/data"
REMOTE_RESULTS_DIR = "/vol/results"

METHOD_CFG: Dict[str, str] = {
    "source": "cfgs/cifar10/source.yaml",
    "norm": "cfgs/cifar10/norm.yaml",
    "tent": "cfgs/cifar10/tent.yaml",
    "tea": "cfgs/cifar10/energy.yaml",
    "hf_ws_tta": "cfgs/cifar10/hf_ws_tta.yaml",
}

DEFAULT_METHODS = ["hf_ws_tta"]
SCRIPT_ORDER_METHODS = ["source", "norm", "tent", "tea", "hf_ws_tta"]

app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime",
        add_python="3.10",
    )
    .apt_install("git")
    .pip_install(
        "yacs==0.1.8",
        "iopath==0.1.10",
        "pandas",
        "matplotlib",
        "torchmetrics",
        "pytorch_wavelets",
        "PyWavelets",
        "git+https://github.com/RobustBench/robustbench.git",
    )
    .add_local_dir(".", remote_path=REMOTE_PROJECT_DIR)
)

data_vol = modal.Volume.from_name(DATA_VOL_NAME, create_if_missing=True)
results_vol = modal.Volume.from_name(RESULTS_VOL_NAME, create_if_missing=True)


def _run_and_tee(
    cmd: List[str],
    log_path: Path,
    cwd: str,
    extra_log_paths: List[Path] | None = None,
) -> None:
    if extra_log_paths is None:
        extra_log_paths = []
    all_logs = [log_path, *extra_log_paths]
    for p in all_logs:
        p.parent.mkdir(parents=True, exist_ok=True)
    files = [p.open("a", encoding="utf-8") for p in all_logs]
    try:
        for f in files:
            f.write(f"\n$ {' '.join(cmd)}\n")
            f.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            for f in files:
                f.write(line)
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"Command failed (exit {code}): {' '.join(cmd)}")
    finally:
        for f in files:
            f.close()


def _append_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text)


def _sanitize_tag(text: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text.strip())
    return safe.strip("_") or "run"


@app.function(
    image=image,
    gpu="A10G",
    timeout=60 * 60 * 6,
    cpu=4,
    memory=16384,
    volumes={
        REMOTE_DATA_DIR: data_vol,
        REMOTE_RESULTS_DIR: results_vol,
    },
)
def run_suite(
    methods: List[str] = DEFAULT_METHODS,
    num_ex: int = 10000,
    severities: List[int] | None = None,
    extra_opts: List[str] | None = None,
) -> str:
    if severities is None:
        severities = [5, 4, 3, 2, 1]
    if extra_opts is None:
        extra_opts = []

    project_dir = REMOTE_PROJECT_DIR
    logs_dir = Path(REMOTE_RESULTS_DIR) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%y%m%d-%H%M%S")
    run_log = logs_dir / f"suite_{ts}.log"

    for m in methods:
        if m not in METHOD_CFG:
            raise ValueError(f"Unknown method '{m}'. Available: {sorted(METHOD_CFG)}")
        cfg = METHOD_CFG[m]
        cmd = [
            "python",
            "main.py",
            "--cfg",
            cfg,
            "DATA_DIR",
            REMOTE_DATA_DIR,
            "CORRUPTION.NUM_EX",
            str(num_ex),
            "CORRUPTION.SEVERITY",
            str(severities),
        ] + extra_opts
        banner = f"\n=== {m} | cfg={cfg} | num_ex={num_ex} | severities={severities} ===\n"
        print(banner)
        _append_text(run_log, banner)
        _run_and_tee(cmd, run_log, cwd=project_dir)

    # Parse all generated logs into csv/json summary when available.
    parse_cmd = [
        "python",
        "paper_results/parse_logs.py",
        "--logs_dir",
        str(logs_dir),
        "--output_csv",
        str(Path(REMOTE_RESULTS_DIR) / f"results_{ts}.csv"),
        "--output_json",
        str(Path(REMOTE_RESULTS_DIR) / f"results_{ts}.json"),
    ]
    try:
        _run_and_tee(parse_cmd, run_log, cwd=project_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] parse_logs failed: {exc}")

    return f"Done. Logs/results under {REMOTE_RESULTS_DIR}"


@app.function(
    image=image,
    gpu="A10G",
    timeout=60 * 60 * 6,
    cpu=4,
    memory=16384,
    volumes={
        REMOTE_DATA_DIR: data_vol,
        REMOTE_RESULTS_DIR: results_vol,
    },
)
def run_single_config(
    method: str,
    cfg: str,
    num_ex: int = 10000,
    severities: List[int] | None = None,
    extra_opts: List[str] | None = None,
    run_tag: str = "",
) -> Dict[str, str]:
    """
    One full config run (intended for parallel Modal fan-out).
    """
    if severities is None:
        severities = [5, 4, 3, 2, 1]
    if extra_opts is None:
        extra_opts = []

    project_dir = REMOTE_PROJECT_DIR
    logs_dir = Path(REMOTE_RESULTS_DIR) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%y%m%d-%H%M%S")
    tag = _sanitize_tag(run_tag or method)
    per_log = logs_dir / f"sweep_{tag}_{method}_{ts}.log"

    cmd = [
        "python",
        "main.py",
        "--cfg",
        cfg,
        "DATA_DIR",
        REMOTE_DATA_DIR,
        "CORRUPTION.NUM_EX",
        str(num_ex),
        "CORRUPTION.SEVERITY",
        str(severities),
    ] + extra_opts

    banner = (
        f"\n=== sweep config ===\n"
        f"tag={tag}\nmethod={method}\ncfg={cfg}\nnum_ex={num_ex}\n"
        f"severities={severities}\nextra_opts={extra_opts}\n"
    )
    _append_text(per_log, banner)
    _run_and_tee(cmd, per_log, cwd=project_dir)

    return {
        "tag": tag,
        "method": method,
        "cfg": cfg,
        "log": str(per_log),
    }


@app.function(
    image=image,
    timeout=60 * 60,
    cpu=2,
    memory=4096,
    volumes={REMOTE_RESULTS_DIR: results_vol},
)
def aggregate_sweep_logs(run_tag: str) -> str:
    """
    Parse sweep logs for a tag into csv/json in /vol/results.
    """
    run_tag = _sanitize_tag(run_tag)
    logs_dir = Path(REMOTE_RESULTS_DIR) / "logs"
    if not logs_dir.exists():
        return f"No logs dir found: {logs_dir}"

    selected = sorted(logs_dir.glob(f"sweep_{run_tag}_*.log"))
    if not selected:
        return f"No logs found for tag={run_tag}"

    temp_dir = Path(REMOTE_RESULTS_DIR) / "_parse_tmp" / run_tag
    temp_dir.mkdir(parents=True, exist_ok=True)
    for src in selected:
        dst = temp_dir / src.name.replace(f"sweep_{run_tag}_", "")
        dst.write_text(src.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")

    out_csv = Path(REMOTE_RESULTS_DIR) / f"sweep_{run_tag}.csv"
    out_json = Path(REMOTE_RESULTS_DIR) / f"sweep_{run_tag}.json"
    parse_cmd = [
        "python",
        "paper_results/parse_logs.py",
        str(temp_dir),
        "--out-csv",
        str(out_csv),
        "--out-json",
        str(out_json),
    ]
    _run_and_tee(parse_cmd, Path(REMOTE_RESULTS_DIR) / f"sweep_{run_tag}_parse.log", cwd=REMOTE_PROJECT_DIR)
    return f"Wrote {out_csv} and {out_json}"


@app.function(
    image=image,
    gpu="A10G",
    timeout=60 * 60 * 8,
    cpu=4,
    memory=16384,
    volumes={
        REMOTE_DATA_DIR: data_vol,
        REMOTE_RESULTS_DIR: results_vol,
    },
)
def run_suite_shell_compatible(
    data_dir: str = REMOTE_DATA_DIR,
    run_source: bool = False,
    run_norm: bool = False,
    run_tent: bool = False,
    run_tea: bool = False,
    run_hf_ws_tta: bool = True,
    num_ex: int = 10000,
) -> str:
    """
    Mirrors paper_results/run_cifar10c_suite.sh order and naming.
    """
    selected = []
    if run_source:
        selected.append("source")
    if run_norm:
        selected.append("norm")
    if run_tent:
        selected.append("tent")
    if run_tea:
        selected.append("tea")
    if run_hf_ws_tta:
        selected.append("hf_ws_tta")

    if not selected:
        raise ValueError("No methods enabled. Set at least one run_* flag to True.")

    project_dir = REMOTE_PROJECT_DIR
    logs_dir = Path(REMOTE_RESULTS_DIR) / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%y%m%d-%H%M%S")
    run_log = logs_dir / f"run_cifar10c_suite_{ts}.log"

    ordered = [m for m in SCRIPT_ORDER_METHODS if m in selected]
    for m in ordered:
        cfg = METHOD_CFG[m]
        per_method_log = logs_dir / f"{m}_{ts}.log"
        banner = f"=== {m} ===\n"
        print(banner)
        _append_text(run_log, banner)
        _append_text(per_method_log, banner)
        cmd = [
            "python",
            "main.py",
            "--cfg",
            cfg,
            "DATA_DIR",
            data_dir,
            "CORRUPTION.NUM_EX",
            str(num_ex),
        ]
        _run_and_tee(cmd, run_log, cwd=project_dir, extra_log_paths=[per_method_log])
        _append_text(run_log, f"Wrote {per_method_log}\n")

    _append_text(run_log, f"All runs finished. Logs in {logs_dir}\n")
    print(f"All runs finished. Logs in {logs_dir}")
    return f"Shell-compatible run complete. Logs/results under {REMOTE_RESULTS_DIR}"


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    methods: str = "hf_ws_tta",
    num_ex: int = 10000,
):
    """
    mode:
      - smoke: quick budget run (500 examples, severity [5])
      - full: full protocol (defaults to 10000 examples, severities [5,4,3,2,1])
    """
    method_list = [m.strip() for m in methods.split(",") if m.strip()]
    if not method_list:
        raise ValueError("No methods provided. Example: --methods hf_ws_tta or source,norm,tent,tea,hf_ws_tta")

    if mode == "smoke":
        result = run_suite.remote(
            methods=method_list,
            num_ex=500,
            severities=[5],
        )
    elif mode == "full":
        result = run_suite.remote(
            methods=method_list,
            num_ex=num_ex,
            severities=[5, 4, 3, 2, 1],
        )
    else:
        raise ValueError("mode must be one of: smoke, full")

    print(result)


@app.local_entrypoint()
def shell_compatible(
    data_dir: str = REMOTE_DATA_DIR,
    num_ex: int = 10000,
    run_source: bool = False,
    run_norm: bool = False,
    run_tent: bool = False,
    run_tea: bool = False,
    run_hf_ws_tta: bool = True,
):
    """
    Entry point matching run_cifar10c_suite.sh semantics/order.

    By default it runs only hf_ws_tta (same as current shell script).
    """
    result = run_suite_shell_compatible.remote(
        data_dir=data_dir,
        run_source=run_source,
        run_norm=run_norm,
        run_tent=run_tent,
        run_tea=run_tea,
        run_hf_ws_tta=run_hf_ws_tta,
        num_ex=num_ex,
    )
    print(result)


def _run_sweep_from_manifest(manifest: str, run_tag: str) -> None:
    """
    Shared implementation for :sweep and :sev5_baseline_compare.
    Spawns one Modal GPU job per manifest row in parallel.
    """
    mf_path = Path(manifest)
    if not mf_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {mf_path}")

    payload = json.loads(mf_path.read_text(encoding="utf-8"))
    runs = payload.get("runs", [])
    if not runs:
        raise ValueError("Manifest has no runs.")

    print(f"Launching {len(runs)} runs in parallel on Modal GPUs...")
    futures = []
    for run in runs:
        futures.append(
            run_single_config.spawn(
                method=run["method"],
                cfg=run["cfg"],
                num_ex=int(run.get("num_ex", 10000)),
                severities=list(run.get("severities", [5, 4, 3, 2, 1])),
                extra_opts=list(run.get("extra_opts", [])),
                run_tag=run_tag,
            )
        )

    results = [f.get() for f in futures]
    print("\nCompleted runs:")
    for r in results:
        print(f"- {r['method']}: {r['log']}")

    summary = aggregate_sweep_logs.remote(run_tag=run_tag)
    print(summary)


@app.local_entrypoint()
def sweep(
    manifest: str = "paper_results/sweep_full_manifest.json",
    run_tag: str = "neurips_full_sweep",
):
    """
    Parallel multi-GPU sweep using a JSON manifest.

    Manifest format:
    {
      "runs": [
        {
          "method": "hf_ws_tta",
          "cfg": "cfgs/cifar10/hf_ws_tta.yaml",
          "num_ex": 10000,
          "severities": [5,4,3,2,1],
          "extra_opts": ["EBM.STEPS","20","EBM.SGLD_LR","0.01"]
        }
      ]
    }
    """
    _run_sweep_from_manifest(manifest, run_tag)


@app.local_entrypoint()
def sev5_baseline_compare(
    run_tag: str = "sev5_clean_compare",
    manifest: str = "paper_results/modal_sev5_baseline_compare.json",
):
    """
    Fast parallel phase: CIFAR-10 clean (if_adapt=False) + CIFAR-10-C at severity 5 only,
    for Source, Norm, TENT, TEA (energy), HF-WS-TTA. Five concurrent A10G jobs.

    After this finishes, run full severities (e.g. --mode full or sweep with [5,4,3,2,1]).
    """
    _run_sweep_from_manifest(manifest, run_tag)
