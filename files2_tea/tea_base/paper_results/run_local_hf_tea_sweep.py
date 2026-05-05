#!/usr/bin/env python3
"""
Run local (non-Modal) CIFAR-10-C sweeps on one or more GPUs.

Workflow:
1) Run baselines (source/norm/tent/tea) once.
2) Run HF-WS-TTA hyperparameter grid.
3) Parse logs to CSV/JSON.
4) Emit top-k summary vs TEA baseline by mean accuracy.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPACE = Path(__file__).resolve().parent / "local_hf_sweep_space.json"
DEFAULT_OUT_ROOT = Path(__file__).resolve().parent / "local_runs"


CFG_BY_METHOD = {
    "source": "cfgs/cifar10/source.yaml",
    "norm": "cfgs/cifar10/norm.yaml",
    "tent": "cfgs/cifar10/tent.yaml",
    "tea": "cfgs/cifar10/energy.yaml",
    "hf_ws_tta": "cfgs/cifar10/hf_ws_tta.yaml",
}


@dataclass
class Job:
    name: str
    method: str
    opts: list[str]
    log_path: Path


def _kv_opts(pairs: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for k, v in pairs.items():
        out += [k, str(v)]
    return out


def _build_hf_jobs(
    space: dict[str, Any],
    run_tag: str,
    logs_dir: Path,
    data_dir: str,
    num_ex: int,
    severity_expr: str,
) -> list[Job]:
    hf_grid: dict[str, list[Any]] = space["hf_grid"]
    hf_fixed: dict[str, Any] = space.get("hf_fixed", {})
    keys = list(hf_grid.keys())
    combos = list(itertools.product(*(hf_grid[k] for k in keys)))

    jobs: list[Job] = []
    for idx, combo in enumerate(combos, start=1):
        run_opts = dict(zip(keys, combo))
        run_opts.update(hf_fixed)
        token = "__".join(f"{k.split('.')[-1]}={run_opts[k]}" for k in keys)
        token = token.replace("/", "_").replace(" ", "")
        name = f"hf_{idx:04d}_{token}"
        log_path = logs_dir / f"{name}_{run_tag}.log"

        opts = [
            "DATA_DIR",
            data_dir,
            "CORRUPTION.NUM_EX",
            str(num_ex),
            "CORRUPTION.SEVERITY",
            severity_expr,
        ] + _kv_opts(run_opts)

        jobs.append(Job(name=name, method="hf_ws_tta", opts=opts, log_path=log_path))
    return jobs


def _build_baseline_jobs(
    run_tag: str,
    logs_dir: Path,
    data_dir: str,
    num_ex: int,
    severity_expr: str,
    include_methods: list[str],
) -> list[Job]:
    jobs: list[Job] = []
    for m in include_methods:
        if m not in CFG_BY_METHOD:
            raise ValueError(f"Unknown baseline method: {m}")
        log_path = logs_dir / f"{m}_{run_tag}.log"
        opts = [
            "DATA_DIR",
            data_dir,
            "CORRUPTION.NUM_EX",
            str(num_ex),
            "CORRUPTION.SEVERITY",
            severity_expr,
        ]
        jobs.append(Job(name=m, method=m, opts=opts, log_path=log_path))
    return jobs


def _run_one(job: Job, gpu_id: str) -> int:
    cfg = CFG_BY_METHOD[job.method]
    cmd = ["python3", "main.py", "--cfg", cfg] + job.opts
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    with job.log_path.open("w", encoding="utf-8") as f:
        f.write(f"# job={job.name}\n")
        f.write(f"# method={job.method}\n")
        f.write(f"# gpu={gpu_id}\n")
        f.write("$ " + " ".join(cmd) + "\n\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, text=True)
    return proc.returncode


def _run_parallel(jobs: list[Job], gpus: list[str]) -> list[tuple[Job, int]]:
    if not gpus:
        raise ValueError("At least one GPU id is required.")

    pending = list(jobs)
    running: list[tuple[subprocess.Popen[str], Job, str]] = []
    done: list[tuple[Job, int]] = []

    while pending or running:
        while pending and len(running) < len(gpus):
            used = {gpu for _, _, gpu in running}
            free = next(g for g in gpus if g not in used)
            job = pending.pop(0)

            cfg = CFG_BY_METHOD[job.method]
            cmd = ["python3", "main.py", "--cfg", cfg] + job.opts
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(free)
            job.log_path.parent.mkdir(parents=True, exist_ok=True)
            logf = job.log_path.open("w", encoding="utf-8")
            logf.write(f"# job={job.name}\n# method={job.method}\n# gpu={free}\n")
            logf.write("$ " + " ".join(cmd) + "\n\n")
            logf.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                text=True,
            )
            running.append((proc, job, free))

        next_running: list[tuple[subprocess.Popen[str], Job, str]] = []
        for proc, job, gpu in running:
            rc = proc.poll()
            if rc is None:
                next_running.append((proc, job, gpu))
            else:
                done.append((job, rc))
        running = next_running
        if running:
            # lightweight wait to avoid busy loop
            subprocess.run(["sleep", "2"], check=False)

    return done


def _parse_results(logs_dir: Path, out_csv: Path, out_json: Path) -> None:
    cmd = [
        "python3",
        str(Path("paper_results") / "parse_logs.py"),
        str(logs_dir),
        "--out-csv",
        str(out_csv),
        "--out-json",
        str(out_json),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)


def _summarize_vs_tea(parsed_json: Path, out_txt: Path, top_k: int = 10) -> None:
    rows = json.loads(parsed_json.read_text(encoding="utf-8"))
    if not rows:
        out_txt.write_text("No rows parsed.\n", encoding="utf-8")
        return

    tea_rows = [r for r in rows if r["method"] == "tea"]
    if not tea_rows:
        out_txt.write_text("No TEA row found; cannot compute delta.\n", encoding="utf-8")
        return
    tea_best = max(tea_rows, key=lambda r: float(r["mean_accuracy_pct"]))
    tea_acc = float(tea_best["mean_accuracy_pct"])

    hf_rows = [r for r in rows if r["method"].startswith("hf_") or r["method"] == "hf_ws_tta"]
    hf_sorted = sorted(hf_rows, key=lambda r: float(r["mean_accuracy_pct"]), reverse=True)

    lines = [
        f"TEA best mean_accuracy_pct: {tea_acc:.3f}",
        "Target: HF >= TEA + 3.000",
        "",
        "Top HF runs:",
    ]
    for r in hf_sorted[:top_k]:
        acc = float(r["mean_accuracy_pct"])
        delta = acc - tea_acc
        hit = "YES" if delta >= 3.0 else "NO"
        lines.append(
            f"- {r['method']}: acc={acc:.3f}, delta_vs_tea={delta:+.3f}, target_met={hit}, log={r['log']}"
        )
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Path to CIFAR-10/CIFAR-10-C root.")
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU ids, e.g. 0 or 0,1.")
    ap.add_argument("--num-ex", type=int, default=10000)
    ap.add_argument("--severities", default="[5,4,3,2,1]", help='YACS list string, e.g. "[5]" or "[5,4,3,2,1]".')
    ap.add_argument("--space-json", type=Path, default=DEFAULT_SPACE)
    ap.add_argument("--run-tag", default=datetime.now().strftime("local_%y%m%d-%H%M%S"))
    ap.add_argument("--max-hf-runs", type=int, default=0, help="0 = all combos; otherwise truncate.")
    ap.add_argument(
        "--baseline-methods",
        default="source,norm,tent,tea",
        help="Comma-separated baselines to run before HF.",
    )
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    baseline_methods = [m.strip() for m in args.baseline_methods.split(",") if m.strip()]
    space = json.loads(args.space_json.read_text(encoding="utf-8"))

    out_root = DEFAULT_OUT_ROOT / args.run_tag
    logs_dir = out_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    baseline_jobs = _build_baseline_jobs(
        run_tag=args.run_tag,
        logs_dir=logs_dir,
        data_dir=args.data_dir,
        num_ex=args.num_ex,
        severity_expr=args.severities,
        include_methods=baseline_methods,
    )
    hf_jobs = _build_hf_jobs(
        space=space,
        run_tag=args.run_tag,
        logs_dir=logs_dir,
        data_dir=args.data_dir,
        num_ex=args.num_ex,
        severity_expr=args.severities,
    )

    if args.max_hf_runs > 0:
        hf_jobs = hf_jobs[: args.max_hf_runs]

    print(f"Run tag: {args.run_tag}")
    print(f"Output dir: {out_root}")
    print(f"Baselines: {len(baseline_jobs)} jobs | HF sweep: {len(hf_jobs)} jobs")
    print(f"GPUs: {gpus}")

    baseline_results = _run_parallel(baseline_jobs, gpus)
    bad = [(j.name, rc) for j, rc in baseline_results if rc != 0]
    if bad:
        print("Baseline failures:")
        for name, rc in bad:
            print(f"  - {name}: exit={rc}")
        sys.exit(2)

    hf_results = _run_parallel(hf_jobs, gpus)
    hf_bad = [(j.name, rc) for j, rc in hf_results if rc != 0]
    if hf_bad:
        print("HF failures (continuing with parsed successful logs):")
        for name, rc in hf_bad:
            print(f"  - {name}: exit={rc}")

    parsed_csv = out_root / "results.csv"
    parsed_json = out_root / "results.json"
    _parse_results(logs_dir=logs_dir, out_csv=parsed_csv, out_json=parsed_json)

    summary_txt = out_root / "hf_vs_tea_summary.txt"
    _summarize_vs_tea(parsed_json=parsed_json, out_txt=summary_txt, top_k=15)

    print(f"Parsed results: {parsed_csv}")
    print(f"Summary: {summary_txt}")
    print("Done.")


if __name__ == "__main__":
    main()
