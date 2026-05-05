"""
orchestrator.py — Autonomous experiment runner for HF-WS-TTA.

Reads experiments.json, runs each pending experiment in priority order,
handles failures with auto-retry, and generates a final report.

Usage:
    # Run all experiments (detach with nohup)
    nohup python orchestrator.py > logs/master.log 2>&1 &

    # Check status without running
    python orchestrator.py --status

    # Reset a specific experiment to pending
    python orchestrator.py --reset E1_cifar10
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────

QUEUE_FILE   = "experiments.json"
MAX_ATTEMPTS = 3
LOG_DIR      = Path("logs")
RESULTS_DIR  = Path("results")

LOG_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_DIR / "master.log"),
    ],
)
log = logging.getLogger("orchestrator")


# ── Queue helpers ─────────────────────────────────────────────────────────────

def load_queue():
    with open(QUEUE_FILE) as f:
        return json.load(f)


def save_queue(queue):
    with open(QUEUE_FILE, "w") as f:
        json.dump(queue, f, indent=2)


def next_pending(queue):
    pending = [e for e in queue if e["status"] == "pending"]
    if not pending:
        return None
    return sorted(pending, key=lambda e: e["priority"])[0]


# ── Error autopatch ───────────────────────────────────────────────────────────

def autopatch(error_log: str, experiment: dict) -> str | None:
    """
    Attempt to diagnose and patch common errors.
    Returns a modified command string or None if no patch found.
    """
    cmd = experiment["command"]

    if "CUDA out of memory" in error_log or "OOM" in error_log:
        log.warning("  OOM detected — halving batch size")
        if "OPTIM.BATCH_SIZE" in cmd:
            import re
            cmd = re.sub(r"OPTIM\.BATCH_SIZE \d+",
                         lambda m: f"OPTIM.BATCH_SIZE {int(m.group().split()[-1])//2}",
                         cmd)
        else:
            cmd += " OPTIM.BATCH_SIZE 100"
        return cmd

    if "nan" in error_log.lower() and "loss" in error_log.lower():
        log.warning("  NaN loss detected — tightening perturbation budget")
        if "EBM.PERTUB_BUDGET" in cmd:
            import re
            cmd = re.sub(r"EBM\.PERTUB_BUDGET [\d.]+",
                         "EBM.PERTUB_BUDGET 0.25", cmd)
        else:
            cmd += " EBM.PERTUB_BUDGET 0.25"
        return cmd

    if "ModuleNotFoundError" in error_log and "pytorch_wavelets" in error_log:
        log.warning("  Missing pytorch_wavelets — installing now")
        subprocess.run([sys.executable, "-m", "pip", "install",
                        "pytorch_wavelets", "-q"], check=False)
        return cmd   # retry with same command

    if "FileNotFoundError" in error_log or "No such file" in error_log:
        log.warning("  Dataset path error — check DATA_DIR in config")
        # Cannot fix automatically; let it fail and flag for human
        return None

    return None   # no known fix


# ── Experiment runner ─────────────────────────────────────────────────────────

def run_experiment(experiment: dict) -> bool:
    """
    Run one experiment. Returns True on success, False on failure.
    Writes stdout/stderr to logs/{id}.txt.
    Updates result_csv with a completion marker on success.
    """
    exp_id  = experiment["id"]
    cmd     = experiment["command"]
    log_path = LOG_DIR / f"{exp_id}.txt"

    log.info(f"▶ Starting  [{exp_id}]  attempt {experiment['attempts']+1}/{MAX_ATTEMPTS}")
    log.info(f"  CMD: {cmd}")

    t0 = time.time()
    with open(log_path, "w") as lf:
        lf.write(f"# {exp_id}  started {datetime.now().isoformat()}\n")
        lf.write(f"# CMD: {cmd}\n\n")
        result = subprocess.run(
            cmd,
            shell=True,
            stdout=lf,
            stderr=subprocess.STDOUT,
            text=True,
        )

    elapsed = time.time() - t0

    with open(log_path) as lf:
        output = lf.read()

    if result.returncode == 0:
        log.info(f"  DONE  [{exp_id}]  {elapsed/60:.1f} min")
        _write_completion_marker(experiment, elapsed)
        return True
    else:
        log.error(f"  FAIL  [{exp_id}]  exit={result.returncode}  {elapsed/60:.1f} min")
        # attempt autopatch for next retry
        patched_cmd = autopatch(output, experiment)
        if patched_cmd and patched_cmd != cmd:
            experiment["command"] = patched_cmd
            log.info(f"  PATCHED command for next attempt")
        return False


def _write_completion_marker(experiment: dict, elapsed_s: float):
    """Write a minimal CSV marker so generate_report knows this exp finished."""
    csv_path = experiment.get("result_csv", "")
    if not csv_path or not csv_path.endswith(".csv"):
        return
    marker = Path(csv_path)
    if not marker.exists():
        # Main evaluation already wrote it; just note if missing
        log.warning(f"  Expected result CSV not found: {csv_path}")


# ── Status display ────────────────────────────────────────────────────────────

def print_status(queue):
    counts = {"pending": 0, "running": 0, "done": 0, "failed": 0}
    for e in queue:
        counts[e["status"]] = counts.get(e["status"], 0) + 1

    print(f"\n{'='*60}")
    print(f"  HF-WS-TTA Experiment Status — {datetime.now().strftime('%H:%M %d/%m/%y')}")
    print(f"{'='*60}")
    print(f"  Pending : {counts['pending']}")
    print(f"  Done    : {counts['done']}")
    print(f"  Failed  : {counts['failed']}")
    print(f"{'='*60}")
    for e in sorted(queue, key=lambda x: x["priority"]):
        icon = {"pending": "○", "done": "✓", "failed": "✗", "running": "▶"}.get(e["status"], "?")
        print(f"  {icon} [{e['status'][:4]:4s}]  {e['id']:<28}  att={e['attempts']}")
    print()


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true",
                        help="Print queue status and exit")
    parser.add_argument("--reset", type=str, default=None,
                        help="Reset experiment ID to pending")
    args = parser.parse_args()

    queue = load_queue()

    if args.status:
        print_status(queue)
        return

    if args.reset:
        for e in queue:
            if e["id"] == args.reset:
                e["status"]   = "pending"
                e["attempts"] = 0
                log.info(f"Reset {args.reset} to pending")
        save_queue(queue)
        return

    # ── Main experiment loop ──────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("  HF-WS-TTA autonomous experiment runner starting")
    log.info(f"  Queue file : {QUEUE_FILE}")
    log.info(f"  Max retries: {MAX_ATTEMPTS}")
    log.info("=" * 60)

    total_done = 0
    t_total_start = time.time()

    while True:
        queue = load_queue()
        exp = next_pending(queue)

        if exp is None:
            log.info("All experiments complete (or exhausted retries).")
            break

        # mark as running
        exp["status"]   = "running"
        exp["attempts"] += 1
        save_queue(queue)

        success = run_experiment(exp)

        # update status
        queue = load_queue()
        for e in queue:
            if e["id"] == exp["id"]:
                if success:
                    e["status"] = "done"
                    total_done += 1
                elif e["attempts"] >= MAX_ATTEMPTS:
                    e["status"] = "failed"
                    log.error(f"  GIVING UP on [{exp['id']}] after {MAX_ATTEMPTS} attempts")
                else:
                    e["status"] = "pending"   # will retry
                break
        save_queue(queue)

        # brief pause between experiments
        if not success:
            log.info("  Waiting 30 s before next attempt ...")
            time.sleep(30)
        else:
            time.sleep(5)

    # ── Final summary ──────────────────────────────────────────────────────────
    elapsed_total = (time.time() - t_total_start) / 3600
    queue = load_queue()
    n_done   = sum(1 for e in queue if e["status"] == "done")
    n_failed = sum(1 for e in queue if e["status"] == "failed")

    log.info("=" * 60)
    log.info(f"  Done    : {n_done}")
    log.info(f"  Failed  : {n_failed}")
    log.info(f"  Elapsed : {elapsed_total:.2f} h")
    log.info("=" * 60)

    if n_failed == 0:
        log.info("Generating final report ...")
        subprocess.run([sys.executable, "generate_report.py"], check=False)
    else:
        log.warning(f"{n_failed} experiments failed. Fix and re-run with --reset <id>.")

    print_status(queue)


if __name__ == "__main__":
    main()
