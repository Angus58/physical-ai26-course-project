"""Evaluate one checkpoint with the group's fixed settings and keep everything under one name.

Wraps ``scripts/rollout.py`` so that every checkpoint is scored the same way (seed 42, 50 episodes, one
environment, the task's own eval file and episode length). Run it in the simulator shell (``make launch-sim``),
from the repository root, inside tmux:

    python scripts/run_eval.py act_v1_30k --task cup_stacking \
        --checkpoint outputs/train/act_v1/checkpoints/030000/pretrained_model

Smoke test: add ``--rounds 5``. Action-horizon experiment: add ``--horizon 20``. Print the command only: ``--dry-run``.

Written to ``outputs/eval/<name>/``:

* ``rollout.jsonl``: the per-episode log, for ``scripts/store.py compare --rollout-log`` and ``scripts/summarize_eval.py``;
* ``console.log``: everything rollout printed;
* ``meta.json``: what is needed to repeat the run (git commit, checkpoint hash, GPU, driver, command).

Only the standard library is used, because the simulator environment does not have the verification packages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLLOUT = ROOT / "scripts" / "rollout.py"
EVAL_DIR = ROOT / "outputs" / "eval"
TASKS = ("cup_stacking", "cutlery_arrangement", "toy_blocks_collection")
SEED = 42
ROUNDS = 50
LOG_LINE = re.compile(r"\[rollout\] per-episode log: (.+\.jsonl)\s*$")


class EvalError(RuntimeError):
    """The evaluation cannot start, or did not finish."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one checkpoint with the group's fixed settings.")
    parser.add_argument("name", help="Name of this evaluation, for example act_v1_30k.")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--checkpoint", required=True, type=Path, help="The checkpoint's pretrained_model folder.")
    parser.add_argument("--policy", default="act", help="The --policy.type used in training (default: act).")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index as shown by nvidia-smi (default: 0).")
    parser.add_argument("--rounds", type=int, default=ROUNDS, help=f"Episodes (default: {ROUNDS}, the graded number).")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Seed (default: {SEED}; keep it to compare checkpoints).")
    parser.add_argument("--horizon", type=int, default=None, help="Actions executed per inference (default: the checkpoint's).")
    parser.add_argument("--gui", action="store_true", help="Open the Isaac Sim window, to watch episodes.")
    parser.add_argument("--dry-run", action="store_true", help="Check the inputs and print the command without running it.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.name) or args.name.startswith("."):
        parser.error("name may only contain letters, digits, '.', '_' and '-'")
    if args.rounds <= 0:
        parser.error("--rounds must be positive")
    return args


def check_checkpoint(path: Path, policy: str) -> None:
    for name in ("config.json", "model.safetensors"):
        if not (path / name).is_file():
            raise EvalError(f"{path} has no {name}: pass the checkpoint's pretrained_model folder.")
    trained = json.loads((path / "config.json").read_text(encoding="utf-8")).get("type")
    if trained != policy:
        raise EvalError(f"The checkpoint is a '{trained}' policy, not '{policy}': pass --policy {trained}.")


def query_gpus() -> list[dict[str, str]]:
    fields = ("index", "name", "driver_version", "memory.used", "memory.total")
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader"],
            check=True, capture_output=True, text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise EvalError(f"nvidia-smi failed: {exc}") from None
    return [dict(zip(fields, (v.strip() for v in line.split(",")))) for line in out.splitlines() if line.strip()]


def pick_gpu(gpus: list[dict[str, str]], index: int) -> dict[str, str]:
    for gpu in gpus:
        if gpu["index"] == str(index):
            return gpu
    raise EvalError(f"There is no GPU {index} on this machine (found: {', '.join(g['index'] for g in gpus)}). Pass --gpu.")


def build_command(args: argparse.Namespace) -> list[str]:
    # The GPU is chosen with --device=cuda:N, not CUDA_VISIBLE_DEVICES: Isaac Lab's AppLauncher also takes the
    # rendering GPU from this number, so "--device=cuda" always asks the renderer for GPU 0, whichever GPU CUDA uses.
    command = [
        sys.executable, str(ROLLOUT),
        f"--task=eval/{args.task}_eval.py",
        f"--policy_type=lerobot-{args.policy}",
        f"--policy_checkpoint_path={args.checkpoint}",
        f"--device=cuda:{args.gpu}",
        "--enable_cameras",
        f"--eval_rounds={args.rounds}",
        f"--seed={args.seed}",
        "--num_envs=1",
    ]
    if args.horizon is not None:
        command.append(f"--policy_action_horizon={args.horizon}")
    if not args.gui:
        command.append("--headless")
    return command


def child_env() -> dict[str, str]:
    env = dict(os.environ, PYTHONUNBUFFERED="1", CUDA_DEVICE_ORDER="PCI_BUS_ID")  # same GPU order as nvidia-smi
    env.pop("CUDA_VISIBLE_DEVICES", None)  # it would renumber the GPUs under --device=cuda:N
    return env


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str | None:
    result = subprocess.run(["git", "-C", str(ROOT), *args], check=False, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def finished_episodes(log: Path) -> tuple[int, int]:
    """(finished, succeeded) episodes in a rollout log; aborted ones do not count."""
    statuses = [r.get("status") for r in map(json.loads, log.read_text(encoding="utf-8").splitlines()) if r.get("type") == "episode"]
    return sum(s in ("succeeded", "failed") for s in statuses), statuses.count("succeeded")


def run(command: list[str], console: Path) -> tuple[int, Path | None]:
    """Run rollout, copy its output to the terminal and ``console``; return the exit code and the log it named."""
    log = None
    with console.open("w", encoding="utf-8") as file:
        process = subprocess.Popen(
            command, cwd=ROOT, env=child_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        while True:
            try:
                line = process.stdout.readline()
            except KeyboardInterrupt:  # Ctrl+C reaches rollout too; keep reading, or it blocks on a full pipe.
                print("\n[run_eval] interrupted, saving the finished episodes...", flush=True)
                continue
            if not line:
                break
            sys.stdout.write(line)
            file.write(line)
            if match := LOG_LINE.search(line):
                log = ROOT / match.group(1)
        return process.wait(), log


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        check_checkpoint(args.checkpoint, args.policy)
        args.checkpoint = args.checkpoint.resolve()
        command = build_command(args)
        out = EVAL_DIR / args.name
        if out.exists():
            raise EvalError(f"{out} already exists: choose another name, so no earlier result is lost.")
        gpu = pick_gpu(query_gpus(), args.gpu)
        print(f"[run_eval] GPU {args.gpu}: {gpu['name']}, {gpu['memory.used']} of {gpu['memory.total']} in use")
        print(f"[run_eval] {shlex.join(command)}", flush=True)
        if args.dry_run:
            return 0

        out.mkdir(parents=True)
        meta = {
            "name": args.name, "task": args.task, "policy": args.policy, "seed": args.seed, "rounds": args.rounds,
            "horizon": args.horizon, "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256(args.checkpoint / "model.safetensors"),
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "gpu": gpu["name"], "driver": gpu["driver_version"], "command": command,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        exit_code, log = run(command, out / "console.log")
        finished = succeeded = 0
        if log is not None and log.is_file():
            shutil.copyfile(log, out / "rollout.jsonl")
            finished, succeeded = finished_episodes(out / "rollout.jsonl")
        meta |= {
            "ended": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "exit_code": exit_code, "source_log": str(log) if log else None,
            "finished": finished, "succeeded": succeeded, "complete": finished == args.rounds,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if not meta["complete"]:
            raise EvalError(
                f"Only {finished} of {args.rounds} episodes finished (rollout exit code {exit_code}); do not report this"
                f" run as a result. See {out / 'console.log'}."
            )
    except EvalError as exc:
        print(f"[run_eval] ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"[run_eval] {args.name}: {succeeded}/{finished} succeeded ({succeeded / finished:.0%}). Saved in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
