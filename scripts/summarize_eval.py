"""Success rates, failure types and before/after comparison of evaluations, as Markdown tables for the report.

Runs in the general environment. Each run is a folder written by ``scripts/run_eval.py``, or a rollout log:

    uv run python scripts/summarize_eval.py outputs/eval/act_v1_30k outputs/eval/act_v2_30k --out outputs/eval/v1_v2.md

With several runs, each one is also compared with the first, episode by episode. That is valid because rollout gives
episode k the same start (positions, light, task text) for the same eval file and seed; this is checked first.

A run that ``meta.json`` does not mark as complete is shown as INCOMPLETE: its success rate is not a result.

Failure types are labelled by hand, because the rollout log has no cause: every failed episode simply ran out of
time. Create the sheet once, fill in the ``label`` and ``object`` columns while watching the episodes, and run the
summary again. ``docs/failure_labels.md`` says how to choose them:

    uv run python scripts/summarize_eval.py outputs/eval/act_v1_30k --init-labels

``object`` is the object it went wrong with (``fork``, ``knife`` or ``both``). ``video`` is the episode's recording, if the
run was made with ``run_eval.py --record``. Sheets without these two columns can still be read.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from data_verification.rollout_log import RolloutLog, RolloutLogError, RolloutRun, read_rollout_log

LABELS = {
    "not_grasped": "Never grasped the object",
    "dropped": "Grasped, then dropped",
    "misplaced": "Released at the wrong place",
    "gripper_not_opened": "Reached the goal, gripper did not open",
    "timeout": "Still progressing when time ran out",
    "other": "Other (see note)",
}
LABEL_FILE = "failures.csv"
BOTH = "both"
# Starts of the same episode are equal up to simulator noise.
POSITION_TOLERANCE_M = 1e-3
LIGHT_TOLERANCE = 1.0  # intensity units and kelvin


class SummaryError(ValueError):
    """The runs or their labels cannot be summarized."""


@dataclass
class Run:
    name: str
    log: RolloutLog
    labels: dict[int, str] = field(default_factory=dict)
    """Episode -> failure label; only for labelled failures."""
    objects: dict[int, str] = field(default_factory=dict)
    """Episode -> the object it went wrong with, or ``both``; only for labelled failures where it was filled in."""
    complete: bool | None = None
    """Whether every planned episode finished; None if there is no meta.json to tell."""
    planned: int | None = None

    @property
    def failed(self) -> list[RolloutRun]:
        return [r for r in self.log.finished_runs if not r.succeeded]


def load_run(path: Path) -> Run:
    log_path = path / "rollout.jsonl" if path.is_dir() else path
    log = read_rollout_log(log_path)
    if not log.finished:
        raise SummaryError(f"{log_path}: no finished episode")
    run = Run(path.name if path.is_dir() else path.stem, log)
    if path.is_dir() and (path / "meta.json").is_file():
        try:
            meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SummaryError(f"{path / 'meta.json'}: not valid JSON: {exc}") from None
        run.complete, run.planned = meta.get("complete") is True, meta.get("rounds")
    if path.is_dir() and (path / LABEL_FILE).is_file():
        run.labels, run.objects = read_labels(path / LABEL_FILE, run.failed)
    return run


def object_choices(run: RolloutRun) -> list[str]:
    names = list(run.object_positions)
    return [*names, BOTH] if len(names) > 1 else names


def read_labels(path: Path, failed: list[RolloutRun]) -> tuple[dict[int, str], dict[int, str]]:
    """(episode -> label, episode -> object) of the rows with a label."""
    choices = {run.index: object_choices(run) for run in failed}
    labels, objects = {}, {}
    with path.open(newline="", encoding="utf-8-sig") as file:  # Excel adds a BOM
        for row in csv.DictReader(file):
            label = (row.get("label") or "").strip()
            if not label:
                continue
            episode = int(row["episode"])
            if label not in LABELS:
                raise SummaryError(f"{path}: episode {episode}: unknown label '{label}' (use {', '.join(LABELS)})")
            if episode not in choices:
                raise SummaryError(f"{path}: episode {episode} is labelled, but it did not fail in the log")
            labels[episode] = label
            if name := (row.get("object") or "").strip():
                if name not in choices[episode]:
                    raise SummaryError(f"{path}: episode {episode}: unknown object '{name}' (use {', '.join(choices[episode])})")
                objects[episode] = name
    return labels, objects


def init_labels(path: Path) -> Path:
    if not path.is_dir():
        raise SummaryError(f"{path}: --init-labels needs the run's folder")
    target = path / LABEL_FILE
    if target.exists():
        raise SummaryError(f"{target} already exists; it is not overwritten")
    with target.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["episode", "video", "label", "object", "note", "start_positions"])
        for run in load_run(path).failed:
            video = f"videos/episode_{run.index:03d}_{run.status}.mp4"  # as named by scripts/record_rollout.py
            starts = "; ".join(f"{name} ({p[0]:.3f}, {p[1]:.3f})" for name, p in run.object_positions.items())
            writer.writerow([run.index, video if (path / video).is_file() else "", "", "", "", starts])
    return target


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval of a success rate; unlike p +- z*se it stays in [0, 1] and works at 0% and 100%."""
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_p(fixed: int, broken: int) -> float:
    """Exact two-sided McNemar test: could the episodes that changed outcome be a coin flip?"""
    n = fixed + broken
    tail = sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


def pairing_problem(a: Run, b: Run) -> str | None:
    """Why the episodes of two runs are not the same trials, or None."""
    for key in ("eval_sha256", "seed", "episode_length_s"):
        if a.log.header.get(key) != b.log.header.get(key):
            return f"different {key} ({a.log.header.get(key)} and {b.log.header.get(key)})"
    b_runs = {r.index: r for r in b.log.finished_runs}
    if {r.index for r in a.log.finished_runs} != set(b_runs):
        return "different finished episodes"
    for x in a.log.finished_runs:
        y = b_runs[x.index]
        same = (
            _close(x.object_positions, y.object_positions, POSITION_TOLERANCE_M)
            and _close(x.lighting, y.lighting, LIGHT_TOLERANCE)
            and x.instruction == y.instruction
        )
        if not same:
            return f"episode {x.index} starts differently"
    return None


def _close(a: dict[str, tuple], b: dict[str, tuple], tolerance: float) -> bool:
    return a.keys() == b.keys() and all(abs(u - v) <= tolerance for k in a for u, v in zip(a[k], b[k]))


def table(header: list[str], rows: list[list[object]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]


def failures_by_object(runs: list[Run]) -> list[str]:
    counts = [Counter((label, run.objects.get(episode, "")) for episode, label in run.labels.items()) for run in runs]
    names = [*dict.fromkeys(name for run in runs for r in run.failed for name in object_choices(r) if name != BOTH), BOTH, ""]
    rows = [
        [text, name or "not given", *(c[label, name] for c in counts)]
        for label, text in LABELS.items() for name in names if any(c[label, name] for c in counts)
    ]
    return table(["Failure type", "Object", *(run.name for run in runs)], rows)


def summarize(runs: list[Run]) -> str:
    lines = ["## Success rate", ""]
    rows = []
    for run in runs:
        low, high = wilson(run.log.successes, run.log.finished)
        rows.append([
            run.name + (" (INCOMPLETE)" if run.complete is False else ""), run.log.header.get("seed"), f"{run.log.successes}/{run.log.finished}",
            f"{run.log.successes / run.log.finished:.0%}", f"{low:.0%} to {high:.0%}",
        ])
    lines += table(["Run", "Seed", "Successes", "Success rate", "95% CI (Wilson)"], rows)
    for run in runs:
        if run.complete is False:
            lines.append(
                f"\n**{run.name} is INCOMPLETE: only {run.log.finished} of {run.planned} episodes finished."
                " Do not report it as a result.**"
            )
        elif run.complete is None:
            lines.append(f"\n{run.name}: no meta.json, so it is unknown whether every planned episode finished.")
    lines += [f"\n{run.name}: {run.log.aborted} aborted episode(s) left out." for run in runs if run.log.aborted]

    lines += ["", "## Failure types", ""]
    counts = [Counter(run.labels.get(r.index, "") for r in run.failed) for run in runs]
    rows = [[text, *(c[label] for c in counts)] for label, text in LABELS.items() if any(c[label] for c in counts)]
    if any(c[""] for c in counts):
        rows.append(["Not labelled yet", *(c[""] for c in counts)])
    rows.append(["**All failures**", *(len(run.failed) for run in runs)])
    lines += table(["Failure type", *(run.name for run in runs)], rows)
    if any(run.objects for run in runs):
        lines += ["", "## Failure types by object", "", *failures_by_object(runs)]

    for run in runs[1:]:
        base = runs[0]
        lines += ["", f"## {base.name} compared with {run.name}, same episodes", ""]
        if problem := pairing_problem(base, run):
            lines.append(f"Not comparable episode by episode: {problem}. Compare only the success rates above.")
            continue
        before = {r.index: r.succeeded for r in base.log.finished_runs}
        after = {r.index: r.succeeded for r in run.log.finished_runs}
        fixed = [i for i in before if after[i] and not before[i]]
        broken = [i for i in before if before[i] and not after[i]]
        both = sum(before[i] and after[i] for i in before)
        lines += table(
            ["Outcome", "Episodes", "Episode numbers"],
            [
                ["Succeeded in both", both, ""],
                [f"Fixed: failed in {base.name}, succeeded in {run.name}", len(fixed), ", ".join(map(str, fixed))],
                [f"Broken: succeeded in {base.name}, failed in {run.name}", len(broken), ", ".join(map(str, broken))],
                ["Failed in both", len(before) - both - len(fixed) - len(broken), ""],
            ],
        )
        lines += ["", f"Exact McNemar test: p = {mcnemar_p(len(fixed), len(broken)):.3f}."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize evaluations as Markdown tables.")
    parser.add_argument("runs", nargs="+", type=Path, help="outputs/eval/<name> folders or rollout logs; the first is the baseline.")
    parser.add_argument("--init-labels", action="store_true", help=f"Write an empty {LABEL_FILE} of the failed episodes into each folder.")
    parser.add_argument("--out", type=Path, help="Also write the summary to this file.")
    args = parser.parse_args(argv)
    try:
        if args.init_labels:
            for path in args.runs:
                print(f"Wrote {init_labels(path)}. Labels: {', '.join(LABELS)}. How to choose: docs/failure_labels.md")
            return 0
        text = summarize([load_run(path) for path in args.runs])
    except (SummaryError, RolloutLogError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
