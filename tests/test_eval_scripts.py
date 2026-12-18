"""run_eval.py and summarize_eval.py on a stand-in rollout and synthetic logs (no simulator)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_eval
import summarize_eval

GPUS = [
    {"index": str(i), "name": "Test GPU", "uuid": f"GPU-test-{i}", "driver_version": "1.0", "memory.used": "0 MiB", "memory.total": "1 MiB"}
    for i in (0, 1)
]
# Writes a log like scripts/rollout.py: --eval_rounds episodes, or FAKE_EPISODES if it stops early.
FAKE_ROLLOUT = """
import glob, json, os, sys
print("meta at start:", [json.load(open(p))["complete"] for p in glob.glob("outputs/eval/*/meta.json")])
rounds = int(next(a.split("=")[1] for a in sys.argv if a.startswith("--eval_rounds=")))
os.makedirs("outputs/rollout", exist_ok=True)
path = "outputs/rollout/20261217-000000.jsonl"
print("[rollout] per-episode log: " + path)
with open(path, "w") as f:
    f.write(json.dumps({"type": "header", "version": 1}) + "\\n")
    for i in range(int(os.environ.get("FAKE_EPISODES", rounds))):
        f.write(json.dumps({"type": "episode", "episode": i, "status": "succeeded" if i % 2 else "failed", "factors": {}}) + "\\n")
print("env:", os.environ.get("CUDA_VISIBLE_DEVICES"))
"""


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "rollout.py").write_text(FAKE_ROLLOUT)
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    monkeypatch.setattr(run_eval, "ROLLOUT", tmp_path / "rollout.py")
    monkeypatch.setattr(run_eval, "EVAL_DIR", tmp_path / "outputs" / "eval")
    monkeypatch.setattr(run_eval, "query_gpus", lambda: GPUS)
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"type": "act"}')
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    return tmp_path


def evaluate(repo: Path, name: str, *extra: str) -> int:
    return run_eval.main([name, "--task", "cup_stacking", "--checkpoint", str(repo / "ckpt"), *extra])


def write_log(path: Path, outcomes: str, seed: int = 42, shift: float = 0.0) -> Path:
    """outcomes: one character per episode, S(ucceeded), F(ailed) or A(borted)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    status = {"S": "succeeded", "F": "failed", "A": "aborted"}
    records = [{"type": "header", "version": 1, "eval_sha256": "0" * 64, "seed": seed, "episode_length_s": 20}]
    for i, outcome in enumerate(outcomes):
        factors = {"object_position": {"blue_cup": [8.9 + i / 100 + shift, 6.5, 1.0]}, "lighting": {"rect_light": [5000.0, 4000.0]}}
        records.append({"type": "episode", "episode": i, "status": status[outcome], "factors": factors, "instruction": "stack"})
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


# ---- run_eval -----------------------------------------------------------------


def test_defaults_are_the_graded_settings(repo: Path) -> None:
    args = run_eval.parse_args(["a", "--task", "cup_stacking", "--checkpoint", "c"])
    command = run_eval.build_command(args)
    for flag in ("--seed=42", "--eval_rounds=50", "--num_envs=1", "--device=cuda:0", "--policy_type=lerobot-act", "--headless", "--enable_cameras"):
        assert flag in command
    assert not any(c.startswith("--policy_action_horizon") for c in command)


def test_run_is_filed_with_its_log_and_metadata(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert evaluate(repo, "act_v1", "--rounds", "4", "--gpu", "1") == 0
    out = repo / "outputs" / "eval" / "act_v1"
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["finished"], meta["succeeded"], meta["complete"]) == (4, 2, True)
    assert "--device=cuda:1" in meta["command"]
    assert len(meta["checkpoint_sha256"]) == 64 and meta["gpu"] == "Test GPU"
    assert meta["gpu_uuid"] == "GPU-test-1", "the UUID tells apart two cards of the same model"
    assert len((out / "rollout.jsonl").read_text().splitlines()) == 5
    assert "env: None" in (out / "console.log").read_text(), "CUDA_VISIBLE_DEVICES would renumber --device=cuda:N"


def test_an_earlier_result_is_never_overwritten(repo: Path, capsys: pytest.CaptureFixture) -> None:
    assert evaluate(repo, "act_v1", "--rounds", "2") == 0
    before = (repo / "outputs" / "eval" / "act_v1" / "meta.json").read_text()
    assert evaluate(repo, "act_v1", "--rounds", "2") == 1
    assert "already exists" in capsys.readouterr().err
    assert (repo / "outputs" / "eval" / "act_v1" / "meta.json").read_text() == before


def test_an_incomplete_run_fails_but_keeps_its_episodes(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_EPISODES", "3")
    assert evaluate(repo, "act_v1", "--rounds", "5") == 1
    meta = json.loads((repo / "outputs" / "eval" / "act_v1" / "meta.json").read_text())
    assert (meta["finished"], meta["complete"]) == (3, False)


def test_metadata_is_there_before_rollout_starts(repo: Path) -> None:
    assert evaluate(repo, "act_v1", "--rounds", "2") == 0
    console = (repo / "outputs" / "eval" / "act_v1" / "console.log").read_text()
    assert "meta at start: [False]" in console, "a killed run must leave a meta.json that says it is incomplete"


def test_a_crash_after_the_log_is_named_still_saves_the_episodes(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(command: list[str], out: Path, meta: dict) -> None:
        meta["source_log"] = str(write_log(repo / "outputs" / "rollout" / "x.jsonl", "SF"))
        raise KeyboardInterrupt

    monkeypatch.setattr(run_eval, "run", crash)
    with pytest.raises(KeyboardInterrupt):
        evaluate(repo, "act_v1", "--rounds", "5")
    out = repo / "outputs" / "eval" / "act_v1"
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["finished"], meta["succeeded"], meta["complete"]) == (2, 1, False)
    assert (out / "rollout.jsonl").is_file() and meta["ended"]


def test_ctrl_c_while_rollout_shuts_down_keeps_the_result(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Interrupted(subprocess.Popen):
        interrupted = False

        def wait(self, timeout: float | None = None) -> int:
            if str(run_eval.ROLLOUT) in self.args and not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt
            return super().wait(timeout)

    monkeypatch.setattr(subprocess, "Popen", Interrupted)
    assert evaluate(repo, "act_v1", "--rounds", "4") == 0
    meta = json.loads((repo / "outputs" / "eval" / "act_v1" / "meta.json").read_text())
    assert (meta["finished"], meta["complete"]) == (4, True) and meta["exit_code"] is not None


def test_unknown_git_state_is_not_recorded_as_clean(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setenv("GIT_DIR", str(repo / "missing"))  # git runs, but fails
    assert run_eval.git_state() == {"git_commit": None, "git_dirty": None}
    monkeypatch.setattr(subprocess, "run", no_git)  # git is not installed
    assert run_eval.git_state() == {"git_commit": None, "git_dirty": None}


@pytest.mark.parametrize(("changes", "dirty"), [("", False), (" M scripts/rollout.py", True)])
def test_known_git_state(monkeypatch: pytest.MonkeyPatch, changes: str, dirty: bool) -> None:
    monkeypatch.setattr(run_eval, "git", lambda *args: changes if args[0] == "status" else "abc123")
    assert run_eval.git_state() == {"git_commit": "abc123", "git_dirty": dirty}


def test_gpus_are_read_with_their_uuid(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def nvidia_smi(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(command)
        out = "0, NVIDIA GeForce RTX 3090, GPU-aaaa-1111, 550.144.03, 2578 MiB, 24576 MiB\n"
        return subprocess.CompletedProcess(command, 0, stdout=out)

    monkeypatch.setattr(subprocess, "run", nvidia_smi)
    assert run_eval.query_gpus() == [
        {"index": "0", "name": "NVIDIA GeForce RTX 3090", "uuid": "GPU-aaaa-1111", "driver_version": "550.144.03",
         "memory.used": "2578 MiB", "memory.total": "24576 MiB"}
    ]
    assert "--query-gpu=index,name,uuid,driver_version,memory.used,memory.total" in calls[0]


@pytest.mark.parametrize(
    ("extra", "message"),
    [(["--gpu", "2"], "no GPU 2"), (["--policy", "diffusion"], "pass --policy act")],
)
def test_wrong_inputs_stop_before_the_simulator(repo: Path, capsys: pytest.CaptureFixture, extra: list[str], message: str) -> None:
    assert evaluate(repo, "act_v1", *extra) == 1
    assert message in capsys.readouterr().err
    assert not (repo / "outputs").exists()


# ---- summarize_eval -------------------------------------------------------------


def test_wilson_interval() -> None:
    assert summarize_eval.wilson(25, 50) == pytest.approx((0.3664, 0.6336), abs=1e-4)
    assert summarize_eval.wilson(0, 50) == pytest.approx((0.0, 0.0713), abs=1e-4)


def test_mcnemar_is_exact_and_two_sided() -> None:
    assert summarize_eval.mcnemar_p(8, 1) == pytest.approx(0.0390625)
    assert summarize_eval.mcnemar_p(3, 3) == 1.0 and summarize_eval.mcnemar_p(0, 0) == 1.0


def test_paired_comparison_lists_the_changed_episodes(tmp_path: Path) -> None:
    v1 = summarize_eval.load_run(write_log(tmp_path / "v1.jsonl", "SFFFS"))
    v2 = summarize_eval.load_run(write_log(tmp_path / "v2.jsonl", "SSSFF"))
    text = summarize_eval.summarize([v1, v2])
    assert "| Fixed: failed in v1, succeeded in v2 | 2 | 1, 2 |" in text
    assert "| Broken: succeeded in v1, failed in v2 | 1 | 4 |" in text


@pytest.mark.parametrize(("change", "reason"), [({"seed": 7}, "different seed"), ({"shift": 0.01}, "episode 0 starts differently")])
def test_different_trials_are_not_paired(tmp_path: Path, change: dict, reason: str) -> None:
    v1 = summarize_eval.load_run(write_log(tmp_path / "v1.jsonl", "SF"))
    v2 = summarize_eval.load_run(write_log(tmp_path / "v2.jsonl", "SS", **change))
    text = summarize_eval.summarize([v1, v2])
    assert reason in text and "McNemar" not in text


def test_aborted_episodes_do_not_count(tmp_path: Path) -> None:
    text = summarize_eval.summarize([summarize_eval.load_run(write_log(tmp_path / "v1.jsonl", "SFA"))])
    assert "| v1 | 42 | 1/2 | 50% |" in text and "1 aborted" in text


def test_an_incomplete_run_is_marked_in_the_summary(tmp_path: Path) -> None:
    for name, outcomes, meta in (
        ("done", "SF", {"rounds": 2, "complete": True}),
        ("partial", "SFS", {"rounds": 50, "complete": False}),
        ("unknown", "SF", None),
    ):
        write_log(tmp_path / name / "rollout.jsonl", outcomes)
        if meta is not None:
            (tmp_path / name / "meta.json").write_text(json.dumps(meta))
    text = summarize_eval.summarize([summarize_eval.load_run(tmp_path / n) for n in ("done", "partial", "unknown")])
    assert "| done | 42 | 1/2 |" in text and "done is INCOMPLETE" not in text
    assert "| partial (INCOMPLETE) | 42 | 2/3 |" in text and "only 3 of 50 episodes finished" in text
    assert "unknown: no meta.json" in text


def test_labels_are_created_filled_and_counted(tmp_path: Path) -> None:
    run = tmp_path / "v1"
    write_log(run / "rollout.jsonl", "SFFF")
    assert summarize_eval.main([str(run), "--init-labels"]) == 0
    sheet = run / "failures.csv"
    rows = list(csv.DictReader(sheet.open(newline="")))
    assert [r["episode"] for r in rows] == ["1", "2", "3"] and "blue_cup" in rows[0]["start_positions"]
    assert summarize_eval.main([str(run), "--init-labels"]) == 1, "a filled-in sheet must not be overwritten"

    sheet.write_text("episode,label,note\n1,dropped,\n2,dropped,slipped\n3,,\n")
    text = summarize_eval.summarize([summarize_eval.load_run(run)])
    assert "| Grasped, then dropped | 2 |" in text and "| Not labelled yet | 1 |" in text


def write_cutlery_log(run: Path, outcomes: str) -> None:
    write_log(run / "rollout.jsonl", outcomes)
    text = (run / "rollout.jsonl").read_text()
    (run / "rollout.jsonl").write_text(text.replace('"blue_cup": [', '"fork": [7.05, 3.05, 0.75], "knife": ['))


def test_the_sheet_names_the_video_of_each_failure(tmp_path: Path) -> None:
    run = tmp_path / "v1"
    write_cutlery_log(run, "SFF")
    (run / "videos").mkdir()
    (run / "videos" / "episode_001_failed.mp4").touch()
    assert summarize_eval.main([str(run), "--init-labels"]) == 0
    rows = list(csv.DictReader((run / "failures.csv").open(newline="")))
    assert [r["video"] for r in rows] == ["videos/episode_001_failed.mp4", ""], "episode 2 was not recorded"
    assert {"label", "object", "note"} <= rows[0].keys()


def test_failures_are_counted_per_object(tmp_path: Path) -> None:
    for name, sheet in (
        ("v1", "episode,video,label,object,note,start_positions\n1,,dropped,fork,,\n2,,dropped,knife,,\n3,,not_grasped,both,,\n4,,dropped,fork,,\n"),
        ("v2", "episode,label,note\n1,dropped,made before the object column\n"),
    ):
        write_cutlery_log(tmp_path / name, "SFFFF" if name == "v1" else "SFSSS")
        (tmp_path / name / "failures.csv").write_text(sheet)
    text = summarize_eval.summarize([summarize_eval.load_run(tmp_path / n) for n in ("v1", "v2")])
    assert "| Grasped, then dropped | 3 | 1 |" in text, "the counts per type do not depend on the object"
    by_object = text.split("## Failure types by object")[1].split("##")[0]
    assert "| Failure type | Object | v1 | v2 |" in by_object
    for row in ("dropped | fork | 2 | 0", "dropped | knife | 1 | 0", "dropped | not given | 0 | 1", "the object | both | 1 | 0"):
        assert f"{row} |" in by_object


def test_sheets_without_objects_give_the_same_summary_as_before(tmp_path: Path) -> None:
    run = tmp_path / "v1"
    write_cutlery_log(run, "SF")
    (run / "failures.csv").write_text("episode,label,note,start_positions\n1,dropped,,\n")
    assert "by object" not in summarize_eval.summarize([summarize_eval.load_run(run)])


def test_an_unknown_object_is_refused(tmp_path: Path) -> None:
    run = tmp_path / "v1"
    write_cutlery_log(run, "SF")
    (run / "failures.csv").write_text("episode,label,object\n1,dropped,spoon\n")
    with pytest.raises(summarize_eval.SummaryError, match="unknown object 'spoon' \\(use fork, knife, both\\)"):
        summarize_eval.load_run(run)


@pytest.mark.parametrize(("row", "message"), [("1,fell,", "unknown label"), ("0,dropped,", "did not fail")])
def test_wrong_labels_are_refused(tmp_path: Path, row: str, message: str) -> None:
    run = tmp_path / "v1"
    write_log(run / "rollout.jsonl", "SF")
    (run / "failures.csv").write_text(f"episode,label,note\n{row}\n")
    with pytest.raises(summarize_eval.SummaryError, match=message):
        summarize_eval.load_run(run)
