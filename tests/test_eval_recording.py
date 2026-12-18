"""Episode videos of run_eval.py --record, on a stand-in simulator (no Isaac Sim)."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import record_rollout
import run_eval
import video_frames

# Modules and a rollout.py with the calls that the real ones make. Every image has one flat colour: the red value of
# the front camera and the green value of the wrist camera tell which step of which episode it shows. Like Isaac Lab,
# the step that ends an episode already returns the first image of the next start.
STAND_INS = {
    "isaaclab/__init__.py": "",
    "isaaclab/app.py": """
class AppLauncher:
    def __init__(self, args):
        import sys
        assert "gymnasium" not in sys.modules, "nothing may be imported before the simulator runs"
        print("launched with", args)
""",
    "simulator/__init__.py": "",
    "simulator/utils/__init__.py": "",
    "simulator/utils/rollout_log.py": """
import json
class RolloutLogWriter:
    def __init__(self, path): self.file = open(path, "w")
    def write_episode(self, episode, status, factors, instruction=None):
        self.file.write(json.dumps({"type": "episode", "episode": episode, "status": status, "factors": factors}) + "\\n")
    def flush(self): self.file.flush()
""",
    "gymnasium.py": """
import numpy as np
class Tensor:
    def __init__(self, array): self.array = array
    def __getitem__(self, i): return Tensor(self.array[i])
    def cpu(self): return self
    def numpy(self): return self.array
class Env:
    num_envs, step_dt, unwrapped = 1, 1 / 60, property(lambda self: self)
    def __init__(self): self.episode, self.t = -1, 0
    def obs(self):
        front, wrist = np.zeros((1, 48, 64, 3), np.uint8), np.zeros((1, 48, 64, 3), np.uint8)
        front[..., 0], wrist[..., 1] = 40 + 60 * self.episode + 4 * self.t, 40 + 60 * self.episode + 4 * self.t
        return {"policy": {"front": Tensor(front), "wrist": Tensor(wrist)}}
    def reset(self): self.episode, self.t = self.episode + 1, 0; return self.obs(), {}
    def step(self, action):
        self.t += 1
        done = self.t == action["steps"]
        if done:
            self.episode, self.t = self.episode + 1, 0
            obs = self.obs()
            self.episode -= 1  # the explicit reset that follows starts the same episode again
            return obs, done
        return self.obs(), done
def make(task_id): return Env()
""",
    "rollout.py": """
import os, sys
from isaaclab.app import AppLauncher
AppLauncher(sys.argv[1:])
import gymnasium as gym
from simulator.utils.rollout_log import RolloutLogWriter
rounds = int(next(a.split("=")[1] for a in sys.argv if a.startswith("--eval_rounds=")))
os.makedirs("outputs/rollout", exist_ok=True)
path = "outputs/rollout/20261217-000000.jsonl"
print("[rollout] per-episode log: " + path, flush=True)
env, log = gym.make("task").unwrapped, RolloutLogWriter(path)
log.file.write('{"type": "header", "version": 1}\\n')
for episode in range(rounds):
    if episode == int(os.environ.get("FAKE_KILLED_IN", -1)):
        env.reset(); env.step({"steps": 99}); os._exit(1)
    obs, _ = env.reset()
    done, seen = False, []
    while not done:
        seen.append(int(obs["policy"]["front"].array.max()))
        obs, done = env.step({"steps": 8})
    print("policy saw", seen)
    log.write_episode(episode, "succeeded" if episode % 2 else "failed", {})
    log.flush()
""",
}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name, text in STAND_INS.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    shutil.copy(SCRIPTS / "record_rollout.py", tmp_path)  # it runs the rollout.py beside it
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    monkeypatch.setattr(run_eval, "ROLLOUT", tmp_path / "rollout.py")
    monkeypatch.setattr(run_eval, "RECORDER", tmp_path / "record_rollout.py")
    monkeypatch.setattr(run_eval, "EVAL_DIR", tmp_path / "outputs" / "eval")
    gpu = {"index": "0", "name": "Test GPU", "uuid": "GPU-test-0", "driver_version": "1.0", "memory.used": "0 MiB", "memory.total": "1 MiB"}
    monkeypatch.setattr(run_eval, "query_gpus", lambda: [gpu])
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"type": "act"}')
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    return tmp_path


def evaluate(repo: Path, name: str, *extra: str) -> tuple[int, Path]:
    code = run_eval.main([name, "--task", "cutlery_arrangement", "--checkpoint", str(repo / "ckpt"), *extra])
    return code, repo / "outputs" / "eval" / name


def colours(video: Path) -> tuple[list[int], list[int]]:
    """Red of the front half and green of the wrist half, per image; compression changes them by 1 or 2."""
    pictures, _ = video_frames.read_video(video)
    return [int(p[24, 32, 0]) for p in pictures], [int(p[24, 96, 1]) for p in pictures]


def test_each_episode_gets_a_video_of_what_the_policy_saw(repo: Path) -> None:
    code, out = evaluate(repo, "v1", "--rounds", "2", "--record")
    assert code == 0
    assert sorted(p.name for p in (out / "videos").iterdir()) == ["episode_000_failed.mp4", "episode_001_succeeded.mp4"]
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["complete"], meta["finished"], meta["videos"]) == (True, 2, 2)
    for episode, name in enumerate(("episode_000_failed.mp4", "episode_001_succeeded.mp4")):
        # 8 steps at 60 Hz: images 0, 2, 4, 6 at 30 Hz, and 7, the last one before the episode ended. The image that
        # the final step returned shows the next start (100 after episode 0) and must not be in the video.
        expected = [40 + 60 * episode + 4 * t for t in (0, 2, 4, 6, 7)]
        for seen in colours(out / "videos" / name):
            assert seen == pytest.approx(expected, abs=2)
    assert video_frames.read_video(out / "videos" / name)[1] == 30


def test_recording_changes_nothing_else(repo: Path) -> None:
    _, plain = evaluate(repo, "off", "--rounds", "2")
    _, recorded = evaluate(repo, "on", "--rounds", "2", "--record")
    assert (plain / "rollout.jsonl").read_text() == (recorded / "rollout.jsonl").read_text()
    consoles = [(p / "console.log").read_text().splitlines() for p in (plain, recorded)]
    assert consoles[0] == [line for line in consoles[1] if not line.startswith("[record]")]
    assert "policy saw" in consoles[0][-1]


def test_without_record_the_run_is_as_before(repo: Path) -> None:
    _, out = evaluate(repo, "v1", "--rounds", "1")
    assert sorted(p.name for p in out.iterdir()) == ["console.log", "meta.json", "rollout.jsonl"]
    meta = json.loads((out / "meta.json").read_text())
    assert meta["command"][1] == str(repo / "rollout.py") and "videos" not in meta


def test_a_killed_run_keeps_the_videos_of_its_finished_episodes(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_KILLED_IN", "2")
    code, out = evaluate(repo, "v1", "--rounds", "5", "--record")
    meta = json.loads((out / "meta.json").read_text())
    assert code == 1 and (meta["complete"], meta["finished"], meta["videos"]) == (False, 2, 2)
    videos = sorted((out / "videos").iterdir())
    assert [p.name for p in videos] == ["episode_000_failed.mp4", "episode_001_succeeded.mp4"]
    assert all(len(video_frames.read_video(p)[0]) == 5 for p in videos)


@pytest.mark.parametrize(
    ("setting", "broken"),
    [('CAMERAS = ("front", "wrist")', 'CAMERAS = ("front", "gone")'), ('CODEC = "libx264"', 'CODEC = "no_such_codec"')],
    ids=["in the simulation's thread", "in the encoder's thread"],
)
def test_a_recording_error_does_not_stop_the_evaluation(repo: Path, capsys: pytest.CaptureFixture, setting: str, broken: str) -> None:
    source = (repo / "record_rollout.py").read_text()
    assert setting in source
    (repo / "record_rollout.py").write_text(source.replace(setting, broken))
    code, out = evaluate(repo, "v1", "--rounds", "2", "--record")
    meta = json.loads((out / "meta.json").read_text())
    assert code == 0 and (meta["complete"], meta["finished"], meta["videos"]) == (True, 2, 0)
    assert "[record] ERROR" in (out / "console.log").read_text()
    assert "only 0 videos of 2 episodes" in capsys.readouterr().out


def test_a_missing_encoder_is_found_before_the_simulator_starts(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "av.codec", None)
    code, out = evaluate(repo, "v1", "--record")
    assert code == 1 and "--record needs PyAV" in capsys.readouterr().err and not out.exists()


def test_only_one_environment_can_be_recorded() -> None:
    env = type("Env", (), {"num_envs": 2})()
    with pytest.raises(ValueError, match="num_envs=1"):
        record_rollout.record_env(env, None)


def test_rollout_still_makes_the_calls_that_are_wrapped() -> None:
    """If a course update changes these, recording must be checked again."""
    source = (SCRIPTS / "rollout.py").read_text(encoding="utf-8")
    for call in (
        "from isaaclab.app import AppLauncher", "app_launcher = AppLauncher(", "import gymnasium as gym", "gym.make(task_id",
        "return env.reset()", "env.step(actions)", "rollout_log.write_episode(episodes_done + e, status,", "rollout_log.flush()",
    ):
        assert source.count(call) == 1, call


# ---- video_frames ---------------------------------------------------------------


@pytest.fixture
def video(repo: Path) -> Path:
    _, out = evaluate(repo, "v1", "--rounds", "1", "--record")
    return out / "videos" / "episode_000_failed.mp4"


def test_single_images_are_full_size_and_one_camera_each(video: Path) -> None:
    assert video_frames.main([str(video), "--at", "0", "0.07", "end"]) == 0
    frames = video.parent.parent / "frames"
    assert sorted(p.name for p in frames.iterdir()) == [
        f"v1_episode_000_failed_{time}_{camera}.png" for time in ("00.00s", "00.07s", "00.13s") for camera in ("front", "wrist")
    ]


def test_images_show_the_asked_moment(video: Path, tmp_path: Path) -> None:
    assert video_frames.main([str(video), "--at", "end", "--camera", "wrist", "--out", str(tmp_path / "x")]) == 0
    (image,) = (tmp_path / "x").iterdir()
    picture = np.asarray(video_frames.Image.open(image))
    assert picture.shape == (48, 64, 3) and picture[24, 32, 1] == pytest.approx(40 + 4 * 7, abs=2)


def test_strip_has_one_column_per_moment(video: Path) -> None:
    assert video_frames.main([str(video), "--strip", "3"]) == 0
    sheet = video_frames.Image.open(video.parent.parent / "frames" / "v1_episode_000_failed_strip.png")
    assert sheet.width == 3 * video_frames.STRIP_WIDTH + 2 * video_frames.GAP


def test_wildcards_work_without_the_shell(tmp_path: Path) -> None:
    for name in ("episode_001_failed.mp4", "episode_000_failed.mp4", "episode_002_succeeded.mp4"):
        (tmp_path / name).touch()
    args = video_frames.parse_args([str(tmp_path / "*_failed.mp4"), "--strip", "2"])
    assert [p.name for p in args.videos] == ["episode_000_failed.mp4", "episode_001_failed.mp4"]


@pytest.mark.parametrize("extra", [[], ["--strip", "1"], ["--at", "-1"], ["--strip", "3", "--at", "0"], ["missing.mp4", "--strip", "3"]])
def test_wrong_arguments(tmp_path: Path, extra: list[str]) -> None:
    (tmp_path / "a.mp4").touch()
    with pytest.raises(SystemExit):
        video_frames.parse_args([str(tmp_path / "a.mp4"), *extra])
