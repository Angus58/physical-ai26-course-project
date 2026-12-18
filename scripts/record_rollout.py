"""Run ``scripts/rollout.py`` as it is, and save one video per episode.

Started by ``scripts/run_eval.py --record``. The first argument is the video folder, the others go to rollout.py:

    python scripts/record_rollout.py outputs/eval/act_v1_30k/videos --task=eval/cutlery_arrangement_eval.py ...

A video is named after the episode's line in the rollout log, for example ``episode_007_failed.mp4``: episodes count
from 0, the status is ``succeeded``, ``failed`` or ``aborted``. The front camera is on the left and the wrist camera on
the right, at 30 frames per second of simulated time. ``scripts/video_frames.py`` takes still images out of it.

Recording only reads. rollout.py is not changed; three of the calls it makes are wrapped, and each one still gets and
returns exactly the same objects:

* ``env.step``: before the step, keep the camera images that the policy has just acted on. The step that ends an
  episode returns images of a start position, because Isaac Lab resets an ended episode inside that step. No step
  follows on those, so they never get into the video: its last image is the one before the final step;
* ``env.reset``: start a new video;
* ``RolloutLogWriter.flush``: the episode is safely in the log, so save its video under its number and status.

The simulation only copies the images to the CPU; a separate thread encodes them, in memory. The video is written
when its episode ends, so an interrupted run leaves only whole videos of finished episodes. If recording fails, the
error is printed, that video is missing, and the evaluation goes on.
"""

from __future__ import annotations

import io
import os
import queue
import runpy
import sys
import threading
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Any

ROLLOUT = Path(__file__).resolve().with_name("rollout.py")
CAMERAS = ("front", "wrist")  # left to right in the video
CODEC = "libx264"
FPS = 30  # the cameras' own rate; the environment steps at 60 Hz
ENCODER_OPTIONS = {"crf": "23", "preset": "veryfast", "threads": "2"}
BACKLOG = 64  # images waiting for the encoder; if it falls this far behind, the simulation waits


class Encoder:
    """Encodes one video on a thread of its own, so the simulation does not wait for it."""

    def __init__(self, rate: Fraction) -> None:
        self._rate = rate
        self._queue: queue.Queue = queue.Queue(maxsize=BACKLOG)
        self._buffer = io.BytesIO()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="record_rollout", daemon=True)
        self._thread.start()

    def put(self, parts: list[Any]) -> None:
        """Queue one image, given as the cameras' parts from left to right."""
        if self._error is not None:
            raise self._error
        self._queue.put(parts)

    def finish(self) -> bytes:
        """Wait for the queued images and return the video file."""
        self._queue.put(None)
        self._thread.join()
        if self._error is not None:
            raise self._error
        return self._buffer.getvalue()

    def abandon(self) -> None:
        self._queue.put(None)

    def _run(self) -> None:
        try:
            import av
            import numpy as np

            container = stream = None
            while (parts := self._queue.get()) is not None:
                picture = np.concatenate(parts, axis=1).astype(np.uint8)
                if container is None:
                    container = av.open(self._buffer, "w", format="mp4")
                    stream = container.add_stream(CODEC, rate=self._rate, options=ENCODER_OPTIONS)
                    stream.height, stream.width = picture.shape[:2]
                    stream.pix_fmt = "yuv420p"
                container.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
            if container is not None:
                container.mux(stream.encode())
                container.close()
        except BaseException as exc:  # handed to the main thread, which prints it
            self._error = exc
            while self._queue.get() is not None:  # never leave put() waiting
                pass


class EpisodeRecorder:
    """Records the camera images of one environment, one video per episode."""

    def __init__(self, folder: Path, step_dt: float) -> None:
        self.folder = folder
        self.stride = max(1, round(1 / (FPS * step_dt)))
        self.rate = Fraction(1 / (step_dt * self.stride)).limit_denominator(1000)
        self._encoder: Encoder | None = None
        self.start()

    def start(self) -> None:
        if self._encoder is not None:  # an episode that was never saved
            self._encoder.abandon()
        self._encoder = None
        self._steps = 0
        self._skipped: dict[str, Any] | None = None  # the newest images, if they were not sent to the encoder
        self._failed = False

    def add(self, images: dict[str, Any]) -> None:
        """Take the images that the next step acts on."""
        if self._failed:
            return
        try:
            if self._steps % self.stride == 0:
                self._send(images)
                self._skipped = None
            else:
                self._skipped = images
            self._steps += 1
        except Exception:
            self._give_up()

    def save(self, episode: int, status: str) -> None:
        """Write the video of the episode that just ended."""
        if self._failed or self._encoder is None:
            return
        try:
            if self._skipped is not None:  # always end with the last images before the episode ended
                self._send(self._skipped)
            video, self._encoder = self._encoder.finish(), None
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / f"episode_{episode:03d}_{status}.mp4"
            partial = path.with_suffix(".tmp")
            partial.write_bytes(video)
            os.replace(partial, path)
            print(f"[record] {path.name}: {len(video) / 1e6:.1f} MB", flush=True)
        except Exception:
            self._give_up()

    def _send(self, images: dict[str, Any]) -> None:
        if self._encoder is None:
            self._encoder = Encoder(self.rate)
        import numpy as np

        # Copied here, while the images are certainly those of this step.
        self._encoder.put([np.array(images[name][0].cpu().numpy(), dtype=np.uint8) for name in CAMERAS])

    def _give_up(self) -> None:
        self._failed = True
        if self._encoder is not None:
            self._encoder.abandon()
            self._encoder = None
        traceback.print_exc()
        print("[record] ERROR: this episode gets no video; the evaluation goes on.", flush=True)


def record_env(env: Any, recorder: EpisodeRecorder) -> None:
    """Show ``recorder`` the images of every step of ``env``."""
    if env.num_envs != 1:
        raise ValueError(f"Recording needs --num_envs=1, got {env.num_envs}.")
    reset, step = env.reset, env.step
    images: dict[str, Any] = {}

    def recorded_reset(*args: Any, **kwargs: Any) -> Any:
        nonlocal images
        result = reset(*args, **kwargs)
        images = result[0]["policy"]
        recorder.start()
        return result

    def recorded_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal images
        recorder.add(images)
        result = step(*args, **kwargs)
        images = result[0]["policy"]
        return result

    env.reset, env.step = recorded_reset, recorded_step


def record_log(writer_class: type, recorder: EpisodeRecorder) -> None:
    """Save a video whenever the rollout log has written and flushed an episode."""
    write_episode, flush = writer_class.write_episode, writer_class.flush
    written: list[tuple[int, str]] = []

    def recorded_write(self: Any, episode: int, status: str, *args: Any, **kwargs: Any) -> None:
        write_episode(self, episode, status, *args, **kwargs)
        written.append((episode, status))

    def recorded_flush(self: Any) -> None:
        flush(self)
        while written:
            recorder.save(*written.pop())

    writer_class.write_episode, writer_class.flush = recorded_write, recorded_flush


def hook_gym(folder: Path) -> None:
    """Record the environment that rollout.py is going to make."""
    import gymnasium

    make = gymnasium.make

    def recorded_make(*args: Any, **kwargs: Any) -> Any:
        from simulator.utils.rollout_log import RolloutLogWriter

        env = make(*args, **kwargs)
        recorder = EpisodeRecorder(folder, env.unwrapped.step_dt)
        record_env(env.unwrapped, recorder)
        record_log(RolloutLogWriter, recorder)
        return env

    gymnasium.make = recorded_make


def main() -> None:
    folder = Path(sys.argv[1]).resolve()
    sys.argv = [str(ROLLOUT), *sys.argv[2:]]

    # Isaac Sim must be running before anything else is imported, and rollout.py starts it, so hook in right after that.
    from isaaclab.app import AppLauncher

    launch = AppLauncher.__init__

    def launch_then_hook(self: Any, *args: Any, **kwargs: Any) -> None:
        launch(self, *args, **kwargs)
        hook_gym(folder)

    AppLauncher.__init__ = launch_then_hook
    runpy.run_path(str(ROLLOUT), run_name="__main__")


if __name__ == "__main__":
    main()
