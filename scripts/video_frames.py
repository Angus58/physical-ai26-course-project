"""Still images from the episode videos of ``scripts/run_eval.py --record``, to judge failures and for the report.

Needs PyAV and Pillow, which both environments have. The images go to ``frames/`` next to the ``videos/`` folder, and
their names start with the run, for example ``act_v1_30k_episode_007_failed_12.50s_front.png``.

One overview per episode: six moments from start to end, front camera above, wrist camera below:

    python scripts/video_frames.py outputs/eval/act_v1_30k/videos/*_failed.mp4 --strip 6

Single images in full size, one per camera, at given seconds (``end`` is the last image):

    python scripts/video_frames.py outputs/eval/act_v1_30k/videos/episode_007_failed.mp4 --at 0 12.5 end --camera front
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from record_rollout import CAMERAS

GAP, HEADER, STRIP_WIDTH = 6, 34, 480  # pixels


def moment(text: str) -> float:
    if text == "end":
        return float("inf")
    value = float(text)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError("a time in seconds from 0, or 'end'")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Save still images of recorded episodes.")
    parser.add_argument("videos", nargs="+", help="Episode videos, outputs/eval/<name>/videos/*.mp4.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--strip", type=int, metavar="N", help="One overview image with N moments, evenly spaced from start to end.")
    what.add_argument("--at", type=moment, nargs="+", metavar="SECONDS", help="Full-size images at these times; 'end' is the last one.")
    parser.add_argument("--camera", choices=(*CAMERAS, "both"), default="both")
    parser.add_argument("--out", type=Path, help="Folder for the images (default: frames/ next to the videos' folder).")
    args = parser.parse_args(argv)
    if args.strip is not None and args.strip < 2:
        parser.error("--strip needs at least 2")
    found = [sorted(glob.glob(name)) for name in args.videos]  # PowerShell passes wildcards on as they are
    if missing := [name for name, paths in zip(args.videos, found) if not paths]:
        parser.error(f"no such video: {', '.join(missing)}")
    args.videos = [Path(path).resolve() for paths in found for path in paths]
    return args


def read_video(path: Path) -> tuple[list[np.ndarray], float]:
    """(images, images per second)"""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)], float(stream.average_rate)


def cut(picture: np.ndarray, camera: str) -> Image.Image:
    """One camera's part of a video image."""
    width = picture.shape[1] // len(CAMERAS)
    left = CAMERAS.index(camera) * width
    return Image.fromarray(picture[:, left : left + width])


def strip(pictures: list[np.ndarray], times: list[float], cameras: tuple[str, ...]) -> Image.Image:
    """The cameras as rows and the moments as columns, with the time above each column."""
    height = round(STRIP_WIDTH * pictures[0].shape[0] / (pictures[0].shape[1] // len(CAMERAS)))
    size = (len(pictures) * (STRIP_WIDTH + GAP) - GAP, HEADER + len(cameras) * (height + GAP) - GAP)
    sheet = Image.new("RGB", size, "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=24)
    for column, (picture, time) in enumerate(zip(pictures, times)):
        x = column * (STRIP_WIDTH + GAP)
        draw.text((x + 4, 2), f"{time:.1f} s", fill="black", font=font)
        for row, camera in enumerate(cameras):
            sheet.paste(cut(picture, camera).resize((STRIP_WIDTH, height)), (x, HEADER + row * (height + GAP)))
    return sheet


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cameras = CAMERAS if args.camera == "both" else (args.camera,)
    for path in args.videos:
        pictures, rate = read_video(path)
        last = len(pictures) - 1
        out = args.out or path.parent.parent / "frames"
        out.mkdir(parents=True, exist_ok=True)
        if args.strip:
            chosen = np.linspace(0, last, args.strip).round().astype(int).tolist()
            images = {"strip": strip([pictures[i] for i in chosen], [i / rate for i in chosen], cameras)}
        else:
            chosen = [int(min(last, round(min(t * rate, last)))) for t in args.at]
            images = {f"{i / rate:05.2f}s_{camera}": cut(pictures[i], camera) for i in chosen for camera in cameras}
        for name, image in images.items():
            target = out / f"{path.parent.parent.name}_{path.stem}_{name}.png"
            image.save(target)
            print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
