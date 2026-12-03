from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    n_frames: int
    fps: float | None


def image_metadata(image_bytes):
    if not image_bytes:
        raise ValueError("Empty image")

    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode image")

    height, width = image.shape[:2]
    return MediaInfo(width, height, 1, None)


def video_metadata(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open video")

        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not all(isfinite(value) for value in (width, height, frames, fps)):
            raise ValueError("Non-finite video metadata")
        if width < 1 or height < 1 or frames < 2 or fps <= 0:
            raise ValueError("Invalid video metadata")

        return MediaInfo(int(width), int(height), int(frames), fps)
    finally:
        capture.release()
