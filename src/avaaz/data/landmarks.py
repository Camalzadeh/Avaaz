"""Extraction and model-input transforms for Avaaz hand landmarks."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


HAND_SLOTS = {"left": 0, "right": 1}
HAND_SHAPE = (2, 21, 3)


def pack_frame(result):
    """Put MediaPipe detections in fixed left/right slots."""
    xyz = np.zeros(HAND_SHAPE, dtype=np.float32)
    present = np.zeros(2, dtype=bool)
    score = np.zeros(2, dtype=np.float32)

    for landmarks, categories in zip(result.hand_landmarks, result.handedness, strict=True):
        if not categories:
            continue
        category = categories[0]
        slot = HAND_SLOTS.get(category.category_name.lower())
        if slot is None or (present[slot] and category.score <= score[slot]):
            continue
        coordinates = np.asarray([(p.x, p.y, p.z) for p in landmarks], dtype=np.float32)
        if coordinates.shape != (21, 3) or not np.isfinite(coordinates).all():
            raise ValueError("Invalid MediaPipe hand coordinates")
        xyz[slot] = coordinates
        present[slot] = True
        score[slot] = category.score
    return xyz, present, score


def normalize_landmarks(xyz, present):
    """Center each detected hand at the wrist and scale by its farthest joint."""
    centered = np.asarray(xyz, dtype=np.float32) - xyz[..., :1, :]
    scale = np.linalg.norm(centered, axis=-1).max(axis=-1)
    normalized = np.zeros_like(centered)
    valid = present[..., None, None] & (scale[..., None, None] > 0)
    np.divide(centered, scale[..., None, None], out=normalized, where=valid)
    return normalized


def resample_landmarks(xyz, present, score, fps, length):
    """Sample the nearest frame at evenly spaced times, preserving hand masks."""
    if length < 1 or len(xyz) < 1:
        raise ValueError("Target length and frame count must be positive")
    if len(xyz) == 1 and fps == 0:
        return xyz, present, score
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Video FPS must be positive")
    duration = (len(xyz) - 1) / fps
    times = np.linspace(0, duration, length) if length > 1 else np.array([duration / 2])
    indices = np.rint(times * fps).astype(int).clip(0, len(xyz) - 1)
    return xyz[indices], present[indices], score[indices]


def make_landmarker(model_path):
    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect_frame(landmarker, bgr):
    import cv2
    import mediapipe as mp

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return pack_frame(landmarker.detect(frame))


def extract_image(landmarker, image_bytes):
    import cv2

    if not image_bytes:
        raise ValueError("Empty image")
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode image")
    xyz, present, score = detect_frame(landmarker, image)
    return xyz[None], present[None], score[None], np.float32(0)


def extract_video(landmarker, path, manifest_fps):
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = manifest_fps
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid FPS: {path}")

        frames = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(detect_frame(landmarker, frame))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No frames decoded: {path}")
    xyz, present, score = map(np.stack, zip(*frames))
    return xyz, present, score, np.float32(fps)


def save_landmarks(path, xyz, present, score, fps):
    """Write a complete archive to the destination in a single replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, xyz=xyz, present=present, score=score, fps=fps)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
