"""Clean raw landmark tracks without changing source frame indices."""

from typing import NamedTuple

import numpy as np


class CleanedSample(NamedTuple):
    xyz: np.ndarray
    present: np.ndarray
    score: np.ndarray
    hand_ratio: float
    reason: str


def clean_landmarks(xyz, present, score, *, video):
    """Drop untrusted video frames and linearly interpolate the gaps between trusted ones.

    ``score`` is MediaPipe's handedness confidence. The hand landmarker already drops
    hands below its 0.5 detection and presence thresholds, so ``score >= 0.5`` rarely
    removes a frame. Gaps of any length between two trusted frames are filled.
    """
    trusted = present & (score >= 0.5) if video else present.copy()
    ratio = float(trusted.any(axis=1).mean()) if len(trusted) else 0.0
    clean_xyz = np.where(trusted[..., None, None], xyz, 0)
    clean_score = np.where(trusted, score, 0)

    if video and len(xyz) < 2:
        return CleanedSample(clean_xyz, trusted, clean_score, ratio, "too_few_frames")
    if ratio == 0:
        return CleanedSample(clean_xyz, trusted, clean_score, ratio, "no_hand")
    if video and ratio < 0.2:
        return CleanedSample(clean_xyz, trusted, clean_score, ratio, "low_hand_ratio")

    usable = trusted.copy()
    if video:
        for hand in range(trusted.shape[1]):
            anchors = np.flatnonzero(trusted[:, hand])
            for start, end in zip(anchors, anchors[1:]):
                if end - start <= 1:
                    continue
                weight = (np.arange(1, end - start, dtype=np.float32) / (end - start))[:, None, None]
                clean_xyz[start + 1:end, hand] = (
                    (1 - weight) * clean_xyz[start, hand] + weight * clean_xyz[end, hand]
                )
                # Interpolated coordinates are usable. Zero score marks the lack of a detection.
                usable[start + 1:end, hand] = True
    return CleanedSample(clean_xyz, usable, clean_score, ratio, "")
