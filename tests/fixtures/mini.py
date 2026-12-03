"""Build a tiny dataset with the same layout and quirks as the real Avaaz data.

Pixels are synthetic, so nothing licensed is stored in the repository. Every quirk that broke the
pipeline on the real data is reproduced here, so CI catches it on every pull request.
"""

import csv
import io
import json
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from avaaz.labels import DYNAMIC, LETTERS, STATIC

KAGGLE_PER_LETTER = 20
AZSLFS_STATIC_PER_LETTER = 20
AZSLFS_DYNAMIC_FRAMES = 40
VIDEO_FRAMES = 6
SENTENCES = (
    ("1", "Sizin adınız nədir ?", "Siz ad nə ?"),
    ("24", "Sahil metrosuna necə gedə bilərəm ?", "S-A-H-İ-L metro necə getmək bilmək"),
    ("25", "Siz İçərişəhərdə olmusuz ?", "Siz İ-Ç-Ə-R-İ-Ş-Ə-H-Ə-R olmaq ?"),
)


@dataclass(frozen=True)
class MiniData:
    root: Path
    kaggle: Path
    zenodo: Path
    sentences: Path
    near_duplicate_pair: tuple[str, str]


def mojibake(name):
    return name if name.isascii() else name.encode("utf-8").decode("cp437")


def noise_image(rng, size=48):
    return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)


def jpeg_bytes(image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("Cannot encode image")
    return encoded.tobytes()


def video_bytes(rng, frames=VIDEO_FRAMES, width=32, height=24, folder=None):
    folder = Path(folder)
    path = folder / "tmp_video.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (width, height))
    for _ in range(frames):
        writer.write(rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8))
    writer.release()
    data = path.read_bytes()
    path.unlink()
    return data


def build_kaggle(root, rng):
    dataset = root / "AzSL Dataset"
    pair = None
    for letter in LETTERS:
        folder = dataset / mojibake(letter)
        folder.mkdir(parents=True)
        for number in range(1, KAGGLE_PER_LETTER + 1):
            if letter in DYNAMIC:
                (folder / f"{letter}{number}.mp4").write_bytes(video_bytes(rng, folder=root))
                continue
            image = noise_image(rng)
            (folder / f"{letter}{number}.jpg").write_bytes(jpeg_bytes(image))
            if letter == "A" and number == 1:
                copy = cv2.resize(cv2.resize(image, (96, 96)), (48, 48))
                (folder / f"{letter}{KAGGLE_PER_LETTER + 1}.jpg").write_bytes(jpeg_bytes(copy))
                pair = ("kaggle-00-1", f"kaggle-00-{KAGGLE_PER_LETTER + 1}")
    return dataset, pair


def build_zenodo(root, rng):
    path = root / "AzSLD" / "AzSLD_Fingerspelling.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    uuid_rng = random.Random(7)
    with zipfile.ZipFile(path, "w") as archive:
        for letter in STATIC:
            for index in range(AZSLFS_STATIC_PER_LETTER):
                person = uuid_rng.randrange(10**8, 10**10)
                tail = "0033" if index < 3 else f"{uuid_rng.randrange(16**4):04x}"
                name = f"ID--{person}--__{uuid_rng.randrange(16**8):08x}-{tail}.jpg"
                archive.writestr(f"AzSLD_Fingerspelling/{letter}/{name}", jpeg_bytes(noise_image(rng)))
        for letter in DYNAMIC:
            number = 40000
            for _ in range(AZSLFS_DYNAMIC_FRAMES):
                number += int(rng.integers(1, 15))
                archive.writestr(f"AzSLD_Fingerspelling/{letter}/{letter}_{number}.jpg", jpeg_bytes(noise_image(rng)))
        archive.writestr("AzSLD_Fingerspelling/U/ID--1--__clip.mp4", video_bytes(rng, folder=root))
    return path


def letter_tags(word, start):
    tags = []
    for letter in word.split("-"):
        tags.append({"name": letter, "frameRange": [start, start + 4]})
        start += 6
    return tags, start


def build_sentences(root, rng):
    path = root / "AzSLD" / "AzSLD_Sentences.zip"
    listing = io.StringIO()
    writer = csv.writer(listing)
    writer.writerow(["Folder name", "Natural language sentence", "Corresponding sequence of signs"])
    writer.writerows(SENTENCES)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("AzSLD_Sentences/sentence_list.csv", listing.getvalue())
        for folder, _, signs in SENTENCES:
            for recording in range(2):
                stamp = f"2022-0{recording + 5}-0{int(folder) % 9 + 1} 1{recording}-00-00.mp4"
                start, tags = 3, []
                for token in signs.split():
                    if "-" in token:
                        letters, start = letter_tags(token, start)
                        tags.extend(letters)
                    elif token != "?":
                        tags.append({"name": token.upper(), "frameRange": [start, start + 8]})
                        start += 10
                if folder == "25":
                    tags = [{**tag, "name": "C"} if tag["name"] == "Ç" else tag for tag in tags]
                if folder == "24" and recording == 0:
                    tags.extend([{"name": "6", "frameRange": [1, 2]}, {"name": "."}])
                annotation = {"size": {"height": 24, "width": 32}, "framesCount": start + 5, "tags": tags}
                archive.writestr(f"AzSLD_Sentences/{folder}/ann/{stamp}.json", json.dumps(annotation, ensure_ascii=False))
                cams = ("Cam2",) if folder == "25" and recording == 1 else ("Cam1", "Cam2")
                for cam in cams:
                    archive.writestr(f"AzSLD_Sentences/{folder}/{cam}/{stamp}", video_bytes(rng, frames=start + 5, folder=root))
    return path


def build_mini(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    kaggle, pair = build_kaggle(root, rng)
    zenodo = build_zenodo(root, rng)
    sentences = build_sentences(root, rng)
    return MiniData(root=root, kaggle=kaggle, zenodo=zenodo, sentences=sentences, near_duplicate_pair=pair)
