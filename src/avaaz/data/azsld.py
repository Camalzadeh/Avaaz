import difflib
import io
import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import PurePosixPath

import pandas as pd

from avaaz.labels import LABEL_ID

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")
CAMS = ("Cam1", "Cam2")
SPELLED = re.compile(r"^[^\W\d_](?:-[^\W\d_])+$")  # e.g. S-A-H-İ-L
COLUMNS = [
    "sample_id", "recording_id", "sentence", "video", "cam",
    "word", "position", "letter", "label", "start", "end",
]


def nfc(text):
    # Never use str.upper()/lower(): "i".upper() is "I", not "İ".
    return unicodedata.normalize("NFC", str(text).strip())


def spelled_words(text):
    """Return the hyphenated (fingerspelled) words of a sentence."""
    tokens = (nfc(token.strip(".,!?;:\"'()«»")) for token in str(text).split())
    return [token for token in tokens if SPELLED.match(token)]


def sentence_number(name):
    match = re.search(r"\d+", str(name))
    if match is None:
        raise ValueError(f"No sentence number in {name!r}")
    return int(match.group())


def index_members(names):
    """Index annotation JSONs and videos by (sentence folder, video stem[, cam])."""
    annotations, videos = {}, {}
    for member in names:
        parts = PurePosixPath(member).parts
        filename = parts[-1]
        lower = filename.lower()
        if "ann" in parts[:-1] and lower.endswith(".json"):
            stem = filename[: -len(".json")]
            for ext in VIDEO_EXTS:  # <video>.mp4.json -> <video>
                if stem.lower().endswith(ext):
                    stem = stem[: -len(ext)]
            annotations[(parts[parts.index("ann") - 1], stem)] = member
            continue
        cam = next((part for part in parts[:-1] if part in CAMS), None)
        if cam is not None and lower.endswith(VIDEO_EXTS):
            stem = filename.rsplit(".", 1)[0]
            videos[(parts[parts.index(cam) - 1], stem, cam)] = member
    return annotations, videos


def detect_columns(sentence_list, folder_numbers):
    """Guess the text column (most spelled words) and the id column (matches folder numbers)."""
    def spelled_count(column):
        return sum(len(spelled_words(v)) for v in sentence_list[column].dropna())

    def id_count(column):
        count = 0
        for value in sentence_list[column].dropna():
            match = re.fullmatch(r"\s*0*(\d+)\s*", str(value))
            count += bool(match) and int(match.group(1)) in folder_numbers
        return count

    text_col = max(sentence_list.columns, key=spelled_count)
    id_col = max((c for c in sentence_list.columns if c != text_col), key=id_count)
    return id_col, text_col


def align_tags(tags, expected):
    """Map each tagged letter to (word, position) of the sentence, or ("", -1).

    ``expected`` holds (word, position, letter) in sentence order. Equal-length
    mismatches are aligned by position, which covers tags that use another
    letter than the sentence (e.g. Ç tagged as C).
    """
    result = [("", -1)] * len(tags)
    matcher = difflib.SequenceMatcher(a=tags, b=[e[2] for e in expected], autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal" or (op == "replace" and a1 - a0 == b1 - b0):
            for k in range(a1 - a0):
                result[a0 + k] = expected[b0 + k][:2]
    return result


def _read_sentence_list(archive):
    name = next(
        (n for n in archive.namelist() if n.endswith("sentence_list.csv")),
        None,
    )
    if name is None:
        raise ValueError("sentence_list.csv not found in the archive")

    text = archive.read(name).decode("utf-8-sig")
    header = text.splitlines()[0] if text.strip() else ""
    # Pick the delimiter that occurs most in the header; csv.Sniffer can be fooled by free text.
    sep = max((",", ";", "\t"), key=header.count)

    return pd.read_csv(io.StringIO(text), dtype=str, sep=sep)


def _read_json(archive, member):
    return json.loads(archive.read(member).decode("utf-8-sig"))


def build_table(zip_path, errors, *, id_col=None, text_col=None):
    """Build the letter-clip table; skipped tags are appended to ``errors`` as (key, reason)."""
    with zipfile.ZipFile(zip_path) as archive:
        sentence_list = _read_sentence_list(archive)
        annotations, videos = index_members(archive.namelist())

        recordings = {}
        for folder, stem in annotations:
            recordings.setdefault(folder, []).append(stem)
        folder_by_number = {sentence_number(folder): folder for folder in recordings}

        guessed_id, guessed_text = detect_columns(sentence_list, set(folder_by_number))
        id_col, text_col = id_col or guessed_id, text_col or guessed_text

        rows = []
        for _, record in sentence_list.iterrows():
            words = spelled_words(record[text_col]) if pd.notna(record[text_col]) else []
            if not words:
                continue
            number = sentence_number(record[id_col])
            folder = folder_by_number.get(number)
            if folder is None:
                raise ValueError(
                    f"No annotation folder for sentence {number} (id column {id_col!r}, "
                    f"text column {text_col!r})"
                )
            expected = [
                (word.replace("-", ""), position, letter)
                for word in words
                for position, letter in enumerate(word.split("-"))
            ]

            for stem in sorted(recordings[folder]):
                recording_id = f"azsld-{number}-{stem.replace(' ', '_')}"
                cam = next((c for c in CAMS if (folder, stem, c) in videos), None)
                if cam is None:
                    errors.append((recording_id, "no video"))
                    continue
                data = _read_json(archive, annotations[(folder, stem)])
                n_frames = int(data["framesCount"])

                kept = []
                for tag in data.get("tags", []):
                    name, frame_range = nfc(tag.get("name", "")), tag.get("frameRange")
                    if len(name) != 1:
                        continue  # word tag, e.g. METRO
                    key = f"{recording_id}:{name}"
                    if name not in LABEL_ID:
                        errors.append((key, "not a letter"))
                    elif not frame_range or len(frame_range) != 2:
                        errors.append((key, "missing frameRange"))
                    else:
                        start, end = int(frame_range[0]), int(frame_range[1])
                        if 0 <= start <= end < n_frames:
                            kept.append((start, end, name))
                        else:
                            errors.append((key, f"bad frameRange {start}-{end} of {n_frames}"))

                kept.sort()
                placement = align_tags([k[2] for k in kept], expected)
                for k, ((start, end, letter), (word, position)) in enumerate(zip(kept, placement)):
                    rows.append({
                        "sample_id": f"{recording_id}-{k:02d}",
                        "recording_id": recording_id,
                        "sentence": number,
                        "video": videos[(folder, stem, cam)],
                        "cam": cam,
                        "word": word,
                        "position": position,
                        "letter": letter,
                        "label": LABEL_ID[letter],
                        "start": start,
                        "end": end,
                    })

    table = pd.DataFrame(rows, columns=COLUMNS)
    if table.empty:
        raise ValueError("No letter clips found")
    if table["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs detected")
    return table.sort_values(["sentence", "recording_id", "start"]).reset_index(drop=True)


def audit(zip_path, *, id_col=None, text_col=None):
    """Print the facts task 4 must report in the PR: frame base, C/Ç tagging, signer clues."""
    base_start, ends_at_count, total_tags = [], 0, 0
    key_counter, tag_key_counter, mismatches = Counter(), Counter(), Counter()

    with zipfile.ZipFile(zip_path) as archive:
        sentence_list = _read_sentence_list(archive)
        annotations, _ = index_members(archive.namelist())
        folders = {sentence_number(folder): folder for folder, _ in annotations}
        guessed_id, guessed_text = detect_columns(sentence_list, set(folders))
        id_col, text_col = id_col or guessed_id, text_col or guessed_text

        for _, record in sentence_list.iterrows():
            words = spelled_words(record[text_col]) if pd.notna(record[text_col]) else []
            folder = folders.get(sentence_number(record[id_col])) if words else None
            if folder is None:
                continue
            expected = [nfc(c) for word in words for c in word.split("-")]
            for (sentence_dir, _), member in annotations.items():
                if sentence_dir != folder:
                    continue
                data = _read_json(archive, member)
                key_counter.update(data.keys())
                letters = []
                for tag in data.get("tags", []):
                    tag_key_counter.update(tag.keys())
                    name, frame_range = nfc(tag.get("name", "")), tag.get("frameRange")
                    if len(name) == 1 and name in LABEL_ID and frame_range:
                        letters.append(name)
                        base_start.append(int(frame_range[0]))
                        total_tags += 1
                        ends_at_count += int(frame_range[1]) == int(data["framesCount"])
                if len(letters) == len(expected):
                    mismatches.update((e, t) for e, t in zip(expected, letters) if e != t)

    print(f"(a) min start frame: {min(base_start)}; tags ending at framesCount: "
          f"{ends_at_count}/{total_tags} (any > 0 suggests 1-based ranges)")
    print(f"(b) expected->tagged mismatches (equal-length recordings): {dict(mismatches)}")
    print(f"(c) JSON top-level keys: {dict(key_counter)}")
    print(f"    tag keys: {dict(tag_key_counter)}")