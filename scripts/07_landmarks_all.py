"""Extract and clean all Avaaz landmark samples and write landmark_report.csv."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
import sys
from zipfile import BadZipFile, ZipFile

from avaaz.data.landmark_cleaning import clean_landmarks
from avaaz.data.landmarks import extract_image, extract_video, make_landmarker, save_landmarks


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORT_COLUMNS = ("sample_id", "n_frames", "hand_ratio", "keep", "reason")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    source: str
    path: str
    media: str
    fps: float = 0.0


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_samples(manifest, annotations):
    samples = {}
    for row in read_csv(manifest):
        sample_id = row["sample_id"]
        if sample_id in samples:
            raise ValueError(f"Duplicate manifest ID: {sample_id}")
        samples[sample_id] = Sample(
            sample_id, row["source"], row["path"], row["media"], float(row["fps"] or 0)
        )
    for row in read_csv(annotations):
        recording_id = row["recording_id"]
        sample = Sample(recording_id, "azsld", row["video"], "video")
        if samples.setdefault(recording_id, sample) != sample:
            raise ValueError(f"Conflicting recording paths for {recording_id}")
    if not samples:
        raise ValueError("No samples in the manifest or annotation table")
    return samples.values()


def extract_sample(landmarker, sample, kaggle, archives):
    if sample.source == "kaggle":
        path = kaggle / sample.path
        if sample.media == "image":
            return extract_image(landmarker, path.read_bytes())
        if sample.media == "video":
            return extract_video(landmarker, path, sample.fps)
    if sample.source == "azslfs" and sample.media == "image":
        return extract_image(landmarker, archives["azslfs"].read(sample.path))
    if sample.source == "azsld" and sample.media == "video":
        # OpenCV needs a seekable local file. Copy only the recording being processed.
        with NamedTemporaryFile(suffix=".mp4", delete=False) as stream:
            path = Path(stream.name)
        try:
            with archives["azsld"].open(sample.path) as source, path.open("wb") as target:
                copyfileobj(source, target)
            return extract_video(landmarker, path, sample.fps)
        finally:
            path.unlink(missing_ok=True)
    raise ValueError(f"Unsupported source/media: {sample.source}/{sample.media}")


def process_samples(samples, landmarker, kaggle, archives, output):
    for sample in samples:
        destination = output / sample.source / f"{sample.sample_id}.npz"
        try:
            xyz, present, score, fps = extract_sample(landmarker, sample, kaggle, archives)
        except (OSError, ValueError, KeyError, RuntimeError, BadZipFile) as error:
            print(f"{sample.sample_id}: {error}", file=sys.stderr)
            destination.unlink(missing_ok=True)
            yield sample.sample_id, 0, 0.0, False, "read_error"
            continue
        result = clean_landmarks(xyz, present, score, video=sample.media == "video")
        keep = not result.reason
        if keep:
            save_landmarks(destination, result.xyz, result.present, result.score, fps)
        else:
            destination.unlink(missing_ok=True)
        yield sample.sample_id, len(xyz), result.hand_ratio, keep, result.reason


def write_report(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(REPORT_COLUMNS)
            total = kept = 0
            for row in rows:
                writer.writerow(row)
                total += 1
                kept += row[3]
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return total, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROCESSED / "manifest.csv")
    parser.add_argument("--annotations", type=Path, default=PROCESSED / "azsld_letters.csv")
    parser.add_argument("--kaggle", type=Path, default=RAW / "AzSL Dataset")
    parser.add_argument("--zenodo", type=Path, default=RAW / "AzSLD/AzSLD_Fingerspelling.zip")
    parser.add_argument("--sentences", type=Path, default=RAW / "AzSLD/AzSLD_Sentences.zip")
    parser.add_argument("--model", type=Path, default=RAW / "hand_landmarker.task")
    parser.add_argument("--output", type=Path, default=ROOT / "data/landmarks")
    parser.add_argument("--report", type=Path, default=PROCESSED / "landmark_report.csv")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model file not found: {args.model}. Pass --model PATH.")
    if args.report.resolve() in {args.manifest.resolve(), args.annotations.resolve()}:
        parser.error("--report must be separate from the input CSVs")

    try:
        samples = load_samples(args.manifest, args.annotations)
        sources = {sample.source for sample in samples}
        with ExitStack() as resources:
            archives = {}
            for source, path in (("azslfs", args.zenodo), ("azsld", args.sentences)):
                if source in sources:
                    archives[source] = resources.enter_context(ZipFile(path))
            landmarker = resources.enter_context(make_landmarker(args.model))
            rows = process_samples(samples, landmarker, args.kaggle, archives, args.output)
            total, kept = write_report(args.report, rows)
    except (ImportError, OSError, ValueError, KeyError, RuntimeError, BadZipFile) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Processed {total} samples: kept {kept}, dropped {total - kept}. Report: {args.report}")
    if not kept:
        parser.exit(1, "No samples kept. Check the landmark report and input paths.\n")


if __name__ == "__main__":
    main()
