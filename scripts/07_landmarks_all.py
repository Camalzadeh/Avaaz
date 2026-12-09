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

import numpy as np

from avaaz.constants import Media, Source
from avaaz.data.landmark_cleaning import clean_landmarks
from avaaz.data.landmarks import extract_image, extract_video, make_landmarker, save_landmarks

from avaaz.paths import PROCESSED, RAW, ROOT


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
        sample = Sample(recording_id, Source.AZSLD.value, row["video"], Media.VIDEO.value)
        if samples.setdefault(recording_id, sample) != sample:
            raise ValueError(f"Conflicting recording paths for {recording_id}")
    if not samples:
        raise ValueError("No samples in the manifest or annotation table")
    return samples.values()


def extract_sample(landmarker, sample, kaggle, archives):
    if sample.source == Source.KAGGLE.value:
        path = kaggle / sample.path
        if sample.media == Media.IMAGE.value:
            return extract_image(landmarker, path.read_bytes())
        if sample.media == Media.VIDEO.value:
            return extract_video(landmarker, path, sample.fps)
    if sample.source == Source.AZSLFS.value and sample.media == Media.IMAGE.value:
        return extract_image(landmarker, archives[Source.AZSLFS.value].read(sample.path))
    if sample.source == Source.AZSLD.value and sample.media == Media.VIDEO.value:
        # OpenCV needs a seekable local file. Copy only the recording being processed.
        with NamedTemporaryFile(suffix=".mp4", delete=False) as stream:
            path = Path(stream.name)
        try:
            with archives[Source.AZSLD.value].open(sample.path) as source, path.open("wb") as target:
                copyfileobj(source, target)
            return extract_video(landmarker, path, sample.fps)
        finally:
            path.unlink(missing_ok=True)
    raise ValueError(f"Unsupported source/media: {sample.source}/{sample.media}")


def existing_row(sample, destination):
    if not destination.is_file():
        return None
    try:
        with np.load(destination, allow_pickle=False) as data:
            xyz, present, score, fps = (data[key] for key in ("xyz", "present", "score", "fps"))
            if (
                xyz.shape != (len(xyz), 2, 21, 3) or not len(xyz)
                or present.shape != xyz.shape[:2] or score.shape != present.shape
                or present.dtype != np.bool_ or fps.shape != ()
                or not all(np.isfinite(array).all() for array in (xyz, score, fps))
            ):
                return None
            video = sample.media == Media.VIDEO.value
            trusted = present & (score >= 0.5) if video else present
            ratio = float(trusted.any(axis=1).mean())
            if video and (len(xyz) < 2 or fps <= 0 or ratio < 0.2):
                return None
            if not video and (len(xyz) != 1 or fps != 0 or ratio == 0):
                return None
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        return None
    return sample.sample_id, len(xyz), ratio, True, ""


def process_samples(samples, landmarker, kaggle, archives, output, *, skip_existing=False):
    for sample in samples:
        destination = output / sample.source / f"{sample.sample_id}.npz"
        if skip_existing:
            previous = existing_row(sample, destination)
            if previous is not None:
                yield previous
                continue
        try:
            xyz, present, score, fps = extract_sample(landmarker, sample, kaggle, archives)
        except (OSError, ValueError, KeyError, RuntimeError, BadZipFile) as error:
            print(f"{sample.sample_id}: {error}", file=sys.stderr)
            destination.unlink(missing_ok=True)
            yield sample.sample_id, 0, 0.0, False, "read_error"
            continue
        result = clean_landmarks(xyz, present, score, video=sample.media == Media.VIDEO.value)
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


def parse_shard(value):
    try:
        index, count = map(int, value.split("/"))
        if not 0 <= index < count:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("expected i/N with 0 <= i < N") from None
    return index, count


def shard_report(path, index, count):
    return path.with_name(f"{path.stem}.shard-{index}-of-{count}{path.suffix}")


def merge_reports(path, samples, count):
    merged = {}
    for index in range(count):
        rows = read_csv(shard_report(path, index, count))
        expected = [sample.sample_id for sample in samples[index::count]]
        if [row["sample_id"] for row in rows] != expected:
            raise ValueError(f"Shard {index}/{count} does not cover its expected samples")
        for row in rows:
            sample_id = row["sample_id"]
            merged[sample_id] = (
                sample_id, int(row["n_frames"]), float(row["hand_ratio"]),
                {"True": True, "False": False}[row["keep"]], row["reason"],
            )
    return write_report(path, (merged[sample.sample_id] for sample in samples))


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
    parser.add_argument("--skip-existing", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--shard", type=parse_shard, metavar="i/N")
    modes.add_argument("--merge-reports", type=int, metavar="N")
    args = parser.parse_args()
    if args.merge_reports is not None and args.merge_reports < 1:
        parser.error("--merge-reports expects a positive shard count")
    if args.merge_reports is None and not args.model.is_file():
        parser.error(f"Model file not found: {args.model}. Pass --model PATH.")
    if args.report.resolve() in {args.manifest.resolve(), args.annotations.resolve()}:
        parser.error("--report must be separate from the input CSVs")

    try:
        samples = list(load_samples(args.manifest, args.annotations))
        if args.merge_reports is not None:
            total, kept = merge_reports(args.report, samples, args.merge_reports)
            print(f"Merged {total} samples: kept {kept}. Report: {args.report}")
            if not kept:
                parser.exit(1, "No samples kept. Check the landmark report and input paths.\n")
            return
        if args.shard:
            index, count = args.shard
            samples = samples[index::count]
            args.report = shard_report(args.report, index, count)
        sources = {sample.source for sample in samples}
        with ExitStack() as resources:
            archives = {}
            for source, path in ((Source.AZSLFS.value, args.zenodo), (Source.AZSLD.value, args.sentences)):
                if source in sources:
                    archives[source] = resources.enter_context(ZipFile(path))
            landmarker = resources.enter_context(make_landmarker(args.model)) if samples else None
            rows = process_samples(
                samples, landmarker, args.kaggle, archives, args.output,
                skip_existing=args.skip_existing,
            )
            total, kept = write_report(args.report, rows)
    except (ImportError, OSError, ValueError, KeyError, RuntimeError, BadZipFile) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Processed {total} samples: kept {kept}, dropped {total - kept}. Report: {args.report}")
    if not kept and args.shard is None:
        parser.exit(1, "No samples kept. Check the landmark report and input paths.\n")


if __name__ == "__main__":
    main()
