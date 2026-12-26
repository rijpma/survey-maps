"""Dataset checks and the shared zoom-14 settlement split."""

import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SETTLEMENTS = ROOT / "labelled" / "built-up-area"
SPLIT = ROOT / "experiments" / "settlement_split.csv"
FOLDERS = {"built-up-area": "built_only", "huts": "hut_only"}


def paired_records(root, target):
    records = {}
    for positive in (True, False):
        folder = root / (FOLDERS[target] + ("" if positive else "_nulls"))
        images = {p.name: p for p in (folder / "images").glob("*.png")}
        masks = {p.name: p for p in (folder / "masks").glob("*.png")}
        if not images or images.keys() != masks.keys():
            unmatched = sorted(images.keys() ^ masks.keys())
            raise ValueError(f"Empty or unpaired data in {folder}: {unmatched[:5]}")
        if not positive:
            names = (folder / "null_tiles.txt").read_text().splitlines()
            if sorted(names) != sorted(images):
                raise ValueError(f"Null manifest does not match images in {folder}")
        for name, image_path in images.items():
            if name in records:
                raise ValueError(f"Both positive and null for {target}: {name}")
            with Image.open(image_path) as image, Image.open(masks[name]) as mask:
                if image.size != (256, 256) or mask.size != image.size:
                    raise ValueError(f"Expected paired 256x256 tiles: {image_path}")
                image.verify()
                values = np.asarray(mask)
                if values.ndim != 2 or not np.isin(values, [0, 1, 255]).all():
                    raise ValueError(f"Expected binary mask: {masks[name]}")
                if bool(values.any()) != positive:
                    raise ValueError(f"Mask disagrees with folder: {masks[name]}")
            records[name] = dict(
                image_path=str(image_path),
                mask_path=str(masks[name]),
                file_name=name,
                has_object_mask=int(positive),
            )
    return records


def block(name):
    # Filenames carry XYZ y and the western longitude, rounded to five decimals.
    y, _, lon = Path(name).stem.replace("_lat_", " ").replace("_lon_", " ").split()
    x = round((float(lon) + 180) * 2**14 / 360)
    return x // 16, int(y) // 16


def make_split(datasets):
    """Choose entire blocks, balancing positive and negative counts for both targets."""
    groups = defaultdict(list)
    for name in sorted(set().union(*datasets.values())):
        groups[block(name)].append(name)
    strata = [
        {name for name, row in records.items() if row["has_object_mask"] == label}
        for records in datasets.values()
        for label in (0, 1)
    ]
    rng = random.Random(42)
    blocks = sorted(groups)
    best_error = float("inf")
    for _ in range(2000):
        sample = rng.sample(blocks, round(len(blocks) * 0.2))
        validation = {name for key in sample for name in groups[key]}
        error = sum(
            (len(validation & names) / len(names) - 0.2) ** 2 for names in strata
        )
        if error < best_error:
            best_error = error
            best = validation
    return {
        name: "validation" if name in best else "train"
        for names in groups.values()
        for name in names
    }


def write_split(datasets, path):
    split = make_split(datasets)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file_name", "split", *datasets])
        for name in sorted(split):
            labels = [
                records.get(name, {}).get("has_object_mask", "")
                for records in datasets.values()
            ]
            writer.writerow([name, split[name], *labels])


def settlement_split(target, root=SETTLEMENTS, path=SPLIT):
    records = paired_records(root, target)
    folds = {"train": [], "validation": []}
    blocks = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            name, fold = row["file_name"], row["split"]
            if fold not in folds or blocks.setdefault(block(name), fold) != fold:
                raise ValueError(f"Invalid or leaking split at {name}")
            if row[target] == "":
                continue  # Not reviewed for this target.
            record = records.pop(name, None)
            if record is None or str(record["has_object_mask"]) != row[target]:
                raise ValueError(f"{target} data disagree with {path}: {name}")
            folds[fold].append(record)
    if records or any(
        {r["has_object_mask"] for r in rows} != {0, 1} for rows in folds.values()
    ):
        raise ValueError(f"Incomplete {target} split: {path}")
    return folds["train"], folds["validation"]


if __name__ == "__main__":
    write_split({t: paired_records(SETTLEMENTS, t) for t in FOLDERS}, SPLIT)
