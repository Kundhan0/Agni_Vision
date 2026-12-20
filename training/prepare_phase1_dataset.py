#!/usr/bin/env python3
"""
prepare_phase1_dataset.py
Reproducibly prepares the merged 4-class Phase 1 dataset (person, forklift, hardhat, no_hardhat)
from ../agni-vision-data without modifying original datasets.

Checks and enforces:
1. Bounding-box validity and image dimensions.
2. Strict class mapping consistency (drops unsupported classes like safety_gloves / industrial_vehicle).
3. Cross-dataset perceptual hash (pHash) deduplication prior to splitting.
4. Deterministic, stratified-by-source train/val/test splits (70/15/15) with zero overlap.
"""

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
import imagehash
import yaml
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = (BASE_DIR.parent / "agni-vision-data").resolve()
MAPPING_CFG = BASE_DIR / "configs" / "phase1_class_mapping.yaml"
OUT_DATASET_DIR = BASE_DIR / "runs" / "phase1_dataset"
OUT_YAML = BASE_DIR / "configs" / "phase1_dataset.yaml"
AUDIT_JSON = BASE_DIR / "reports" / "phase1_dataset_audit.json"


def main():
    with open(MAPPING_CFG, "r") as f:
        mcfg = yaml.safe_load(f)

    target_classes = {int(k): v for k, v in mcfg["target_classes"].items()}
    id_map = {int(k): int(v) for k, v in mcfg["source_id_to_phase1_id"].items()}
    sources = mcfg["included_sources"]

    seen_phash = {}
    duplicates_removed = []
    dropped_boxes = Counter()
    kept_boxes = Counter()
    empty_after_filter = 0
    corrupt_images = 0
    records_by_source = defaultdict(list)

    for src in sources:
        task, name = src["task"], src["name"]
        ds_dir = DATA_ROOT / "datasets" / "processed" / task / name
        img_dir = ds_dir / "images"
        lbl_dir = ds_dir / "labels"

        for img_path in sorted(img_dir.glob("*")):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue

            # Validate image & compute pHash
            try:
                with Image.open(img_path) as im:
                    w_px, h_px = im.size
                    if w_px < 32 or h_px < 32:
                        corrupt_images += 1
                        continue
                    ph = str(imagehash.phash(im, hash_size=8))
            except Exception:
                corrupt_images += 1
                continue

            if ph in seen_phash:
                duplicates_removed.append({
                    "dropped": f"{task}/{name}/{img_path.name}",
                    "kept": seen_phash[ph],
                })
                continue

            # Filter and remap bounding boxes
            remapped_lines = []
            for raw_line in lbl_path.read_text().splitlines():
                parts = raw_line.strip().split()
                if len(parts) != 5:
                    dropped_boxes["malformed"] += 1
                    continue
                src_cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    dropped_boxes["invalid_coords"] += 1
                    continue
                if src_cid not in id_map:
                    dropped_boxes[f"unsupported_class_{src_cid}"] += 1
                    continue
                new_cid = id_map[src_cid]
                remapped_lines.append(f"{new_cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            if not remapped_lines:
                empty_after_filter += 1
                continue

            seen_phash[ph] = f"{task}/{name}/{img_path.name}"
            for l in remapped_lines:
                cid = int(l.split()[0])
                kept_boxes[target_classes[cid]] += 1

            records_by_source[name].append({
                "source": name,
                "task": task,
                "img_path": img_path,
                "labels": remapped_lines,
                "phash": ph,
            })

    # Clean output directory & create deterministic stratified splits (70/15/15)
    if OUT_DATASET_DIR.exists():
        import shutil
        shutil.rmtree(OUT_DATASET_DIR)

    for sp in ("train", "val", "test"):
        (OUT_DATASET_DIR / sp / "images").mkdir(parents=True, exist_ok=True)
        (OUT_DATASET_DIR / sp / "labels").mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    split_counts = Counter()
    per_source_splits = {}
    split_phashes = defaultdict(set)
    manifest_rows = []

    for src_name, items in sorted(records_by_source.items()):
        rng.shuffle(items)
        n = len(items)
        n_tr = int(n * 0.70)
        n_va = int(n * 0.15)
        buckets = {
            "train": items[:n_tr],
            "val": items[n_tr:n_tr + n_va],
            "test": items[n_tr + n_va:],
        }
        per_source_splits[src_name] = {k: len(v) for k, v in buckets.items()}

        for sp, sp_items in buckets.items():
            for idx, item in enumerate(sp_items):
                uid = f"{src_name}__{item['img_path'].stem}"
                dst_img = OUT_DATASET_DIR / sp / "images" / f"{uid}{item['img_path'].suffix}"
                dst_lbl = OUT_DATASET_DIR / sp / "labels" / f"{uid}.txt"
                os.symlink(item["img_path"], dst_img)
                dst_lbl.write_text("\n".join(item["labels"]) + "\n")
                split_counts[sp] += 1
                split_phashes[sp].add(item["phash"])
                manifest_rows.append({"split": sp, "source": src_name, "uid": uid})

    # Verify zero cross-split leakage
    leaks = {
        "train_val": len(split_phashes["train"] & split_phashes["val"]),
        "train_test": len(split_phashes["train"] & split_phashes["test"]),
        "val_test": len(split_phashes["val"] & split_phashes["test"]),
    }
    assert all(v == 0 for v in leaks.values()), f"Leakage found: {leaks}"

    # Write dataset YAML
    ds_yaml = {
        "path": str(OUT_DATASET_DIR.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": target_classes,
    }
    with open(OUT_YAML, "w") as f:
        yaml.safe_dump(ds_yaml, f, sort_keys=False)

    # Save per-source test file list for granular evaluation
    test_sources_dir = OUT_DATASET_DIR / "test_by_source"
    test_sources_dir.mkdir(parents=True, exist_ok=True)
    for src_name in records_by_source:
        src_test_imgs = sorted((OUT_DATASET_DIR / "test" / "images").glob(f"{src_name}__*"))
        (test_sources_dir / f"{src_name}.txt").write_text("\n".join(str(p) for p in src_test_imgs) + "\n")

    audit = {
        "target_classes": target_classes,
        "total_clean_images": sum(split_counts.values()),
        "split_counts": dict(split_counts),
        "per_source_splits": per_source_splits,
        "kept_boxes": dict(kept_boxes),
        "dropped_boxes": dict(dropped_boxes),
        "duplicates_removed": len(duplicates_removed),
        "corrupt_images": corrupt_images,
        "empty_after_filter": empty_after_filter,
        "cross_split_phash_leaks": leaks,
    }
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
