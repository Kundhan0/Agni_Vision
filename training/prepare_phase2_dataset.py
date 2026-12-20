#!/usr/bin/env python3
"""
prepare_phase2_dataset.py
Reproducibly prepares the Phase 2 10-class dataset without modifying original raw datasets.

Sources:
1. coco_val2017_person (processed detection) -> person
2. hf_forklift_detection (processed detection) -> person, forklift
3. hf_hard_hat_detection (processed ppe) -> hardhat, no_hardhat
4. hf_construction_safety (raw annotations.jsonl) -> person, hardhat, no_hardhat, safety_vest, no_safety_vest, safety_gloves, safety_boots, industrial_vehicle, machinery
5. libreyolo_construction_safety (raw YOLO) -> person, hardhat, no_hardhat, safety_vest, no_safety_vest
6. hf_ppe_detection_51ddhesh (raw YOLO) -> hardhat, safety_vest, safety_gloves, safety_boots
7. hf_industrial_static_cameras (raw parquet, subsampled 1/10 frames, video-level split) -> person

Enforces bounding-box validation, cross-corpus pHash deduplication, and zero split leakage.
"""

import io
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
import imagehash
import pyarrow.parquet as pq
import yaml
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_ROOT = (BASE_DIR.parent / "agni-vision-data").resolve()
MAPPING_CFG = BASE_DIR / "configs" / "phase2_class_mapping.yaml"
OUT_DATASET_DIR = BASE_DIR / "runs" / "phase2_dataset"
OUT_YAML = BASE_DIR / "configs" / "phase2_dataset.yaml"
AUDIT_JSON = BASE_DIR / "reports" / "phase2_dataset_audit.json"

NAME_TO_ID = {
    "person": 0,
    "hardhat": 1,
    "helmet": 1,
    "no_hardhat": 2,
    "no-hardhat": 2,
    "no-helmet": 2,
    "safety_vest": 3,
    "safety vest": 3,
    "vest": 3,
    "no_safety_vest": 4,
    "no-safety vest": 4,
    "no-vest": 4,
    "safety_gloves": 5,
    "gloves": 5,
    "safety_boots": 6,
    "safety_shoe": 6,
    "safety shoes": 6,
    "forklift": 7,
    "industrial_vehicle": 8,
    "wheel loader": 8,
    "dump truck": 8,
    "truck": 8,
    "mini-van": 8,
    "machinery": 9,
    "excavators": 9,
}


def materialize_static_cameras(out_proc: Path) -> dict[str, list[dict]]:
    """Extracts 1 in 10 frames from MIT-licensed IndustrialDetectionStaticCameras with video-level splits."""
    raw_dir = DATA_ROOT / "datasets" / "raw" / "industrial_safety" / "hf_industrial_static_cameras" / "data"
    img_out = out_proc / "images"
    lbl_out = out_proc / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    video_split_map = {
        "video1": "train",
        "video2": "train",
        "video3": "train",
        "video4": "val",
        "video5": "test",
    }
    records = defaultdict(list)

    for pf in sorted(raw_dir.glob("*.parquet")):
        vname = pf.name.split("-")[0]
        target_split = video_split_map[vname]
        table = pq.read_table(pf)
        imgs_col = table["image"].to_pylist()
        lbls_col = table["labels"].to_pylist()

        for idx in range(0, len(imgs_col), 10):
            im_bytes = imgs_col[idx]["bytes"]
            im = Image.open(io.BytesIO(im_bytes)).convert("RGB")
            w, h = im.size
            if w < 32 or h < 32:
                continue
            labels = lbls_col[idx]
            lines = []
            for ot, x1, y1, x2, y2 in zip(
                labels["object_type"], labels["left"], labels["top"], labels["right"], labels["bottom"]
            ):
                if ot != "person":
                    continue
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 1 or bh <= 1:
                    continue
                xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                wn = max(0.0, min(1.0, bw / w))
                hn = max(0.0, min(1.0, bh / h))
                lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            if not lines:
                continue
            fname = f"{vname}_{idx:05d}.jpg"
            fpath = img_out / fname
            lpath = lbl_out / f"{vname}_{idx:05d}.txt"
            if not fpath.exists():
                im.save(fpath, format="JPEG", quality=92)
            lpath.write_text("\n".join(lines) + "\n")
            records[target_split].append({"img_path": fpath, "lines": lines, "source": "hf_industrial_static_cameras"})
    return records


def collect_yolo_processed(source_name: str, task: str, src_id_to_name: dict[int, str]) -> list[dict]:
    ds_dir = DATA_ROOT / "datasets" / "processed" / task / source_name
    items = []
    for img_p in sorted((ds_dir / "images").glob("*")):
        lbl_p = ds_dir / "labels" / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        lines = []
        for raw in lbl_p.read_text().splitlines():
            parts = raw.strip().split()
            if len(parts) != 5:
                continue
            cname = src_id_to_name.get(int(parts[0]), "").lower()
            if cname not in NAME_TO_ID:
                continue
            xc, yc, bw, bh = map(float, parts[1:])
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                continue
            lines.append(f"{NAME_TO_ID[cname]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        if lines:
            items.append({"img_path": img_p, "lines": lines, "source": source_name})
    return items


def collect_raw_yolo_dir(source_name: str, raw_root: Path) -> list[dict]:
    cfg = yaml.safe_load((raw_root / "data.yaml").read_text())
    names = cfg["names"]
    items = []
    for sp in ("train", "valid", "val", "test"):
        img_dir = raw_root / sp / "images"
        lbl_dir = raw_root / sp / "labels"
        if not img_dir.exists():
            continue
        for img_p in sorted(img_dir.glob("*")):
            if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            lines = []
            for raw in lbl_p.read_text().splitlines():
                parts = raw.strip().split()
                if len(parts) != 5:
                    continue
                cname = names[int(parts[0])].strip().lower()
                if cname not in NAME_TO_ID:
                    continue
                xc, yc, bw, bh = map(float, parts[1:])
                if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                    continue
                lines.append(f"{NAME_TO_ID[cname]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            if lines:
                items.append({"img_path": img_p, "lines": lines, "source": source_name})
    return items


def collect_construction_safety_raw() -> list[dict]:
    raw_dir = DATA_ROOT / "datasets" / "raw" / "industrial_safety" / "hf_construction_safety"
    ann_file = raw_dir / "annotations.jsonl"
    img_dir = raw_dir / "images"
    items = []
    with open(ann_file, "r") as f:
        for line in f:
            rec = json.loads(line)
            img_p = img_dir / rec["file_name"]
            if not img_p.exists():
                continue
            w, h = rec["width"], rec["height"]
            lines = []
            for cat, bbox in zip(rec["objects"]["category"], rec["objects"]["bbox"]):
                cname = cat.strip().lower()
                if cname not in NAME_TO_ID or len(bbox) != 4:
                    continue
                x, y, bw, bh = bbox
                if bw <= 0 or bh <= 0:
                    continue
                xc = max(0.0, min(1.0, (x + bw / 2.0) / w))
                yc = max(0.0, min(1.0, (y + bh / 2.0) / h))
                wn = max(0.0, min(1.0, bw / w))
                hn = max(0.0, min(1.0, bh / h))
                lines.append(f"{NAME_TO_ID[cname]} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            if lines:
                items.append({"img_path": img_p, "lines": lines, "source": "hf_construction_safety"})
    return items


def main():
    with open(MAPPING_CFG, "r") as f:
        mcfg = yaml.safe_load(f)
    target_classes = {int(k): v for k, v in mcfg["target_classes"].items()}
    with open(DATA_ROOT / "config" / "class_mapping.yaml", "r") as f:
        orig_14_names = {int(k): v for k, v in yaml.safe_load(f)["unified_classes"].items()}

    raw_items = []
    raw_items.extend(collect_yolo_processed("coco_val2017_person", "detection", orig_14_names))
    raw_items.extend(collect_yolo_processed("hf_forklift_detection", "detection", orig_14_names))
    raw_items.extend(collect_yolo_processed("hf_hard_hat_detection", "ppe", orig_14_names))
    raw_items.extend(collect_construction_safety_raw())
    raw_items.extend(collect_raw_yolo_dir(
        "libreyolo_construction_safety",
        DATA_ROOT / "datasets" / "raw" / "ppe" / "libreyolo_construction_safety",
    ))
    raw_items.extend(collect_raw_yolo_dir(
        "hf_ppe_detection_51ddhesh",
        DATA_ROOT / "datasets" / "raw" / "ppe" / "hf_ppe_detection_51ddhesh",
    ))

    # Materialize video-split static industrial CCTV
    static_proc_dir = DATA_ROOT / "datasets" / "processed" / "detection" / "hf_industrial_static_cameras"
    static_splits = materialize_static_cameras(static_proc_dir)

    # Deduplicate across the ENTIRE corpus (image-based + static CCTV) via pHash
    seen_phash = {}
    dups = 0
    corrupt = 0
    clean_by_source = defaultdict(list)

    def _register(item: dict, forced_split: str | None = None):
        nonlocal dups, corrupt
        try:
            with Image.open(item["img_path"]) as im:
                if im.width < 32 or im.height < 32:
                    corrupt += 1
                    return
                ph = str(imagehash.phash(im, hash_size=8))
        except Exception:
            corrupt += 1
            return
        if ph in seen_phash:
            dups += 1
            return
        seen_phash[ph] = f"{item['source']}/{item['img_path'].name}"
        item["phash"] = ph
        item["forced_split"] = forced_split
        clean_by_source[item["source"]].append(item)

    for it in raw_items:
        _register(it, None)
    for sp, sp_items in static_splits.items():
        for it in sp_items:
            _register(it, sp)

    if OUT_DATASET_DIR.exists():
        shutil.rmtree(OUT_DATASET_DIR)
    for sp in ("train", "val", "test"):
        (OUT_DATASET_DIR / sp / "images").mkdir(parents=True, exist_ok=True)
        (OUT_DATASET_DIR / sp / "labels").mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    split_counts = Counter()
    per_source_splits = {}
    split_phashes = defaultdict(set)
    kept_boxes = Counter()

    for src_name, items in sorted(clean_by_source.items()):
        if items[0]["forced_split"] is not None:
            buckets = {"train": [], "val": [], "test": []}
            for it in items:
                buckets[it["forced_split"]].append(it)
        else:
            rng.shuffle(items)
            n = len(items)
            n_tr = int(n * 0.70)
            n_va = int(n * 0.15)
            buckets = {"train": items[:n_tr], "val": items[n_tr:n_tr + n_va], "test": items[n_tr + n_va:]}

        per_source_splits[src_name] = {k: len(v) for k, v in buckets.items()}
        for sp, sp_items in buckets.items():
            for idx, it in enumerate(sp_items):
                uid = f"{src_name}__{it['img_path'].stem}_{idx}"
                dst_img = OUT_DATASET_DIR / sp / "images" / f"{uid}{it['img_path'].suffix}"
                dst_lbl = OUT_DATASET_DIR / sp / "labels" / f"{uid}.txt"
                os.symlink(it["img_path"], dst_img)
                dst_lbl.write_text("\n".join(it["lines"]) + "\n")
                split_counts[sp] += 1
                split_phashes[sp].add(it["phash"])
                for l in it["lines"]:
                    kept_boxes[target_classes[int(l.split()[0])]] += 1

    leaks = {
        "train_val": len(split_phashes["train"] & split_phashes["val"]),
        "train_test": len(split_phashes["train"] & split_phashes["test"]),
        "val_test": len(split_phashes["val"] & split_phashes["test"]),
    }
    assert all(v == 0 for v in leaks.values()), f"Leakage detected: {leaks}"

    with open(OUT_YAML, "w") as f:
        yaml.safe_dump({
            "path": str(OUT_DATASET_DIR.resolve()),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "names": target_classes,
        }, f, sort_keys=False)

    test_sources_dir = OUT_DATASET_DIR / "test_by_source"
    test_sources_dir.mkdir(parents=True, exist_ok=True)
    for src_name in clean_by_source:
        src_imgs = sorted((OUT_DATASET_DIR / "test" / "images").glob(f"{src_name}__*"))
        (test_sources_dir / f"{src_name}.txt").write_text("\n".join(str(p) for p in src_imgs) + "\n")

    audit = {
        "target_classes": target_classes,
        "total_clean_images": sum(split_counts.values()),
        "split_counts": dict(split_counts),
        "per_source_splits": per_source_splits,
        "kept_boxes": dict(kept_boxes),
        "duplicates_removed": dups,
        "corrupt_images": corrupt,
        "cross_split_phash_leaks": leaks,
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
