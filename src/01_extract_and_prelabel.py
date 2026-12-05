#!/usr/bin/env python3
"""Extrai frames dos MP4 e gera o dataset YOLO com 3 classes.

Vídeos em data/raw_videos/{train,val,test_principal}. A pré-rotulagem usa
YOLO11s com pesos COCO, só nas classes 2, 3, 5 e 7, e grava o id local:

    COCO 2 car        -> 0 carro
    COCO 3 motorcycle -> 1 moto
    COCO 5 bus        -> 2 pesado
    COCO 7 truck      -> 2 pesado

person (0) não entra, para não rotular o Jason nem pedestres.
Frames sem veículo são preservados dentro da faixa de 10% a 15% quando
o vídeo oferece negativos suficientes.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from utils.doc_writer import append_progress, load_config, log, prepare_yolo, resolve_path, resolve_weights
from utils.traffic_logic import COCO_VEHICLE_IDS, assert_taxonomy

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
SPLIT_DIRS = {"train": "train", "val": "val", "test": "test_principal"}
DATASET_SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extrai frames e pré-rotula veículos (carro, moto, pesado) com YOLO11s COCO."
    )
    parser.add_argument("--config", default="config.yaml", help="Caminho do config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Lista vídeos e a amostragem, sem gravar frames nem rodar YOLO")
    parser.add_argument("--self-test", action="store_true", help="Testa amostragem e remapeamento, sem GPU e sem vídeos")
    return parser.parse_args()


def sanitize_stem(name: str) -> str:
    cleaned = []
    for char in name:
        if char.isalnum() or char in {"-", "_"}:
            cleaned.append(char)
        else:
            cleaned.append("_")
    stem = "".join(cleaned).strip("_")
    return stem.replace("__", "_") or "video"


def uniform_positions(n_items: int, k: int) -> list[int]:
    import numpy as np

    if n_items <= 0 or k <= 0:
        return []
    if k >= n_items:
        return list(range(n_items))
    raw = [int(round(float(value))) for value in np.linspace(0, n_items - 1, k)]
    used: set[int] = set()
    picked: list[int] = []
    for idx in raw:
        if 0 <= idx < n_items and idx not in used:
            used.add(idx)
            picked.append(idx)
            continue
        found = None
        for delta in range(1, n_items):
            for cand in (idx - delta, idx + delta):
                if 0 <= cand < n_items and cand not in used:
                    found = cand
                    break
            if found is not None:
                break
        if found is None:
            break
        used.add(found)
        picked.append(found)
    return sorted(picked)


def composition(n_pos_available: int, n_neg_available: int, target: int, neg_min: float, neg_max: float) -> tuple[int, int, str]:
    """Escolhe quantos positivos e negativos cabem no alvo e na faixa de background."""
    if n_pos_available + n_neg_available <= 0 or target <= 0:
        return 0, 0, "vazio"
    mid = (neg_min + neg_max) / 2.0
    n_neg = min(n_neg_available, int(round(target * mid)))
    n_pos = min(n_pos_available, max(0, target - n_neg))
    while n_neg < n_neg_available and (n_pos + n_neg) < target:
        new_total = n_pos + n_neg + 1
        ratio = (n_neg + 1) / new_total
        if n_pos == 0 or ratio <= neg_max + 1e-9:
            n_neg += 1
        else:
            break
    while n_pos + n_neg > 0 and n_neg > 0 and (n_neg / (n_pos + n_neg)) > neg_max + 1e-9:
        n_neg -= 1
    notes = []
    total = n_pos + n_neg
    if total < target:
        notes.append("abaixo_do_alvo")
    ratio = (n_neg / total) if total else 0.0
    if ratio + 1e-9 < neg_min:
        notes.append("poucos_negativos")
    if ratio - 1e-9 > neg_max:
        notes.append("muitos_negativos")
    return n_pos, n_neg, ",".join(notes) if notes else "ok"


def largest_remainder(available: dict[str, int], total: int) -> dict[str, int]:
    import numpy as np

    keys = list(available)
    cap = {key: max(0, int(available[key])) for key in keys}
    if total <= 0 or not keys:
        return {key: 0 for key in keys}
    if sum(cap.values()) <= total:
        return cap
    weight_sum = sum(cap.values())
    raw = {key: (total * cap[key] / weight_sum) if weight_sum else 0.0 for key in keys}
    floors = {key: min(cap[key], int(np.floor(raw[key]))) for key in keys}
    remaining = total - sum(floors.values())
    order = sorted(keys, key=lambda key: (raw[key] - np.floor(raw[key]), cap[key]), reverse=True)
    for key in order:
        if remaining <= 0:
            break
        if floors[key] < cap[key]:
            floors[key] += 1
            remaining -= 1
    if remaining > 0:
        for key in order:
            while remaining > 0 and floors[key] < cap[key]:
                floors[key] += 1
                remaining -= 1
    return floors


def allocate(groups: dict[str, dict[str, list]], n_pos: int, n_neg: int, seed: int) -> list[dict]:
    import numpy as np

    rng = np.random.default_rng(seed)
    videos = sorted(groups)
    pos_take = largest_remainder({video: len(groups[video]["pos"]) for video in videos}, n_pos)
    neg_take = largest_remainder({video: len(groups[video]["neg"]) for video in videos}, n_neg)
    chosen = []
    for video in videos:
        positives = list(groups[video]["pos"])
        negatives = list(groups[video]["neg"])
        rng.shuffle(positives)
        rng.shuffle(negatives)
        chosen.extend(positives[: pos_take[video]])
        chosen.extend(negatives[: neg_take[video]])
    return chosen


def select_train_val(records: list[dict], target: int, neg_min: float, neg_max: float, seed: int) -> tuple[list[dict], str]:
    groups: dict[str, dict[str, list]] = {}
    for record in records:
        bucket = groups.setdefault(record["source_video"], {"pos": [], "neg": []})
        bucket["pos" if not record["is_negative"] else "neg"].append(record)
    n_pos = sum(len(group["pos"]) for group in groups.values())
    n_neg = sum(len(group["neg"]) for group in groups.values())
    take_pos, take_neg, note = composition(n_pos, n_neg, target, neg_min, neg_max)
    return allocate(groups, take_pos, take_neg, seed), note


def rebalance_uniform(selected: list[dict], pool: list[dict], neg_min: float, neg_max: float, seed: int) -> tuple[list[dict], str]:
    import numpy as np

    if not selected:
        return [], "vazio"
    k = len(selected)
    lo = int(np.ceil(neg_min * k - 1e-9))
    hi = int(np.floor(neg_max * k + 1e-9))
    desired = int(round(k * ((neg_min + neg_max) / 2.0)))
    if lo <= hi:
        desired = min(max(desired, lo), hi)
    desired = min(desired, k)
    rng = np.random.default_rng(seed)
    selected = list(selected)
    sel_idx = {item["frame_index"] for item in selected}
    unused_neg = [item for item in pool if item["is_negative"] and item["frame_index"] not in sel_idx]
    unused_pos = [item for item in pool if (not item["is_negative"]) and item["frame_index"] not in sel_idx]
    rng.shuffle(unused_neg)
    rng.shuffle(unused_pos)

    def current_neg() -> list[dict]:
        return [item for item in selected if item["is_negative"]]

    def current_pos() -> list[dict]:
        return [item for item in selected if not item["is_negative"]]

    while len(current_neg()) < desired and unused_neg and current_pos():
        take = unused_neg.pop()
        give = current_pos()[-1]
        selected.remove(give)
        selected.append(take)
    while len(current_neg()) > desired and unused_pos and current_neg():
        take = unused_pos.pop()
        give = current_neg()[-1]
        selected.remove(give)
        selected.append(take)
    ratio = len(current_neg()) / len(selected)
    note = "ok"
    if ratio + 1e-9 < neg_min:
        note = "poucos_negativos"
    elif ratio - 1e-9 > neg_max:
        note = "muitos_negativos"
    return selected, note


def select_test(records: list[dict], per_video: int, neg_min: float, neg_max: float, seed: int) -> tuple[list[dict], str]:
    groups: dict[str, list] = {}
    for record in records:
        groups.setdefault(record["source_video"], []).append(record)
    chosen = []
    notes = []
    for offset, video in enumerate(sorted(groups)):
        pool = sorted(groups[video], key=lambda item: item["frame_index"])
        positions = uniform_positions(len(pool), per_video)
        picked = [pool[index] for index in positions]
        balanced, note = rebalance_uniform(picked, pool, neg_min, neg_max, seed + offset)
        chosen.extend(balanced)
        notes.append(f"{video}:{note}:{len(balanced)}")
    return chosen, ";".join(notes)


def yolo_line(class_id: int, xyxy, width: int, height: int) -> str | None:
    x1, y1, x2, y2 = [float(value) for value in xyxy]
    box_w = max(0.0, x2 - x1) / float(width)
    box_h = max(0.0, y2 - y1) / float(height)
    xc = ((x1 + x2) / 2.0) / float(width)
    yc = ((y1 + y2) / 2.0) / float(height)
    xc = min(max(xc, 0.0), 1.0)
    yc = min(max(yc, 0.0), 1.0)
    box_w = min(max(box_w, 0.0), 1.0)
    box_h = min(max(box_h, 0.0), 1.0)
    if box_w < 1e-4 or box_h < 1e-4:
        return None
    if xc - box_w / 2.0 < 0:
        box_w = xc * 2.0
    if yc - box_h / 2.0 < 0:
        box_h = yc * 2.0
    if xc + box_w / 2.0 > 1:
        box_w = (1.0 - xc) * 2.0
    if yc + box_h / 2.0 > 1:
        box_h = (1.0 - yc) * 2.0
    if box_w < 1e-4 or box_h < 1e-4:
        return None
    return f"{class_id} {xc:.6f} {yc:.6f} {box_w:.6f} {box_h:.6f}"


def discover_videos(raw_root: Path) -> dict[str, list[Path]]:
    found = {split: [] for split in DATASET_SPLITS}
    if not raw_root.exists():
        return found
    for split, folder in SPLIT_DIRS.items():
        directory = raw_root / folder
        if not directory.exists():
            continue
        videos = [path for path in sorted(directory.rglob("*")) if path.is_file() and path.suffix.lower() in VIDEO_EXTS]
        found[split] = videos
    return found


def probe_video(path: Path) -> dict:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return {"fps": 0.0, "frames": 0, "width": 0, "height": 0}
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    return {"fps": fps, "frames": frames, "width": width, "height": height}


def extract_candidates(video: Path, split: str, target_fps: float, jpeg_quality: int, dest_root: Path, raw_root: Path) -> list[dict]:
    import cv2

    meta = probe_video(video)
    fps = meta["fps"] if meta["fps"] > 1e-3 else 30.0
    step = max(1, int(round(fps / float(target_fps))))
    origin = video.relative_to(raw_root).as_posix()
    stem = sanitize_stem(video.stem)
    origin_dir = SPLIT_DIRS[split]
    out_dir = dest_root / split
    out_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Não foi possível abrir {video}")
    saved = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            filename = f"{origin_dir}__{stem}__f{index:06d}.jpg"
            image_path = out_dir / filename
            if not cv2.imwrite(str(image_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]):
                raise RuntimeError(f"Falha ao gravar {image_path}")
            saved.append(
                {
                    "split": split,
                    "source_video": origin,
                    "origin_dir": origin_dir,
                    "frame_index": index,
                    "time_s": index / fps,
                    "image_raw": str(image_path),
                    "filename": filename,
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                }
            )
        index += 1
    capture.release()
    log(f"  {origin}: {len(saved)} frames candidatos (step={step}, fps={fps:.3f})")
    return saved


def prelabel(records: list[dict], cfg: dict, mapping: dict[int, int]) -> None:
    import torch
    from ultralytics import YOLO

    if not records:
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA indisponível no container. A pré-rotulagem exige a GPU.")
    prepare_yolo()
    extraction = cfg["extraction"]
    weights = resolve_weights(extraction["prelabel_model"])
    log(f"Pré-rotulagem com {weights.name} em {len(records)} frames (device 0).")
    model = YOLO(str(weights))
    # Uma lista com todos os frames abre cada JPEG ao mesmo tempo e estoura
    # o limite de arquivos (Errno 24). Lotes de 64 ficam bem abaixo disso.
    batch_size = 64
    results = []
    total = len(records)
    for start in range(0, total, batch_size):
        chunk = records[start : start + batch_size]
        batch = list(
            model.predict(
                source=[record["image_raw"] for record in chunk],
                conf=float(extraction["prelabel_conf"]),
                iou=float(extraction["prelabel_iou"]),
                imgsz=int(extraction["imgsz"]),
                device=0,
                classes=COCO_VEHICLE_IDS,
                stream=True,
                verbose=False,
            )
        )
        if len(batch) != len(chunk):
            raise RuntimeError(f"YOLO devolveu {len(batch)} resultados para {len(chunk)} frames.")
        results.extend(batch)
        log(f"  pré-rotulagem {min(start + batch_size, total)}/{total}")
    if len(results) != len(records):
        raise RuntimeError(f"YOLO devolveu {len(results)} resultados para {len(records)} frames.")
    counts = {0: 0, 1: 0, 2: 0}
    for record, result in zip(records, results):
        lines = []
        local_counts = {0: 0, 1: 0, 2: 0}
        boxes = result.boxes
        width = int(record["width"])
        height = int(record["height"])
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            for box, coco_id in zip(xyxy, classes):
                local_id = mapping.get(int(coco_id))
                if local_id is None:
                    continue
                line = yolo_line(local_id, box, width, height)
                if line is None:
                    continue
                lines.append(line)
                local_counts[local_id] += 1
                counts[local_id] += 1
        label_path = Path(record["image_raw"]).with_suffix(".txt")
        label_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        record["label_raw"] = str(label_path)
        record["n_boxes"] = len(lines)
        record["is_negative"] = len(lines) == 0
        record["n_carro"] = local_counts[0]
        record["n_moto"] = local_counts[1]
        record["n_pesado"] = local_counts[2]
    log(
        "Instâncias pré-rotuladas nos candidatos: "
        f"carro={counts[0]}, moto={counts[1]}, pesado={counts[2]}"
    )


def reset_split(dataset: Path, split: str) -> None:
    for kind, suffixes in (("images", {".jpg", ".jpeg", ".png"}), ("labels", {".txt"})):
        folder = dataset / kind / split
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in suffixes:
                path.unlink()


def publish(records: list[dict], dataset: Path) -> None:
    for record in records:
        split = record["split"]
        image_dest = dataset / "images" / split / record["filename"]
        label_dest = dataset / "labels" / split / (Path(record["filename"]).stem + ".txt")
        image_dest.parent.mkdir(parents=True, exist_ok=True)
        label_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(record["image_raw"], image_dest)
        source_label = Path(record["label_raw"])
        if source_label.exists():
            shutil.copy2(source_label, label_dest)
        else:
            label_dest.write_text("", encoding="utf-8")


def write_manifest(records: list[dict], dataset: Path) -> None:
    import pandas as pd

    rows = []
    for record in sorted(records, key=lambda item: (item["split"], item["source_video"], item["frame_index"])):
        rows.append(
            {
                "filename": record["filename"],
                "split": record["split"],
                "source_video": record["source_video"],
                "origin_dir": record["origin_dir"],
                "frame_index": record["frame_index"],
                "time_s": round(float(record["time_s"]), 4),
                "n_boxes": int(record["n_boxes"]),
                "is_negative": bool(record["is_negative"]),
                "n_carro": int(record["n_carro"]),
                "n_moto": int(record["n_moto"]),
                "n_pesado": int(record["n_pesado"]),
            }
        )
    frame = pd.DataFrame(rows)
    dest = dataset / "manifest.csv"
    frame.to_csv(dest, index=False)


def write_data_yaml(dataset: Path) -> None:
    import yaml

    payload = {
        "path": str(dataset.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "carro", 1: "moto", 2: "pesado"},
    }
    text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    (dataset / "data.yaml").write_text(text, encoding="utf-8")


def write_candidate_index(records: list[dict], kept_keys: set[tuple], dest: Path) -> None:
    import pandas as pd

    rows = []
    for record in records:
        key = (record["split"], record["source_video"], record["frame_index"])
        rows.append(
            {
                "split": record["split"],
                "source_video": record["source_video"],
                "frame_index": record["frame_index"],
                "time_s": round(float(record["time_s"]), 4),
                "n_boxes": int(record.get("n_boxes", 0)),
                "is_negative": bool(record.get("is_negative", False)),
                "kept": key in kept_keys,
            }
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest, index=False)


def summarize(kept: list[dict], notes: dict[str, str]) -> str:
    lines = []
    for split in DATASET_SPLITS:
        subset = [item for item in kept if item["split"] == split]
        negatives = sum(1 for item in subset if item["is_negative"])
        ratio = (negatives / len(subset)) if subset else 0.0
        lines.append(
            f"{split}: {len(subset)} frames, background {negatives} ({ratio:.1%}), seleção {notes.get(split, '—')}"
        )
    return "\n".join(lines)


def self_test() -> None:
    records = []
    for video_index, n_pos, n_neg in ((0, 400, 80), (1, 200, 40)):
        source = f"train/cruzamento_{video_index}.mp4"
        for frame in range(n_pos):
            records.append({"source_video": source, "frame_index": frame, "is_negative": False, "split": "train"})
        for frame in range(n_pos, n_pos + n_neg):
            records.append({"source_video": source, "frame_index": frame, "is_negative": True, "split": "train"})
    chosen, note = select_train_val(records, 320, 0.10, 0.15, 42)
    negatives = sum(1 for item in chosen if item["is_negative"])
    assert len(chosen) == 320, len(chosen)
    assert 0.10 - 1e-9 <= negatives / len(chosen) <= 0.15 + 1e-9, (negatives, note)
    again, _ = select_train_val(records, 320, 0.10, 0.15, 42)
    assert [(item["source_video"], item["frame_index"]) for item in chosen] == [
        (item["source_video"], item["frame_index"]) for item in again
    ]
    scarce = [{"source_video": "train/a.mp4", "frame_index": i, "is_negative": False} for i in range(10)]
    take_pos, take_neg, scarce_note = composition(10, 0, 320, 0.10, 0.15)
    assert (take_pos, take_neg) == (10, 0), (take_pos, take_neg, scarce_note)
    positions = uniform_positions(315, 18)
    assert len(positions) == 18 and positions[0] == 0 and positions[-1] == 314
    assert len(set(positions)) == 18
    pool = []
    for index in range(100):
        pool.append({"frame_index": index, "is_negative": index % 20 == 0})
    base = [pool[index] for index in uniform_positions(100, 18)]
    balanced, balance_note = rebalance_uniform(base, pool, 0.10, 0.15, 42)
    assert len(balanced) == 18, len(balanced)
    ratio = sum(1 for item in balanced if item["is_negative"]) / 18
    assert 0.10 - 1e-9 <= ratio <= 0.15 + 1e-9, (ratio, balance_note)
    assert yolo_line(0, (0, 0, 100, 50), 200, 100) == "0 0.250000 0.250000 0.500000 0.500000"
    assert yolo_line(7, (0, 0, 0, 10), 100, 100) is None
    mapping = assert_taxonomy(
        {
            "classes": {
                "names": {0: "carro", 1: "moto", 2: "pesado"},
                "coco_vehicle_ids": [2, 3, 5, 7],
                "coco_to_local": {2: 0, 3: 1, 5: 2, 7: 2},
            }
        }
    )
    assert mapping[7] == 2 and mapping[5] == 2 and mapping[2] == 0 and mapping[3] == 1
    assert 0 not in mapping
    log("self-test 01 ok")


def run(args: argparse.Namespace) -> None:
    cfg, cfg_path = load_config(args.config)
    mapping = assert_taxonomy(cfg)
    seed = int(cfg.get("seed", 42))
    extraction = cfg["extraction"]
    raw_root = resolve_path(cfg["paths"]["raw_videos"])
    frames_root = resolve_path(cfg["paths"]["frames_raw"])
    dataset = resolve_path(cfg["paths"]["dataset"])
    videos = discover_videos(raw_root)
    total_videos = sum(len(items) for items in videos.values())
    log(f"Config: {cfg_path}")
    log(f"Vídeos encontrados: " + ", ".join(f"{split}={len(videos[split])}" for split in DATASET_SPLITS))
    if total_videos == 0:
        raise SystemExit(
            "Nenhum MP4 em data/raw_videos/{train,val,test_principal}. "
            "Coloque os vídeos e rode de novo. Veja data/raw_videos/README.md."
        )
    if args.dry_run:
        for split in DATASET_SPLITS:
            target_fps = float(extraction["fps"][split])
            for video in videos[split]:
                meta = probe_video(video)
                fps = meta["fps"] or 0.0
                frames = meta["frames"]
                step = max(1, int(round(fps / target_fps))) if fps else 0
                estimate = (frames // step) if step else 0
                log(
                    f"{video.relative_to(raw_root)}: {frames} frames, {fps:.3f} fps, "
                    f"~{estimate} candidatos a {target_fps} fps"
                )
        log("Dry-run concluído. Nenhum frame foi gravado.")
        return

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA indisponível no container. A extração com pré-rotulagem exige a GPU.")

    all_candidates = []
    for split in DATASET_SPLITS:
        target_fps = float(extraction["fps"][split])
        for video in videos[split]:
            all_candidates.extend(
                extract_candidates(
                    video,
                    split,
                    target_fps,
                    int(extraction["jpeg_quality"]),
                    frames_root,
                    raw_root,
                )
            )
    prelabel(all_candidates, cfg, mapping)

    neg_min = float(extraction["negative_ratio_min"])
    neg_max = float(extraction["negative_ratio_max"])
    kept = []
    notes = {}
    targets = {
        "train": int(extraction["train_target_frames"]),
        "val": int(extraction["val_target_frames"]),
    }
    for split in ("train", "val"):
        subset = [item for item in all_candidates if item["split"] == split]
        chosen, note = select_train_val(subset, targets[split], neg_min, neg_max, seed)
        kept.extend(chosen)
        notes[split] = note
    test_records = [item for item in all_candidates if item["split"] == "test"]
    test_chosen, test_note = select_test(
        test_records,
        int(extraction["test_frames_per_video"]),
        neg_min,
        neg_max,
        seed,
    )
    kept.extend(test_chosen)
    notes["test"] = test_note

    for split in DATASET_SPLITS:
        reset_split(dataset, split)
    publish(kept, dataset)
    write_manifest(kept, dataset)
    write_data_yaml(dataset)
    kept_keys = {(item["split"], item["source_video"], item["frame_index"]) for item in kept}
    write_candidate_index(all_candidates, kept_keys, frames_root / "candidates.csv")
    report = summarize(kept, notes)
    log(report)
    if not kept:
        raise SystemExit("Nenhum frame entrou no dataset.")
    append_progress(
        "Script 01 — extração e pré-rotulagem",
        "\n".join(
            [
                "Comando de referência: `docker compose run --rm vc-app python src/01_extract_and_prelabel.py --config config.yaml`.",
                "",
                report,
                "",
                f"Dataset: `{dataset}`. Manifesto: `data/dataset_yolo/manifest.csv`.",
                "Os rótulos são pré-anotações do YOLO11s COCO. A conferência humana, com prioridade para `test/`, vem antes do treino.",
            ]
        ),
    )


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    run(args)


if __name__ == "__main__":
    main()
