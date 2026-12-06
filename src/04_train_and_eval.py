#!/usr/bin/env python3
"""Benchmark zero-shot com remapeamento COCO e fine-tuning YOLO11n / YOLO11s.

O zero-shot NÃO chama model.val() no data.yaml local: os ids do COCO não
são os ids 0 carro, 1 moto, 2 pesado. A inferência filtra as classes
2, 3, 5 e 7, remapeia {2:0, 3:1, 5:2, 7:2} e entra no mesmo cálculo de
mAP, precisão, recall e F1 usado no modelo fine-tuned.

P, R e F1 saem do limiar de confiança que maximiza o F1 macro (IoU 0.5).
O mAP@0.5 e o mAP@0.5:0.95 usam interpolação de 101 pontos, no estilo COCO.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from utils.doc_writer import (
    append_progress,
    fmt_num,
    load_config,
    log,
    md_table,
    now_stamp,
    prepare_yolo,
    resolve_path,
    resolve_weights,
    write_markdown,
)
from utils.traffic_logic import CLASS_NAMES, COCO_VEHICLE_IDS, assert_taxonomy

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
IOU_LEVELS = [round(0.5 + 0.05 * index, 2) for index in range(10)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot COCO remapeado e fine-tuning YOLO11 na GPU.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--self-test", action="store_true", help="Testa o cálculo de mAP/F1 com caixas sintéticas")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Não retreina. Avalia runs/detect/finetune_*/weights/best.pt e copia o campeão para models/",
    )
    return parser.parse_args()


def iou_matrix(boxes_a, boxes_b):
    import numpy as np

    left = np.asarray(boxes_a, dtype=float).reshape((-1, 4))
    right = np.asarray(boxes_b, dtype=float).reshape((-1, 4))
    if len(left) == 0 or len(right) == 0:
        return np.zeros((len(left), len(right)), dtype=float)
    tl = np.maximum(left[:, None, :2], right[None, :, :2])
    br = np.minimum(left[:, None, 2:], right[None, :, 2:])
    wh = np.clip(br - tl, a_min=0, a_max=None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_l = np.clip(left[:, 2] - left[:, 0], 0, None) * np.clip(left[:, 3] - left[:, 1], 0, None)
    area_r = np.clip(right[:, 2] - right[:, 0], 0, None) * np.clip(right[:, 3] - right[:, 1], 0, None)
    union = area_l[:, None] + area_r[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


def match_flags(predictions: list[tuple], ground_truth: dict, iou_thr: float) -> list[tuple[float, int]]:
    import numpy as np

    ordered = sorted(predictions, key=lambda item: float(item[1]), reverse=True)
    used = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in ground_truth.items()}
    flags = []
    for image_id, score, box in ordered:
        boxes = ground_truth.get(image_id) or []
        if len(boxes) == 0:
            flags.append((float(score), 0))
            continue
        ious = iou_matrix([box], boxes)[0]
        hit = 0
        for index in np.argsort(-ious):
            if float(ious[index]) < iou_thr:
                break
            if not used[image_id][index]:
                used[image_id][index] = True
                hit = 1
                break
        flags.append((float(score), hit))
    return flags


def average_precision(flags: list[tuple[float, int]], n_gt: int):
    import numpy as np

    if n_gt <= 0:
        return None
    if not flags:
        return 0.0
    tp = 0
    fp = 0
    recalls = []
    precisions = []
    for _score, hit in flags:
        tp += int(hit)
        fp += 1 - int(hit)
        recalls.append(tp / n_gt)
        precisions.append(tp / (tp + fp))
    recall_arr = np.asarray(recalls, dtype=float)
    precision_arr = np.asarray(precisions, dtype=float)
    acc = []
    for level in np.linspace(0.0, 1.0, 101):
        mask = recall_arr >= level - 1e-12
        acc.append(float(precision_arr[mask].max()) if mask.any() else 0.0)
    return float(np.mean(acc))


def f1_score_pair(precision: float, recall: float) -> float:
    if precision + recall <= 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def counts_at(flags: list[tuple[float, int]], n_gt: int, threshold: float) -> tuple[int, int, int, float, float]:
    tp = 0
    fp = 0
    for score, hit in flags:
        if score < threshold:
            continue
        tp += int(hit)
        fp += 1 - int(hit)
    fn = max(0, n_gt - tp)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / n_gt if n_gt else 0.0
    return tp, fp, fn, precision, recall


def evaluate_detections(samples: dict) -> dict:
    """samples[image_id] = {"gt": {cls: [xyxy]}, "pred": {cls: [(score, xyxy)]}}."""
    from sklearn.metrics import f1_score

    per_class = {}
    present = []
    thresholds = {0.0}
    packed = {}
    for class_id, name in CLASS_NAMES.items():
        predictions = []
        ground_truth = {}
        n_gt = 0
        n_pred = 0
        for image_id, payload in samples.items():
            boxes = list((payload.get("gt") or {}).get(class_id) or [])
            ground_truth[image_id] = boxes
            n_gt += len(boxes)
            for score, box in (payload.get("pred") or {}).get(class_id) or []:
                predictions.append((image_id, float(score), box))
                thresholds.add(float(score))
                n_pred += 1
        flags = {level: match_flags(predictions, ground_truth, level) for level in IOU_LEVELS}
        ap50 = average_precision(flags[0.5], n_gt)
        ap_by_iou = [average_precision(flags[level], n_gt) for level in IOU_LEVELS]
        ap5095 = None if ap50 is None else float(sum(ap_by_iou) / len(ap_by_iou))
        packed[class_id] = {"flags": flags[0.5], "n_gt": n_gt, "n_pred": n_pred, "ap50": ap50, "ap5095": ap5095, "name": name}
        if n_gt > 0:
            present.append(class_id)

    best_threshold = 0.0
    best_macro = -1.0
    for threshold in sorted(thresholds, reverse=True):
        scores = []
        for class_id in present:
            _tp, _fp, _fn, precision, recall = counts_at(packed[class_id]["flags"], packed[class_id]["n_gt"], threshold)
            scores.append(f1_score_pair(precision, recall))
        macro = sum(scores) / len(scores) if scores else 0.0
        if macro > best_macro + 1e-12:
            best_macro = macro
            best_threshold = threshold

    micro_tp = micro_fp = micro_fn = 0
    macro_p = []
    macro_r = []
    macro_f = []
    for class_id, name in CLASS_NAMES.items():
        info = packed[class_id]
        tp, fp, fn, precision, recall = counts_at(info["flags"], info["n_gt"], best_threshold)
        f1_value = f1_score_pair(precision, recall)
        per_class[name] = {
            "gt": info["n_gt"],
            "predictions": info["n_pred"],
            "precision": precision,
            "recall": recall,
            "f1": f1_value,
            "ap50": info["ap50"],
            "ap5095": info["ap5095"],
        }
        if info["n_gt"] > 0:
            macro_p.append(precision)
            macro_r.append(recall)
            macro_f.append(f1_value)
            micro_tp += tp
            micro_fp += fp
            micro_fn += fn
    precision_micro = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) else 0.0
    recall_micro = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) else 0.0
    f1_micro = f1_score_pair(precision_micro, recall_micro)
    sklearn_f1 = None
    if micro_tp + micro_fp + micro_fn > 0:
        y_true = [1] * micro_tp + [1] * micro_fn + [0] * micro_fp
        y_pred = [1] * micro_tp + [0] * micro_fn + [1] * micro_fp
        sklearn_f1 = float(f1_score(y_true, y_pred, zero_division=0))
    map_values = [per_class[CLASS_NAMES[class_id]]["ap50"] for class_id in present]
    map95_values = [per_class[CLASS_NAMES[class_id]]["ap5095"] for class_id in present]
    return {
        "map50": float(sum(map_values) / len(map_values)) if map_values else None,
        "map5095": float(sum(map95_values) / len(map95_values)) if map95_values else None,
        "precision_macro": float(sum(macro_p) / len(macro_p)) if macro_p else None,
        "recall_macro": float(sum(macro_r) / len(macro_r)) if macro_r else None,
        "f1_macro": float(sum(macro_f) / len(macro_f)) if macro_f else None,
        "precision_micro": precision_micro,
        "recall_micro": recall_micro,
        "f1_micro": f1_micro,
        "f1_threshold": best_threshold,
        "sklearn_f1_micro": sklearn_f1,
        "per_class": per_class,
        "classes_in_map": [CLASS_NAMES[class_id] for class_id in present],
    }


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTS)


def read_gt(label_path: Path, width: int, height: int) -> dict[int, list]:
    boxes = {0: [], 1: [], 2: []}
    if not label_path.exists():
        return boxes
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        if class_id not in boxes:
            continue
        xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        boxes[class_id].append(
            [
                (xc - bw / 2.0) * width,
                (yc - bh / 2.0) * height,
                (xc + bw / 2.0) * width,
                (yc + bh / 2.0) * height,
            ]
        )
    return boxes


def predict_samples(model, images: list[Path], dataset: Path, cfg: dict, class_filter: list[int], remap: dict[int, int] | None) -> dict:
    train_cfg = cfg["training"]
    samples = {}
    results = model.predict(
        source=[str(path) for path in images],
        conf=float(train_cfg["conf_eval"]),
        iou=float(train_cfg["nms_iou"]),
        imgsz=int(train_cfg["imgsz"]),
        device=train_cfg["device"],
        classes=class_filter,
        stream=True,
        verbose=False,
        max_det=300,
    )
    seen = []
    for image_path, result in zip(images, results):
        seen.append(image_path)
        height, width = result.orig_shape
        label = dataset / "labels" / "test" / f"{image_path.stem}.txt"
        sample = {"gt": read_gt(label, width, height), "pred": {0: [], 1: [], 2: []}}
        boxes = result.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.detach().cpu().numpy()
            scores = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            for box, score, class_id in zip(xyxy, scores, classes):
                local = remap[int(class_id)] if remap is not None else int(class_id)
                if local not in sample["pred"]:
                    continue
                sample["pred"][local].append((float(score), [float(value) for value in box]))
        samples[str(image_path)] = sample
    if len(seen) != len(images):
        raise RuntimeError(f"A inferência devolveu {len(seen)} resultados para {len(images)} imagens.")
    return samples


def benchmark(model, images: list[Path], cfg: dict) -> dict:
    import torch

    train_cfg = cfg["training"]
    sample = images[: int(train_cfg.get("benchmark_images", 50))]
    if not sample:
        return {"frames": 0, "fps": None, "latency_ms": None, "peak_vram_mb": None}
    warmup = int(train_cfg.get("warmup_iters", 10))
    for index in range(warmup):
        model.predict(str(sample[index % len(sample)]), imgsz=int(train_cfg["imgsz"]), device=train_cfg["device"], verbose=False, conf=0.25)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for image in sample:
        model.predict(str(image), imgsz=int(train_cfg["imgsz"]), device=train_cfg["device"], verbose=False, conf=0.25)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "frames": len(sample),
        "seconds": elapsed,
        "fps": len(sample) / elapsed if elapsed else None,
        "latency_ms": (elapsed / len(sample) * 1000.0) if elapsed else None,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / (1024**2),
    }


def filter_train_args(raw: dict) -> dict:
    import ultralytics
    import yaml

    cfg_path = Path(ultralytics.__file__).resolve().parent / "cfg" / "default.yaml"
    if not cfg_path.exists():
        return raw
    allowed = set((yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).keys())
    kept = {}
    dropped = []
    for key, value in raw.items():
        if key in allowed:
            kept[key] = value
        else:
            dropped.append(key)
    if dropped:
        log(f"Argumentos fora do default.yaml desta versão e portanto omitidos: {', '.join(dropped)}")
    return kept


def copy_plots(run_dir: Path, dest: Path, prefix: str) -> list[str]:
    names = [
        "results.png",
        "results.csv",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png",
        "F1_curve.png",
        "P_curve.png",
        "R_curve.png",
    ]
    copied = []
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = run_dir / name
        if source.exists():
            target = dest / f"{prefix}__{name}"
            shutil.copy2(source, target)
            copied.append(target.name)
    return copied


def best_epoch(results_csv: Path) -> dict | None:
    if not results_csv.exists():
        return None
    import pandas as pd

    try:
        table = pd.read_csv(results_csv)
    except Exception as exc:
        log(f"results.csv não pôde ser lido: {exc}")
        return None
    table.columns = [str(column).strip() for column in table.columns]
    column = "metrics/mAP50-95(B)"
    if column not in table.columns or table.empty:
        return None
    row = table.loc[table[column].idxmax()]
    cleaned = {}
    for key, value in row.to_dict().items():
        if value is None:
            cleaned[key] = None
            continue
        if hasattr(value, "item"):
            try:
                value = value.item()
            except Exception:
                value = str(value)
        if isinstance(value, float) and value != value:
            cleaned[key] = None
        else:
            cleaned[key] = value
    return cleaned


def _as_list(value) -> list:
    """Numpy arrays must not be used as booleans: `array or []` raises."""
    if value is None:
        return []
    return list(value)


def native_metrics(metrics) -> dict:
    box = getattr(metrics, "box", None)
    if box is None:
        return {}
    payload = {
        "map50": float(getattr(box, "map50", 0.0)),
        "map5095": float(getattr(box, "map", 0.0)),
        "precision_macro": float(getattr(box, "mp", 0.0)),
        "recall_macro": float(getattr(box, "mr", 0.0)),
    }
    per_class = {}
    names = _as_list(getattr(box, "ap_class_index", None))
    precisions = _as_list(getattr(box, "p", None))
    recalls = _as_list(getattr(box, "r", None))
    f1_values = _as_list(getattr(box, "f1", None))
    for index, class_id in enumerate(names):
        class_name = CLASS_NAMES.get(int(class_id), str(class_id))
        per_class[class_name] = {
            "precision": float(precisions[index]) if index < len(precisions) else None,
            "recall": float(recalls[index]) if index < len(recalls) else None,
            "f1": float(f1_values[index]) if index < len(f1_values) else None,
        }
    payload["per_class"] = per_class
    matrix = getattr(getattr(metrics, "confusion_matrix", None), "matrix", None)
    if matrix is not None:
        payload["confusion_matrix"] = matrix.tolist()
    return payload


def ensure_data_yaml(dataset: Path) -> Path:
    import yaml

    path = dataset / "data.yaml"
    payload = {
        "path": str(dataset.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "carro", 1: "moto", 2: "pesado"},
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def gpu_info() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"available": False, "torch": torch.__version__, "cuda": torch.version.cuda}
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "vram_gb": props.total_memory / (1024**3),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
    }


def set_seed(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one(weights: str, cfg: dict, data_yaml: Path) -> dict:
    import torch
    from ultralytics import YOLO

    train_cfg = cfg["training"]
    model = YOLO(str(resolve_weights(weights)))
    stem = Path(weights).stem
    args = filter_train_args(
        {
            "data": str(data_yaml),
            "epochs": int(train_cfg["epochs"]),
            "patience": int(train_cfg["patience"]),
            "batch": int(train_cfg["batch"]),
            "imgsz": int(train_cfg["imgsz"]),
            "device": train_cfg["device"],
            "workers": int(train_cfg["workers"]),
            "optimizer": str(train_cfg["optimizer"]),
            "lr0": float(train_cfg["lr0"]),
            "lrf": float(train_cfg["lrf"]),
            "cos_lr": bool(train_cfg["cos_lr"]),
            "warmup_epochs": float(train_cfg["warmup_epochs"]),
            "weight_decay": float(train_cfg["weight_decay"]),
            "amp": bool(train_cfg["amp"]),
            "seed": int(cfg["seed"]),
            "deterministic": bool(train_cfg["deterministic"]),
            "mosaic": float(train_cfg["mosaic"]),
            "fliplr": float(train_cfg["fliplr"]),
            "flipud": float(train_cfg["flipud"]),
            "hsv_h": float(train_cfg["hsv_h"]),
            "hsv_s": float(train_cfg["hsv_s"]),
            "hsv_v": float(train_cfg["hsv_v"]),
            "degrees": float(train_cfg["degrees"]),
            "translate": float(train_cfg["translate"]),
            "scale": float(train_cfg["scale"]),
            "shear": float(train_cfg["shear"]),
            "perspective": float(train_cfg["perspective"]),
            "mixup": float(train_cfg["mixup"]),
            "copy_paste": float(train_cfg["copy_paste"]),
            "close_mosaic": int(train_cfg["close_mosaic"]),
            "cache": bool(train_cfg.get("cache", False)),
            "project": str(resolve_path(cfg["paths"]["runs"]) / "detect"),
            "name": f"finetune_{stem}",
            "exist_ok": True,
            "pretrained": True,
            "plots": True,
            "val": True,
            "verbose": True,
        }
    )
    log(f"Treino {stem}: " + ", ".join(f"{key}={value}" for key, value in args.items() if key in {"epochs", "batch", "imgsz", "optimizer", "lr0", "cos_lr", "patience", "amp", "seed"}))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model.train(**args)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / (1024**2)
    save_dir = Path(model.trainer.save_dir)
    best = Path(model.trainer.best)
    if not best.exists():
        raise RuntimeError(f"best.pt não apareceu em {save_dir}")
    return {"best_pt": best, "save_dir": save_dir, "seconds": elapsed, "peak_vram_mb": peak, "args": args}


def render_doc(payload: dict) -> str:
    device = payload["device"]
    header = [
        "modelo",
        "papel",
        "mAP@0.5",
        "mAP@0.5:0.95",
        "P macro",
        "R macro",
        "F1 macro",
        "F1 micro",
        "FPS",
        "ms/frame",
    ]
    rows = []
    for item in payload["models"]:
        speed = item.get("benchmark") or {}
        rows.append(
            [
                item["name"],
                item["role"],
                fmt_num(item["metrics"].get("map50")),
                fmt_num(item["metrics"].get("map5095")),
                fmt_num(item["metrics"].get("precision_macro")),
                fmt_num(item["metrics"].get("recall_macro")),
                fmt_num(item["metrics"].get("f1_macro")),
                fmt_num(item["metrics"].get("f1_micro")),
                fmt_num(speed.get("fps"), 1),
                fmt_num(speed.get("latency_ms"), 2),
            ]
        )
    class_rows = []
    for item in payload["models"]:
        for name, info in item["metrics"]["per_class"].items():
            class_rows.append(
                [
                    item["name"],
                    name,
                    info["gt"],
                    info["predictions"],
                    fmt_num(info["precision"]),
                    fmt_num(info["recall"]),
                    fmt_num(info["f1"]),
                    fmt_num(info["ap50"]),
                    fmt_num(info["ap5095"]),
                ]
            )
    train_rows = []
    for item in payload["models"]:
        if item["role"] != "fine-tuned":
            continue
        train_rows.append(
            [
                item["name"],
                fmt_num(item.get("train_seconds"), 1),
                fmt_num(item.get("peak_vram_mb"), 1),
                item.get("best_epoch", "—"),
                fmt_num((item.get("best_epoch_metrics") or {}).get("train/box_loss")),
                fmt_num((item.get("best_epoch_metrics") or {}).get("train/cls_loss")),
                fmt_num((item.get("best_epoch_metrics") or {}).get("train/dfl_loss")),
            ]
        )
    native_rows = []
    for item in payload["models"]:
        native = item.get("ultralytics_native") or {}
        if not native:
            continue
        native_rows.append(
            [
                item["name"],
                fmt_num(native.get("map50")),
                fmt_num(native.get("map5095")),
                fmt_num(native.get("precision_macro")),
                fmt_num(native.get("recall_macro")),
            ]
        )
    matrix_blocks = []
    for item in payload["models"]:
        matrix = (item.get("ultralytics_native") or {}).get("confusion_matrix")
        if not matrix:
            continue
        size = len(matrix)
        headers = [CLASS_NAMES.get(index, "fundo") for index in range(size)]
        matrix_rows = []
        for index, row in enumerate(matrix):
            matrix_rows.append([CLASS_NAMES.get(index, "fundo"), *[int(round(value)) for value in row]])
        axis = "verdadeiro \\ predito"
        matrix_blocks.append(f"### {item['name']}\n\n{md_table([axis, *headers], matrix_rows)}")
    error_text = "\n".join(f"- {item}" for item in payload.get("errors") or []) or "- Nenhuma falha registrada nesta execução."
    device_line = (
        f"{device.get('name')} ({fmt_num(device.get('vram_gb'), 1)} GB), CUDA {device.get('cuda')}, torch {device.get('torch')}"
        if device.get("available")
        else "CUDA indisponível"
    )
    return f"""# Treinamento e avaliação

Gerado por `src/04_train_and_eval.py` em {now_stamp()}.
Comando: `docker compose run --rm vc-app python src/04_train_and_eval.py --config config.yaml`.

## O quê

Comparar o YOLO11 com pesos COCO, depois do remapeamento para carro/moto/pesado, com o YOLO11n e o YOLO11s fine-tuned no dataset do cruzamento. O campeão copiado para `models/best.pt` é quem teve o maior mAP@0.5:0.95 no conjunto `test`, pelo critério deste script.

## Como

Hardware visto no container: {device_line}.

O zero-shot roda inferência com `classes=[2, 3, 5, 7]` e aplica `{{2: 0, 3: 1, 5: 2, 7: 2}}` antes da métrica. O fine-tuning usa AdamW com `lr0` explícito, cosseno, early stopping (`patience`) e AMP. A seleção do `best.pt` durante o treino olha a validação. A tabela abaixo olha o teste, com o mesmo código para todos os modelos.

P, R e F1 macro usam um único limiar de confiança: o que maximiza a média do F1 das classes que têm ground truth, com IoU 0.5. O mAP é a área da curva precisão-recall em 101 pontos de recall. O mAP@0.5:0.95 média os limiares de IoU 0.50, 0.55, …, 0.95. O F1 micro é a conferência global, e o scikit-learn recalcula esse F1 a partir dos mesmos TP/FP/FN.

Limiar escolhido por modelo está no JSON `outputs/metrics/detection_comparison.json`.

## Comparativo no teste

{md_table(header, rows)}

## Por classe

{md_table(["modelo", "classe", "GT", "predições", "P", "R", "F1", "AP50", "AP50-95"], class_rows)}

## Treino

{md_table(["modelo", "tempo (s)", "VRAM de pico (MB)", "época do melhor mAP val", "box_loss", "cls_loss", "dfl_loss"], train_rows) if train_rows else "Nenhum fine-tuning concluído nesta execução."}

As losses são as da época de maior mAP@0.5:0.95 de validação registrada em `results.csv`, não as do teste.

## val() nativo do Ultralytics

Estes números vêm de `model.val(split="test")` só nos modelos fine-tuned. Eles não entram na escolha do campeão. Servem para conferir a ordem de grandeza contra a tabela principal. O zero-shot não usa este caminho, porque os ids do COCO não batem com o `data.yaml`.

{md_table(["modelo", "mAP@0.5", "mAP@0.5:0.95", "P", "R"], native_rows) if native_rows else "Sem chamada nativa nesta execução."}

## Matriz de confusão

A matriz é `metrics.confusion_matrix.matrix`. A figura correspondente está em `outputs/metrics/training_plots/`. A última linha e a última coluna são o fundo, quando a biblioteca as inclui.

{chr(10).join(matrix_blocks) if matrix_blocks else "Matriz ainda não exportada."}

## Campeão

`{payload.get("champion") or "—"}`. Pesos: `models/best.pt`. ONNX: `models/best.onnx` ({"presente" if payload.get("onnx") else "ausente"}).

## Falhas

{error_text}

## Por quê

Um `val()` direto do peso COCO contra o `data.yaml` local mediria carro do COCO (id 2) como se fosse pesado (id 2 local). O remapeamento explícito evita essa leitura. O teste fica fora do early stopping para a curva de treino não escolher época olhando o conjunto final; a escolha entre n e s, pedida pela comparação, usa o teste e fica declarada aqui.
"""


def self_test() -> None:
    perfect = {
        "img": {
            "gt": {0: [[0, 0, 10, 10]], 1: [], 2: []},
            "pred": {0: [(0.9, [0, 0, 10, 10])], 1: [], 2: []},
        }
    }
    metrics = evaluate_detections(perfect)
    assert abs(metrics["map50"] - 1.0) < 1e-6, metrics
    assert abs(metrics["map5095"] - 1.0) < 1e-6, metrics
    assert abs(metrics["f1_macro"] - 1.0) < 1e-6
    assert abs(metrics["sklearn_f1_micro"] - metrics["f1_micro"]) < 1e-6

    missed = {"img": {"gt": {0: [[0, 0, 10, 10]], 1: [], 2: []}, "pred": {0: [], 1: [], 2: []}}}
    missed_metrics = evaluate_detections(missed)
    assert missed_metrics["map50"] == 0.0
    assert missed_metrics["recall_macro"] == 0.0

    partial = {
        "img": {
            "gt": {0: [[0, 0, 10, 10]], 1: [], 2: []},
            "pred": {0: [(0.8, [0, 0, 10, 5])], 1: [], 2: []},
        }
    }
    partial_metrics = evaluate_detections(partial)
    assert abs(partial_metrics["map50"] - 1.0) < 1e-6
    assert abs(partial_metrics["map5095"] - 0.1) < 1e-6, partial_metrics["map5095"]

    mixed = {
        "img": {
            "gt": {0: [[0, 0, 10, 10]], 1: [], 2: []},
            "pred": {0: [(0.9, [100, 100, 110, 110]), (0.4, [0, 0, 10, 10])], 1: [], 2: []},
        }
    }
    mixed_metrics = evaluate_detections(mixed)
    assert abs(mixed_metrics["per_class"]["carro"]["ap50"] - 0.5) < 1e-6, mixed_metrics
    assert abs(mixed_metrics["f1_macro"] - (2 * 0.5 * 1.0 / 1.5)) < 1e-6
    log("self-test 04 ok")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    import torch
    from ultralytics import YOLO

    cfg, _ = load_config(args.config)
    mapping = assert_taxonomy(cfg)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA indisponível no container. O treino e o zero-shot deste script exigem a GPU.")
    set_seed(int(cfg.get("seed", 42)))
    prepare_yolo()
    dataset = resolve_path(cfg["paths"]["dataset"])
    test_images = list_images(dataset / "images" / "test")
    train_images = list_images(dataset / "images" / "train")
    val_images = list_images(dataset / "images" / "val")
    if not test_images or not train_images or not val_images:
        raise SystemExit(
            "Dataset incompleto. É preciso haver imagens em images/train, images/val e images/test. "
            f"Encontrado train={len(train_images)}, val={len(val_images)}, test={len(test_images)}."
        )
    data_yaml = ensure_data_yaml(dataset)
    device = gpu_info()
    log(f"GPU: {device}")
    train_cfg = cfg["training"]
    plots_dir = resolve_path(cfg["paths"]["outputs"]) / "metrics" / "training_plots"
    models_dir = resolve_path(cfg["paths"]["models"])
    models_dir.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": now_stamp(), "device": device, "models": [], "errors": [], "champion": None, "onnx": False}
    evaluated = []

    for weights in train_cfg["zero_shot_models"]:
        name = Path(weights).stem + " COCO"
        try:
            model = YOLO(str(resolve_weights(weights)))
            samples = predict_samples(model, test_images, dataset, cfg, COCO_VEHICLE_IDS, mapping)
            metrics = evaluate_detections(samples)
            speed = benchmark(model, test_images, cfg)
            item = {"name": name, "weights": weights, "role": "zero-shot", "metrics": metrics, "benchmark": speed}
            payload["models"].append(item)
            evaluated.append(item)
            log(f"{name}: mAP50={metrics['map50']:.4f} mAP50-95={metrics['map5095']:.4f} F1={metrics['f1_macro']:.4f}")
        except Exception as exc:
            payload["errors"].append(f"{name}: {exc}")
            log(traceback.format_exc())

    trained = []
    for weights in train_cfg["finetune_models"]:
        name = Path(weights).stem + " fine-tuned"
        stem = Path(weights).stem
        existing = resolve_path(cfg["paths"]["runs"]) / "detect" / f"finetune_{stem}" / "weights" / "best.pt"
        try:
            if args.skip_train:
                if not existing.is_file():
                    raise FileNotFoundError(f"Peso do treino ausente: {existing}")
                save_dir = existing.parents[1]
                epoch_row = best_epoch(save_dir / "results.csv") or {}
                trained_info = {
                    "best_pt": existing,
                    "save_dir": save_dir,
                    "seconds": epoch_row.get("time"),
                    "peak_vram_mb": None,
                    "args": {},
                }
                log(f"Reaproveitando treino já concluído: {existing}")
            else:
                trained_info = train_one(weights, cfg, data_yaml)
            model = YOLO(str(trained_info["best_pt"]))
            samples = predict_samples(model, test_images, dataset, cfg, [0, 1, 2], None)
            metrics = evaluate_detections(samples)
            native_result = model.val(
                data=str(data_yaml),
                split="test",
                imgsz=int(train_cfg["imgsz"]),
                batch=int(train_cfg["batch"]),
                device=train_cfg["device"],
                plots=True,
                verbose=True,
                workers=int(train_cfg["workers"]),
            )
            native = native_metrics(native_result)
            speed = benchmark(model, test_images, cfg)
            epoch = best_epoch(trained_info["save_dir"] / "results.csv")
            copied = copy_plots(trained_info["save_dir"], plots_dir, Path(weights).stem)
            val_dir = Path(getattr(native_result, "save_dir", "")) if getattr(native_result, "save_dir", None) else None
            if val_dir and val_dir.exists():
                copied.extend(copy_plots(val_dir, plots_dir, Path(weights).stem + "_val"))
            item = {
                "name": name,
                "weights": weights,
                "role": "fine-tuned",
                "metrics": metrics,
                "benchmark": speed,
                "train_seconds": trained_info["seconds"],
                "peak_vram_mb": trained_info["peak_vram_mb"],
                "best_pt": str(trained_info["best_pt"]),
                "best_epoch": None if not epoch else epoch.get("epoch"),
                "best_epoch_metrics": epoch,
                "ultralytics_native": native,
                "plots": copied,
            }
            payload["models"].append(item)
            evaluated.append(item)
            trained.append(item)
            log(f"{name}: mAP50={metrics['map50']:.4f} mAP50-95={metrics['map5095']:.4f} F1={metrics['f1_macro']:.4f}")
        except Exception as exc:
            payload["errors"].append(f"{name}: {exc}")
            log(traceback.format_exc())

    champion = None
    if trained:
        champion = max(trained, key=lambda item: (item["metrics"]["map5095"] or -1, item["metrics"]["map50"] or -1, item["metrics"]["f1_macro"] or -1))
        payload["champion"] = champion["name"]
        dest_pt = models_dir / "best.pt"
        shutil.copy2(champion["best_pt"], dest_pt)
        try:
            exporter = YOLO(str(dest_pt))
            exported = exporter.export(
                format="onnx",
                imgsz=int(train_cfg["imgsz"]),
                device=train_cfg["device"],
                simplify=False,
                opset=12,
                dynamic=False,
            )
            exported_path = Path(str(exported)).resolve()
            dest_onnx = (models_dir / "best.onnx").resolve()
            if exported_path != dest_onnx:
                shutil.copy2(exported_path, dest_onnx)
            payload["onnx"] = dest_onnx.is_file()
        except Exception as exc:
            payload["errors"].append(f"export ONNX: {exc}")
            log(traceback.format_exc())

    metrics_dir = resolve_path(cfg["paths"]["outputs"]) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "detection_comparison.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    doc_path = resolve_path(cfg["paths"]["docs"]) / "03_TREINAMENTO_E_AVALIACAO.md"
    if payload["models"]:
        write_markdown(doc_path, render_doc(payload))
        log(f"Documento atualizado: {doc_path}")
    append_progress(
        "Script 04 — treino e avaliação",
        f"Comando: `docker compose run --rm vc-app python src/04_train_and_eval.py --config config.yaml`.\n\n"
        f"Modelos concluídos: {len(payload['models'])}. Campeão: {payload.get('champion') or 'nenhum'}. "
        f"Falhas: {len(payload['errors'])}.",
    )
    if payload["errors"] or champion is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
