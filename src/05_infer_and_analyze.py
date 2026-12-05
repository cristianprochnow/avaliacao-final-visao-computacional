#!/usr/bin/env python3
"""Inferência nos quatro turnos: máscara, ByteTrack, semáforo HSV e plano adaptativo.

Conta na fila só quem tem o ponto-base (centro inferior da caixa) dentro da
via. Descarta a detecção se o centro cai na máscara do Jason ou se mais da
metade da caixa está sobre ela. O track_buffer 60 mantém o id enquanto o
veículo passa atrás do personagem.

Saídas em outputs/metrics/: frame_log.csv, detections.csv, cycle_metrics.csv,
shift_summary.csv, adaptive_plan.json e clean_frames/.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from utils.doc_writer import append_progress, load_config, log, prepare_yolo, resolve_path
from utils.signal_reader import SignalReader
from utils.traffic_logic import (
    CLASS_NAMES,
    adaptive_greens,
    assert_taxonomy,
    base_point,
    denorm_points,
    denorm_rect,
    detect_shift,
    detection_rejected_by_mask,
    distance_to_polygon,
    estimate_idle_after_resize,
    night_demand_mode,
    resolved_rois,
    ucp_weights,
    wait_exposure,
    which_via,
)

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inferência com ByteTrack, semáforo HSV e plano adaptativo.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--self-test", action="store_true", help="Testa ciclo, UCP, máscara e HSV sem vídeo e sem GPU")
    return parser.parse_args()


def resolve_tracker(cfg: dict) -> Path:
    import ultralytics
    import yaml

    custom_path = resolve_path(cfg["paths"]["bytetrack"])
    custom = yaml.safe_load(custom_path.read_text(encoding="utf-8")) or {}
    default_path = Path(ultralytics.__file__).resolve().parent / "cfg" / "trackers" / "bytetrack.yaml"
    base = {}
    if default_path.exists():
        base = yaml.safe_load(default_path.read_text(encoding="utf-8")) or {}
    base.update({key: value for key, value in custom.items() if value is not None})
    base["tracker_type"] = "bytetrack"
    base["track_buffer"] = 60
    dest = resolve_path(cfg["paths"]["runs"]) / "bytetrack_resolved.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    log(f"ByteTrack efetivo: track_buffer={base['track_buffer']} em {dest}")
    return dest


def median_dt(frames: list[dict]) -> float:
    import numpy as np

    deltas = [frames[index + 1]["time_s"] - frames[index]["time_s"] for index in range(len(frames) - 1)]
    deltas = [delta for delta in deltas if delta > 0]
    if not deltas:
        return 0.0
    return float(np.median(deltas))


def segment_durations(frames: list[dict], start: int, end: int) -> list[float]:
    typical = median_dt(frames) or 0.0
    durations = []
    for index in range(start, end):
        if index + 1 < len(frames):
            durations.append(max(0.0, frames[index + 1]["time_s"] - frames[index]["time_s"]))
        else:
            durations.append(typical)
    return durations


def mode_of(values: list):
    if not values:
        return None
    return Counter(values).most_common(1)[0][0]


def cycle_table(frames: list[dict], detections: list[dict], weights: dict[int, float]) -> list[dict]:
    if not frames:
        return []
    starts = []
    previous = None
    for index, frame in enumerate(frames):
        if frame["state_a"] == "VERDE" and previous != "VERDE":
            starts.append(index)
        previous = frame["state_a"]
    by_frame = defaultdict(list)
    for det in detections:
        by_frame[det["frame_idx"]].append(det)
    cycles = []
    for cycle_index, start in enumerate(starts):
        has_next = cycle_index + 1 < len(starts)
        end = starts[cycle_index + 1] if has_next else len(frames)
        if not has_next:
            saw_red = any(frame["state_a"] == "VERMELHO" for frame in frames[start:end])
            if not saw_red:
                continue
        durations = segment_durations(frames, start, end)
        segment = frames[start:end]
        t_green_a = sum(dur for frame, dur in zip(segment, durations) if frame["state_a"] == "VERDE")
        t_green_b = sum(dur for frame, dur in zip(segment, durations) if frame["state_b"] == "VERDE")
        t_cycle = sum(durations)
        t_trans = max(0.0, t_cycle - t_green_a - t_green_b)
        idle_a = sum(
            dur
            for frame, dur in zip(segment, durations)
            if frame["state_a"] == "VERDE" and frame["n_via_a"] == 0 and frame["n_via_b"] >= 1
        )
        idle_b = sum(
            dur
            for frame, dur in zip(segment, durations)
            if frame["state_b"] == "VERDE" and frame["n_via_b"] == 0 and frame["n_via_a"] >= 1
        )
        residual_a = None
        residual_b = None
        previous_state_a = None
        previous_state_b = None
        for frame in segment:
            if previous_state_a == "AMARELO" and frame["state_a"] == "VERMELHO" and residual_a is None:
                residual_a = frame["n_via_a"]
            if previous_state_b == "AMARELO" and frame["state_b"] == "VERMELHO" and residual_b is None:
                residual_b = frame["n_via_b"]
            previous_state_a = frame["state_a"]
            previous_state_b = frame["state_b"]
        frame_ids = {frame["frame_idx"] for frame in segment}
        per_track = defaultdict(lambda: {"class_id": [], "A": 0, "B": 0})
        for frame_idx in frame_ids:
            for det in by_frame.get(frame_idx, []):
                if det["track_id"] < 0 or det["via"] not in {"A", "B"}:
                    continue
                bucket = per_track[det["track_id"]]
                bucket["class_id"].append(det["class_id"])
                bucket[det["via"]] += 1
        counts = {"A": Counter(), "B": Counter()}
        for bucket in per_track.values():
            class_id = mode_of(bucket["class_id"])
            if bucket["A"] == 0 and bucket["B"] == 0:
                continue
            via = "A" if bucket["A"] >= bucket["B"] else "B"
            counts[via][class_id] += 1
        ucp_a = sum(counts["A"][class_id] * weights[class_id] for class_id in CLASS_NAMES)
        ucp_b = sum(counts["B"][class_id] * weights[class_id] for class_id in CLASS_NAMES)
        cycles.append(
            {
                "cycle_idx": cycle_index,
                "complete": has_next,
                "t_start_s": segment[0]["time_s"],
                "t_end_s": frames[end]["time_s"] if end < len(frames) else segment[-1]["time_s"],
                "t_green_a_s": t_green_a,
                "t_green_b_s": t_green_b,
                "t_trans_s": t_trans,
                "t_cycle_s": t_cycle,
                "carro_a": counts["A"][0],
                "moto_a": counts["A"][1],
                "pesado_a": counts["A"][2],
                "carro_b": counts["B"][0],
                "moto_b": counts["B"][1],
                "pesado_b": counts["B"][2],
                "ucp_a": ucp_a,
                "ucp_b": ucp_b,
                "idle_a_s": idle_a,
                "idle_b_s": idle_b,
                "residual_a": residual_a,
                "residual_b": residual_b,
            }
        )
    return cycles


def shift_plan(cycles: list[dict], cfg: dict, shift: str) -> dict:
    complete = [cycle for cycle in cycles if cycle["complete"]]
    usable = complete or [cycle for cycle in cycles if cycle["t_cycle_s"] > 0]
    note = "ciclos fechados pelo próximo verde da via A" if complete else "sem ciclo fechado; médias usam o trecho observado até o fim do vídeo"
    if not usable:
        return {"cycles_used": 0, "note": "nenhum ciclo semafórico identificado", "night_mode": False}
    def mean(key):
        return sum(float(cycle[key]) for cycle in usable) / len(usable)

    t_green_total = mean("t_green_a_s") + mean("t_green_b_s")
    t_cycle = mean("t_cycle_s")
    ucp_a = mean("ucp_a")
    ucp_b = mean("ucp_b")
    adaptive_cfg = cfg.get("adaptive") or {}
    greens = adaptive_greens(
        ucp_a,
        ucp_b,
        t_green_total,
        float(adaptive_cfg.get("t_min_s", 10)),
        float(adaptive_cfg.get("t_max_s", 60)),
    )
    idle_a_adapt = sum(estimate_idle_after_resize(cycle["idle_a_s"], cycle["t_green_a_s"], greens["t_green_a"]) for cycle in usable)
    idle_b_adapt = sum(estimate_idle_after_resize(cycle["idle_b_s"], cycle["t_green_b_s"], greens["t_green_b"]) for cycle in usable)
    idle_a = sum(cycle["idle_a_s"] for cycle in usable)
    idle_b = sum(cycle["idle_b_s"] for cycle in usable)
    idle_fixed = idle_a + idle_b
    idle_adapt = idle_a_adapt + idle_b_adapt
    wait_fixed = wait_exposure(ucp_a, ucp_b, t_cycle, mean("t_green_a_s"), mean("t_green_b_s"))
    wait_adapt = wait_exposure(ucp_a, ucp_b, t_cycle, greens["t_green_a"], greens["t_green_b"])
    night = shift == str(adaptive_cfg.get("night_mode_shift", "madrugada")) and night_demand_mode(
        ucp_a + ucp_b, float(adaptive_cfg.get("night_ucp_per_cycle_threshold", 4.0))
    )
    residuals_a = [cycle["residual_a"] for cycle in usable if cycle["residual_a"] is not None]
    residuals_b = [cycle["residual_b"] for cycle in usable if cycle["residual_b"] is not None]
    return {
        "cycles_used": len(usable),
        "cycles_closed": len(complete),
        "note": note,
        "t_cycle_s": t_cycle,
        "t_green_a_s": mean("t_green_a_s"),
        "t_green_b_s": mean("t_green_b_s"),
        "t_trans_s": mean("t_trans_s"),
        "t_green_total_s": t_green_total,
        "ucp_cycle_mean_a": ucp_a,
        "ucp_cycle_mean_b": ucp_b,
        "idle_a_s": idle_a,
        "idle_b_s": idle_b,
        "idle_a_adapt_s": idle_a_adapt,
        "idle_b_adapt_s": idle_b_adapt,
        "idle_reduction_pct": ((idle_fixed - idle_adapt) / idle_fixed * 100.0) if idle_fixed > 1e-9 else None,
        "wait_fixed": wait_fixed,
        "wait_adapt": wait_adapt,
        "wait_reduction_pct": ((wait_fixed - wait_adapt) / wait_fixed * 100.0) if wait_fixed > 1e-9 else None,
        "residual_a_mean": (sum(residuals_a) / len(residuals_a)) if residuals_a else None,
        "residual_b_mean": (sum(residuals_b) / len(residuals_b)) if residuals_b else None,
        "night_mode": night,
        "greens": greens,
        "formula": (
            f"T_verde_total={t_green_total:.3f}s; "
            f"UCP_A={ucp_a:.3f}; UCP_B={ucp_b:.3f}; "
            f"bruto={greens['raw_unclipped']:.3f}; "
            f"clip_A={greens['t_green_a_formula']:.3f}; complemento_B={greens['t_green_b_formula']:.3f}; "
            f"factível_A={greens['t_green_a']:.3f}; factível_B={greens['t_green_b']:.3f}"
        ),
    }


def unique_demand(detections: list[dict], weights: dict[int, float]) -> dict:
    per_track = defaultdict(lambda: {"class_id": [], "A": 0, "B": 0})
    for det in detections:
        if det["track_id"] < 0 or det["via"] not in {"A", "B"}:
            continue
        bucket = per_track[det["track_id"]]
        bucket["class_id"].append(det["class_id"])
        bucket[det["via"]] += 1
    counts = Counter()
    per_via = {"A": Counter(), "B": Counter()}
    for bucket in per_track.values():
        class_id = mode_of(bucket["class_id"])
        via = "A" if bucket["A"] >= bucket["B"] else "B"
        counts[class_id] += 1
        per_via[via][class_id] += 1
    return {
        "unique_carro": counts[0],
        "unique_moto": counts[1],
        "unique_pesado": counts[2],
        "ucp_unique_a": sum(per_via["A"][class_id] * weights[class_id] for class_id in CLASS_NAMES),
        "ucp_unique_b": sum(per_via["B"][class_id] * weights[class_id] for class_id in CLASS_NAMES),
    }


def check_rois(cfg: dict, videos: list[Path]) -> None:
    problems = []
    for video in videos:
        shift = detect_shift(video.name)
        rois = resolved_rois(cfg, shift)
        if len(rois.get("static_mask_polygon") or []) < 3:
            problems.append(f"{video.name}: máscara do Jason ausente no turno {shift}")
        if len(rois.get("roi_via_a") or []) < 3 or len(rois.get("roi_via_b") or []) < 3:
            problems.append(f"{video.name}: roi_via_a ou roi_via_b ausente no turno {shift}")
        if not rois.get("traffic_light_rois"):
            problems.append(f"{video.name}: nenhum retângulo de semáforo no turno {shift}")
    if problems:
        raise SystemExit(
            "ROIs incompletas. Calibre em http://localhost:8080 com o script 02 e salve o config.yaml.\n"
            + "\n".join(problems)
        )


def process_video(model, video: Path, cfg: dict, tracker: Path, weights_ucp: dict[int, float]) -> dict:
    import cv2

    shift = detect_shift(video.name)
    rois = resolved_rois(cfg, shift)
    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    capture.release()
    reader = SignalReader(cfg, shift)
    threshold = float((cfg.get("tracking") or {}).get("mask_intersection_threshold", 0.5))
    frames = []
    detections = []
    clean = None
    clean_score = None
    rejected_total = 0
    log(f"Inferência {video.name} turno={shift} fps={fps:.3f}")
    results = model.track(
        source=str(video),
        stream=True,
        persist=True,
        tracker=str(tracker),
        conf=float(cfg["tracking"]["conf"]),
        iou=float(cfg["tracking"]["iou"]),
        imgsz=int(cfg["tracking"]["imgsz"]),
        device=cfg["training"]["device"],
        classes=[0, 1, 2],
        verbose=False,
    )
    for frame_idx, result in enumerate(results):
        image = result.orig_img
        height, width = image.shape[:2]
        mask = denorm_points(rois.get("static_mask_polygon") or [], width, height)
        roi_a = denorm_points(rois.get("roi_via_a") or [], width, height)
        roi_b = denorm_points(rois.get("roi_via_b") or [], width, height)
        lights = [denorm_rect(rect, width, height) for rect in (rois.get("traffic_light_rois") or [])]
        signal = reader.read_frame(image, lights)
        boxes = result.boxes
        n_via_a = 0
        n_via_b = 0
        n_rejected = 0
        n_accepted = 0
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            if boxes.id is not None:
                ids = boxes.id.detach().cpu().numpy().astype(int)
            else:
                ids = [-1] * len(xyxy)
            for box, conf, class_id, track_id in zip(xyxy, confs, classes, ids):
                x1, y1, x2, y2 = [float(value) for value in box]
                if detection_rejected_by_mask(x1, y1, x2, y2, mask, threshold):
                    n_rejected += 1
                    continue
                bx, by = base_point(x1, y1, x2, y2)
                via = which_via(bx, by, roi_a, roi_b)
                if via == "A":
                    n_via_a += 1
                elif via == "B":
                    n_via_b += 1
                n_accepted += 1
                area = max(0.0, x2 - x1) * max(0.0, y2 - y1) / float(width * height)
                detections.append(
                    {
                        "shift": shift,
                        "video": video.name,
                        "frame_idx": frame_idx,
                        "time_s": frame_idx / fps,
                        "track_id": int(track_id),
                        "class_id": int(class_id),
                        "class_name": CLASS_NAMES.get(int(class_id), str(class_id)),
                        "conf": float(conf),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "base_x": bx / max(1, width - 1),
                        "base_y": by / max(1, height - 1),
                        "via": via or "",
                        "area_fraction": area,
                        "mask_distance_px": distance_to_polygon((x1 + x2) / 2.0, (y1 + y2) / 2.0, mask),
                    }
                )
        rejected_total += n_rejected
        score = n_via_a + n_via_b
        if clean_score is None or score < clean_score:
            clean_score = score
            clean = image.copy()
        frames.append(
            {
                "shift": shift,
                "video": video.name,
                "frame_idx": frame_idx,
                "time_s": frame_idx / fps,
                "state_a": signal["state_a"],
                "state_b": signal["state_b"],
                "raw_a": signal["raw_a"],
                "raw_b": signal["raw_b"],
                "label_a": signal["label_a"],
                "label_b": signal["label_b"],
                "n_via_a": n_via_a,
                "n_via_b": n_via_b,
                "n_rejected_mask": n_rejected,
                "n_accepted": n_accepted,
                "inferred_b": signal["inferred_b"],
            }
        )
        if frame_idx and frame_idx % 300 == 0:
            log(f"  {video.name}: frame {frame_idx}")
    lengths = Counter(det["track_id"] for det in detections if det["track_id"] >= 0)
    for det in detections:
        det["track_frames"] = int(lengths.get(det["track_id"], 1))
    cycles = cycle_table(frames, detections, weights_ucp)
    plan = shift_plan(cycles, cfg, shift)
    demand = unique_demand(detections, weights_ucp)
    return {
        "shift": shift,
        "video": video.name,
        "fps": fps,
        "frames": frames,
        "detections": detections,
        "cycles": cycles,
        "plan": plan,
        "demand": demand,
        "clean": clean,
        "rejected_mask": rejected_total,
        "duration_s": (len(frames) / fps) if fps else 0.0,
    }


def self_test() -> None:
    import numpy as np

    import cv2

    weights = {0: 1.0, 1: 0.5, 2: 2.5}
    frames = []
    for index in range(16):
        if index <= 4 or index >= 11:
            state_a, state_b = "VERDE", "VERMELHO"
        elif index == 5:
            state_a, state_b = "AMARELO", "VERMELHO"
        else:
            state_a, state_b = "VERMELHO", "VERDE"
        n_a = 0 if index in {3, 4} else (2 if index == 6 else 1)
        n_b = 1 if index in {3, 4} else (1 if 6 <= index <= 10 else 0)
        frames.append(
            {
                "frame_idx": index,
                "time_s": float(index),
                "state_a": state_a,
                "state_b": state_b,
                "n_via_a": n_a,
                "n_via_b": n_b,
            }
        )
    detections = []
    for index in range(0, 3):
        detections.append({"frame_idx": index, "track_id": 1, "class_id": 0, "via": "A"})
    for index in range(6, 11):
        detections.append({"frame_idx": index, "track_id": 2, "class_id": 1, "via": "B"})
    cycles = cycle_table(frames, detections, weights)
    closed = [cycle for cycle in cycles if cycle["complete"]]
    assert len(closed) == 1, cycles
    cycle = closed[0]
    assert abs(cycle["t_green_a_s"] - 5.0) < 1e-6, cycle
    assert abs(cycle["t_green_b_s"] - 5.0) < 1e-6, cycle
    assert abs(cycle["t_trans_s"] - 1.0) < 1e-6, cycle
    assert abs(cycle["idle_a_s"] - 2.0) < 1e-6, cycle
    assert cycle["residual_a"] == 2
    assert cycle["carro_a"] == 1 and cycle["moto_b"] == 1
    assert abs(cycle["ucp_a"] - 1.0) < 1e-6 and abs(cycle["ucp_b"] - 0.5) < 1e-6
    plan = shift_plan(cycles, {"adaptive": {"t_min_s": 10, "t_max_s": 60, "night_ucp_per_cycle_threshold": 4, "night_mode_shift": "madrugada"}}, "manha")
    assert plan["cycles_used"] == 1
    assert plan["night_mode"] is False
    night = shift_plan(cycles, {"adaptive": {"t_min_s": 1, "t_max_s": 60, "night_ucp_per_cycle_threshold": 4, "night_mode_shift": "madrugada"}}, "madrugada")
    assert night["night_mode"] is True
    mask = np.array([[[0, 0]], [[10, 0]], [[10, 10]], [[0, 10]]], dtype=np.int32)
    assert detection_rejected_by_mask(2, 2, 8, 8, mask, 0.5)
    assert not detection_rejected_by_mask(20, 20, 30, 30, mask, 0.5)
    reader = SignalReader(
        {
            "signal": {
                "hsv": {"day": {"s_min": 80, "v_min": 80, "green_h": [35, 85], "yellow_h": [18, 34], "red_h": [[0, 10], [170, 179]]}},
                "min_color_ratio": 0.08,
                "smooth_window": 3,
                "hysteresis_frames": 2,
                "infer_opposing_via": True,
                "via_a_light_indices": [0],
                "via_b_light_indices": [],
            }
        },
        "manha",
    )
    green = np.zeros((40, 40, 3), dtype=np.uint8)
    green[:] = (0, 255, 0)
    color, ratio = reader.classify_crop(green, (5, 5, 35, 35))
    assert color == "VERDE" and ratio > 0.5, (color, ratio)
    red = np.zeros((40, 40, 3), dtype=np.uint8)
    red[:] = (0, 0, 255)
    assert reader.classify_crop(red, (0, 0, 39, 39))[0] == "VERMELHO"
    yellow = np.zeros((40, 40, 3), dtype=np.uint8)
    yellow[:] = (0, 255, 255)
    assert reader.classify_crop(yellow, (0, 0, 39, 39))[0] == "AMARELO"
    stable = None
    for _ in range(4):
        stable = reader.read_frame(green, [(0, 0, 39, 39)])
    assert stable["state_a"] == "VERDE", stable
    assert stable["state_b"] == "VERMELHO"
    assert detect_shift("cruzamento_principal_meio_dia.mp4") == "meio_dia"
    assert detect_shift("cruzamento_principal_manha.mp4") == "manha"
    assert detect_shift("amanha_qualquer.mp4") == "default"
    log("self-test 05 ok")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    import pandas as pd
    import torch
    from ultralytics import YOLO

    cfg, _ = load_config(args.config)
    assert_taxonomy(cfg)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA indisponível no container. A inferência exige a GPU.")
    weights_path = resolve_path(cfg["paths"]["champion_weights"])
    if not weights_path.exists():
        raise SystemExit(f"Peso campeão ausente: {weights_path}. Rode o script 04.")
    raw_root = resolve_path(cfg["paths"]["raw_videos"]) / "test_principal"
    videos = sorted(path for path in raw_root.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_EXTS) if raw_root.exists() else []
    if not videos:
        raise SystemExit("Nenhum vídeo em data/raw_videos/test_principal/.")
    check_rois(cfg, videos)
    prepare_yolo()
    tracker = resolve_tracker(cfg)
    ucp = ucp_weights(cfg)
    metrics_dir = resolve_path(cfg["paths"]["outputs"]) / "metrics"
    clean_dir = metrics_dir / "clean_frames"
    clean_dir.mkdir(parents=True, exist_ok=True)
    import cv2

    all_frames = []
    all_dets = []
    all_cycles = []
    summaries = []
    plans = []
    for video in videos:
        model = YOLO(str(weights_path))
        result = process_video(model, video, cfg, tracker, ucp)
        del model
        torch.cuda.empty_cache()
        if result["clean"] is not None:
            cv2.imwrite(str(clean_dir / f"{result['shift']}.jpg"), result["clean"])
        all_frames.extend(result["frames"])
        all_dets.extend({key: value for key, value in det.items()} for det in result["detections"])
        for cycle in result["cycles"]:
            cycle_row = {"shift": result["shift"], "video": result["video"], **cycle}
            all_cycles.append(cycle_row)
        plan = result["plan"]
        greens = plan.get("greens") or {}
        demand = result["demand"]
        summaries.append(
            {
                "shift": result["shift"],
                "video": result["video"],
                "frames": len(result["frames"]),
                "fps": result["fps"],
                "duration_s": result["duration_s"],
                "rejected_mask": result["rejected_mask"],
                **demand,
                "cycles_complete": plan.get("cycles_closed", 0),
                "cycles_used": plan.get("cycles_used", 0),
                "t_cycle_s": plan.get("t_cycle_s"),
                "t_green_a_s": plan.get("t_green_a_s"),
                "t_green_b_s": plan.get("t_green_b_s"),
                "t_trans_s": plan.get("t_trans_s"),
                "ucp_cycle_mean_a": plan.get("ucp_cycle_mean_a"),
                "ucp_cycle_mean_b": plan.get("ucp_cycle_mean_b"),
                "idle_a_s": plan.get("idle_a_s"),
                "idle_b_s": plan.get("idle_b_s"),
                "residual_a_mean": plan.get("residual_a_mean"),
                "residual_b_mean": plan.get("residual_b_mean"),
                "t_green_a_adapt_s": greens.get("t_green_a"),
                "t_green_b_adapt_s": greens.get("t_green_b"),
                "t_green_a_formula_s": greens.get("t_green_a_formula"),
                "t_green_b_formula_s": greens.get("t_green_b_formula"),
                "bounds_adjusted": greens.get("bounds_adjusted"),
                "limits_infeasible": greens.get("limits_infeasible"),
                "idle_a_adapt_s": plan.get("idle_a_adapt_s"),
                "idle_b_adapt_s": plan.get("idle_b_adapt_s"),
                "idle_reduction_pct": plan.get("idle_reduction_pct"),
                "wait_fixed": plan.get("wait_fixed"),
                "wait_adapt": plan.get("wait_adapt"),
                "wait_reduction_pct": plan.get("wait_reduction_pct"),
                "night_mode": plan.get("night_mode", False),
                "notes": plan.get("note"),
                "formula": plan.get("formula"),
            }
        )
        plans.append({"shift": result["shift"], "video": result["video"], **{key: value for key, value in plan.items()}})
        log(
            f"{result['shift']}: frames={len(result['frames'])} detecções={len(result['detections'])} "
            f"máscara_rejeitou={result['rejected_mask']} ciclos={plan.get('cycles_used', 0)}"
        )
    pd.DataFrame(all_frames).to_csv(metrics_dir / "frame_log.csv", index=False)
    pd.DataFrame(all_dets).to_csv(metrics_dir / "detections.csv", index=False)
    pd.DataFrame(all_cycles).to_csv(metrics_dir / "cycle_metrics.csv", index=False)
    pd.DataFrame(summaries).to_csv(metrics_dir / "shift_summary.csv", index=False)
    document = {
        "assumptions": [
            "Verde ocioso medido: via verde, fila da própria via vazia e fila da via conflitante com ao menos um veículo.",
            "A estimativa adaptativa trata esse verde ocioso como a cauda do verde e remove a cauda primeiro quando o split encurta a fase.",
            "Alongar o verde não acrescenta ociosidade nessa estimativa.",
            "A espera estimada é UCP médio do ciclo vezes o tempo em que a via não está verde. A soma dos tempos de vermelho permanece; muda o peso.",
            "Fila residual é a contagem instantânea na ROI no primeiro frame da transição amarelo para vermelho.",
            "UCP do plano é a média, nos ciclos, dos veículos únicos daquele ciclo. O mix do turno usa veículos únicos no vídeo inteiro.",
            "Na madrugada, demanda média total por ciclo abaixo do limiar recomenda modo noturno sob demanda, sem substituir os números do split proporcional.",
        ],
        "shifts": plans,
    }
    (metrics_dir / "adaptive_plan.json").write_text(json.dumps(document, indent=2, default=str), encoding="utf-8")
    closed = sum(int(row.get("cycles_complete") or 0) for row in summaries)
    append_progress(
        "Script 05 — inferência e plano semafórico",
        "Comando: `docker compose run --rm vc-app python src/05_infer_and_analyze.py --config config.yaml`.\n\n"
        f"Vídeos: {len(videos)}. Ciclos fechados: {closed}. "
        "Tabelas em `outputs/metrics/shift_summary.csv`, `cycle_metrics.csv` e `adaptive_plan.json`.",
    )
    if closed == 0:
        raise SystemExit("Nenhum ciclo semafórico fechado. Os CSVs foram gravados para auditoria do sinal.")


if __name__ == "__main__":
    main()
