#!/usr/bin/env python3
"""Gráficos, heatmaps, recortes de erro, vídeo demo e docs/04.

Os números vêm dos CSV/JSON dos scripts 04 e 05. Este script não inventa
métrica: se um insumo não existe, o produto correspondente fica de fora e
o Markdown registra a ausência.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from utils.doc_writer import append_progress, fmt_num, load_config, log, md_table, now_stamp, prepare_yolo, resolve_path, write_markdown
from utils.traffic_logic import (
    TURNS,
    assert_taxonomy,
    denorm_points,
    detect_shift,
    point_in_polygon,
    render_rois,
    resolved_rois,
)

SHIFT_ORDER = ["manha", "meio_dia", "fim_tarde", "madrugada"]
SHIFT_LABEL = {
    "manha": "Manhã",
    "meio_dia": "Meio-dia",
    "fim_tarde": "Fim de tarde",
    "madrugada": "Madrugada",
    "default": "Default",
}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gera gráficos, heatmaps, recortes e o vídeo demo H.264.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--self-test", action="store_true", help="Gera um gráfico sintético em /tmp e testa o heatmap da máscara")
    return parser.parse_args()


def sample_indices(n_src: int, n_out: int) -> list[int]:
    import numpy as np

    if n_src <= 0 or n_out <= 0:
        return []
    if n_out >= n_src:
        return list(range(n_src))
    raw = [int(round(float(value))) for value in np.linspace(0, n_src - 1, n_out)]
    used = set()
    picked = []
    for idx in raw:
        if idx not in used and 0 <= idx < n_src:
            used.add(idx)
            picked.append(idx)
            continue
        found = None
        for delta in range(1, n_src):
            for cand in (idx - delta, idx + delta):
                if 0 <= cand < n_src and cand not in used:
                    found = cand
                    break
            if found is not None:
                break
        if found is None:
            break
        used.add(found)
        picked.append(found)
    return sorted(picked)


def save_chart(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")


def grouped_shift(summary):
    import pandas as pd

    order = [shift for shift in SHIFT_ORDER if shift in set(summary["shift"])]
    extra = [shift for shift in summary["shift"].unique() if shift not in order]
    return order + extra


def chart_mix(summary, dest: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    shifts = grouped_shift(summary)
    labels = [SHIFT_LABEL.get(shift, shift) for shift in shifts]
    series = {
        "carro": [float(summary.loc[summary["shift"] == shift, "unique_carro"].sum()) for shift in shifts],
        "moto": [float(summary.loc[summary["shift"] == shift, "unique_moto"].sum()) for shift in shifts],
        "pesado": [float(summary.loc[summary["shift"] == shift, "unique_pesado"].sum()) for shift in shifts],
    }
    colors = {"carro": "#4C78A8", "moto": "#F58518", "pesado": "#54A24B"}
    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = np.zeros(len(shifts))
    for name, values in series.items():
        ax.bar(labels, values, bottom=bottom, color=colors[name], label=name, width=0.7)
        bottom += np.asarray(values)
    ax.set_ylabel("Veículos únicos na ROI")
    ax.set_title("Mix veicular por turno")
    ax.legend()
    fig.tight_layout()
    save_chart(fig, dest)
    plt.close(fig)


def chart_ucp(summary, dest: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    shifts = grouped_shift(summary)
    labels = [SHIFT_LABEL.get(shift, shift) for shift in shifts]
    via_a = [float(summary.loc[summary["shift"] == shift, "ucp_cycle_mean_a"].mean()) for shift in shifts]
    via_b = [float(summary.loc[summary["shift"] == shift, "ucp_cycle_mean_b"].mean()) for shift in shifts]
    x = np.arange(len(shifts))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - 0.18, via_a, width=0.36, color="#4C78A8", label="Via A")
    ax.bar(x + 0.18, via_b, width=0.36, color="#E45756", label="Via B")
    ax.set_xticks(x, labels)
    ax.set_ylabel("UCP médio por ciclo")
    ax.set_title("Pressão de demanda por via e turno")
    ax.legend()
    fig.tight_layout()
    save_chart(fig, dest)
    plt.close(fig)


def chart_idle(summary, dest: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    shifts = grouped_shift(summary)
    labels = [SHIFT_LABEL.get(shift, shift) for shift in shifts]
    fixed, adapt = [], []
    for shift in shifts:
        part = summary.loc[summary["shift"] == shift]
        fixed.append(float(part["idle_a_s"].fillna(0).sum() + part["idle_b_s"].fillna(0).sum()))
        adapt.append(float(part["idle_a_adapt_s"].fillna(0).sum() + part["idle_b_adapt_s"].fillna(0).sum()))
    x = np.arange(len(shifts))
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - 0.18, fixed, width=0.36, color="#4C78A8", label="Ciclo fixo medido")
    ax.bar(x + 0.18, adapt, width=0.36, color="#54A24B", label="Proposta adaptativa")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Verde ocioso acumulado (s)")
    ax.set_title("Verde ocioso: ciclo fixo e proposta adaptativa")
    ax.legend()
    fig.tight_layout()
    save_chart(fig, dest)
    plt.close(fig)


def chart_detection(payload: dict, dest: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    models = payload.get("models") or []
    if not models:
        return
    labels = [item["name"] for item in models]
    metrics = ["map50", "map5095", "f1_macro"]
    titles = ["mAP@0.5", "mAP@0.5:0.95", "F1 macro"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    x = np.arange(len(labels))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11, 6))
    for offset, (key, title, color) in enumerate(zip(metrics, titles, colors)):
        values = [item["metrics"].get(key) or 0.0 for item in models]
        ax.bar(x + (offset - 1) * width, values, width=width, color=color, label=title)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Pontuação")
    ax.set_title("Detecção no teste: zero-shot e fine-tuned")
    ax.legend()
    fig.tight_layout()
    save_chart(fig, dest)
    plt.close(fig)


def build_heatmap(frame, points, polygon, sigma: float):
    import cv2
    import numpy as np

    heat = np.zeros(frame.shape[:2], dtype=np.float32)
    height, width = frame.shape[:2]
    for xn, yn in points:
        x = int(np.clip(round(float(xn) * (width - 1)), 0, width - 1))
        y = int(np.clip(round(float(yn) * (height - 1)), 0, height - 1))
        if point_in_polygon(x, y, polygon):
            continue
        heat[y, x] += 1.0
    if sigma > 0:
        heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    if len(polygon) >= 3:
        cv2.fillPoly(heat, [polygon], 0)
    peak = float(heat.max()) if heat.size else 0.0
    if peak <= 0:
        return frame.copy(), 0
    colored = cv2.applyColorMap((np.clip(heat / peak, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    blended = cv2.addWeighted(frame, 0.55, colored, 0.45, 0)
    overlay = frame.copy()
    active = heat > 0
    overlay[active] = blended[active]
    if len(polygon) >= 3:
        stencil = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(stencil, [polygon], 255)
        overlay[stencil > 0] = frame[stencil > 0]
    return overlay, int((heat > 0).sum())


def draw_hud(image, lines: list[str]):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    if not Path(FONT).exists():
        y = 24
        for line in lines:
            cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            y += 22
        return image
    font = ImageFont.truetype(FONT, 20)
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil, "RGBA")
    y = 8
    for line in lines:
        box = draw.textbbox((12, y), line, font=font)
        draw.rectangle([box[0] - 4, box[1] - 2, box[2] + 4, box[3] + 2], fill=(0, 0, 0, 170))
        draw.text((12, y), line, fill=(255, 255, 255, 255), font=font)
        y += 26
    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


def draw_signal(image, state: str, origin: tuple[int, int]) -> None:
    import cv2

    colors = {"VERMELHO": (40, 40, 220), "AMARELO": (40, 220, 240), "VERDE": (40, 200, 40)}
    for index, name in enumerate(("VERMELHO", "AMARELO", "VERDE")):
        center = (origin[0], origin[1] + index * 28)
        active = state == name
        cv2.circle(image, center, 10, colors[name] if active else (70, 70, 70), -1, cv2.LINE_AA)
        cv2.circle(image, center, 10, (240, 240, 240), 1, cv2.LINE_AA)


def ensure_tracker(cfg: dict) -> Path:
    import ultralytics
    import yaml

    custom_path = resolve_path(cfg["paths"]["bytetrack"])
    custom = yaml.safe_load(custom_path.read_text(encoding="utf-8")) or {}
    default_path = Path(ultralytics.__file__).resolve().parent / "cfg" / "trackers" / "bytetrack.yaml"
    base = yaml.safe_load(default_path.read_text(encoding="utf-8")) if default_path.exists() else {}
    base = base or {}
    base.update({key: value for key, value in custom.items() if value is not None})
    base["tracker_type"] = "bytetrack"
    base["track_buffer"] = 60
    dest = resolve_path(cfg["paths"]["runs"]) / "bytetrack_resolved.yaml"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    return dest


def videos_by_shift(raw_root: Path) -> dict[str, list[Path]]:
    found = {shift: [] for shift in SHIFT_ORDER}
    if not raw_root.exists():
        return found
    for path in sorted(raw_root.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            found.setdefault(detect_shift(path.name), []).append(path)
    return found


def busiest_start(frame_log, video_name: str, duration_s: float, fps: float) -> int:
    import numpy as np

    if frame_log is None or frame_log.empty:
        return 0
    rows = frame_log.loc[frame_log["video"] == video_name].sort_values("frame_idx")
    if rows.empty:
        return 0
    window = max(1, int(round(duration_s * fps)))
    counts = (rows["n_via_a"].fillna(0) + rows["n_via_b"].fillna(0)).to_numpy()
    if len(counts) <= window:
        return int(rows["frame_idx"].iloc[0])
    rolled = np.convolve(counts, np.ones(window), mode="valid")
    return int(rows["frame_idx"].iloc[int(np.argmax(rolled))])


def annotate_frame(frame, result, rois, reader, shift: str):
    from utils.traffic_logic import base_point, which_via, detection_rejected_by_mask, denorm_points as _denorm

    image = render_rois(frame, rois, alpha=0.28)
    height, width = image.shape[:2]
    mask = _denorm(rois.get("static_mask_polygon") or [], width, height)
    roi_a = _denorm(rois.get("roi_via_a") or [], width, height)
    roi_b = _denorm(rois.get("roi_via_b") or [], width, height)
    import cv2

    boxes = result.boxes
    n_a = n_b = 0
    ucp = 0.0
    weights = {0: 1.0, 1: 0.5, 2: 2.5}
    names = {0: "carro", 1: "moto", 2: "pesado"}
    palette = {0: (90, 170, 70), 1: (40, 170, 255), 2: (40, 140, 230)}
    if boxes is not None and len(boxes):
        xyxy = boxes.xyxy.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        ids = boxes.id.detach().cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(xyxy)
        for box, class_id, track_id in zip(xyxy, classes, ids):
            x1, y1, x2, y2 = [float(value) for value in box]
            if detection_rejected_by_mask(x1, y1, x2, y2, mask, 0.5):
                continue
            bx, by = base_point(x1, y1, x2, y2)
            via = which_via(bx, by, roi_a, roi_b)
            if via == "A":
                n_a += 1
                ucp += weights.get(int(class_id), 0.0)
            elif via == "B":
                n_b += 1
                ucp += weights.get(int(class_id), 0.0)
            color = palette.get(int(class_id), (200, 200, 200))
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2, cv2.LINE_AA)
            cv2.putText(
                image,
                f"{names.get(int(class_id), '?')} {int(track_id)}",
                (int(x1), max(16, int(y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    lights = []
    from utils.traffic_logic import denorm_rect

    for rect in rois.get("traffic_light_rois") or []:
        lights.append(denorm_rect(rect, width, height))
    signal = reader.read_frame(frame, lights)
    return image, signal, n_a, n_b, ucp


def render_demo(cfg: dict, frame_log, videos: dict[str, list[Path]]) -> dict | None:
    import cv2
    import torch
    from ultralytics import YOLO

    from utils.signal_reader import SignalReader

    required = SHIFT_ORDER
    chosen = {}
    for shift in required:
        options = videos.get(shift) or []
        if not options:
            log(f"Demo sem o vídeo do turno {shift}.")
            return None
        chosen[shift] = options[0]
    if not torch.cuda.is_available():
        log("Demo não gerado: CUDA indisponível.")
        return None
    weights = resolve_path(cfg["paths"]["champion_weights"])
    if not weights.exists():
        log("Demo não gerado: models/best.pt ausente.")
        return None
    prepare_yolo()
    demo_cfg = cfg.get("demo") or {}
    duration = float(demo_cfg.get("duration_s", 52))
    fps_out = int(demo_cfg.get("fps", 10))
    panel_w = int(demo_cfg.get("panel_w", 960))
    panel_h = int(demo_cfg.get("panel_h", 540))
    n_out = int(round(duration * fps_out))
    tracker = ensure_tracker(cfg)
    tmp = Path("/tmp/vc_demo/panels")
    if tmp.exists():
        import shutil

        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    for shift, video in chosen.items():
        capture = cv2.VideoCapture(str(video))
        video_fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0) or 30.0
        start = busiest_start(frame_log, video.name, duration, video_fps)
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        n_src = max(n_out, int(round(duration * video_fps)))
        keep = set(sample_indices(n_src, n_out))
        model = YOLO(str(weights))
        reader = SignalReader(cfg, shift)
        rois = resolved_rois(cfg, shift)
        saved = []
        log(f"Demo {shift}: janela a partir do frame {start}, {n_src} frames de inferência.")
        for index in range(n_src):
            ok, frame = capture.read()
            if not ok:
                break
            output = model.track(
                frame,
                persist=True,
                tracker=str(tracker),
                conf=float(cfg["tracking"]["conf"]),
                iou=float(cfg["tracking"]["iou"]),
                imgsz=int(cfg["tracking"]["imgsz"]),
                device=cfg["training"]["device"],
                classes=[0, 1, 2],
                verbose=False,
            )
            result = output[0] if isinstance(output, list) else output
            annotated, signal, n_a, n_b, ucp = annotate_frame(frame, result, rois, reader, shift)
            if index not in keep:
                continue
            panel = cv2.resize(annotated, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            draw_signal(panel, signal["state_a"], (panel_w - 36, 36))
            via_b_note = "Via B inferida" if signal["inferred_b"] else "Via B medida"
            panel = draw_hud(
                panel,
                [
                    SHIFT_LABEL.get(shift, shift),
                    f"Via A: {signal['state_a']}",
                    f"{via_b_note}: {signal['state_b']}",
                    f"Fila A {n_a}   Fila B {n_b}",
                    f"UCP na fila {ucp:.1f}",
                ],
            )
            dest = tmp / shift / f"{len(saved):04d}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            saved.append(dest)
            if index and index % 200 == 0:
                log(f"  {shift}: {index}/{n_src}")
        capture.release()
        del model
        torch.cuda.empty_cache()
        if not saved:
            log(f"Demo sem frames úteis em {shift}.")
            return None
        while len(saved) < n_out:
            duplicate = tmp / shift / f"{len(saved):04d}.jpg"
            duplicate.write_bytes(saved[-1].read_bytes())
            saved.append(duplicate)
    raw = Path("/tmp/vc_demo/demo_raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (panel_w * 2, panel_h * 2))
    if not writer.isOpened():
        raise RuntimeError("OpenCV não abriu o VideoWriter mp4v.")
    positions = [(0, 0), (panel_w, 0), (0, panel_h), (panel_w, panel_h)]
    for index in range(n_out):
        mosaic = __import__("numpy").zeros((panel_h * 2, panel_w * 2, 3), dtype="uint8")
        for shift, (x, y) in zip(required, positions):
            panel = cv2.imread(str(tmp / shift / f"{index:04d}.jpg"))
            if panel is None:
                continue
            mosaic[y : y + panel_h, x : x + panel_w] = panel
        writer.write(mosaic)
    writer.release()
    dest = resolve_path(cfg["paths"]["outputs"]) / "demo_video" / "demo_final.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    crf = int(demo_cfg.get("crf", 24))
    limit = float(demo_cfg.get("max_size_mb", 45)) * 1024 * 1024
    while True:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            check=True,
        )
        if dest.stat().st_size <= limit or crf >= 40:
            break
        crf += 4
        log(f"Demo acima do limite; reencodando com CRF {crf}.")
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,duration",
            "-of",
            "json",
            str(dest),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    info = json.loads(probe.stdout)["streams"][0]
    info["size_mb"] = dest.stat().st_size / (1024 * 1024)
    info["crf"] = crf
    info["path"] = str(dest)
    log(
        f"Demo {info.get('codec_name')} {info.get('pix_fmt')} "
        f"{fmt_num(info.get('duration'), 2)}s {fmt_num(info['size_mb'], 2)} MB CRF {crf}"
    )
    return info


def export_errors(cfg: dict, detections, videos: dict[str, list[Path]]) -> dict[str, int]:
    import cv2

    tracking = cfg.get("tracking") or {}
    buckets = {"low_confidence": [], "potential_fp": [], "hard_positives": []}
    if detections is None or detections.empty:
        return {name: 0 for name in buckets}
    for row in detections.itertuples(index=False):
        conf = float(row.conf)
        frames = int(row.track_frames)
        if float(tracking.get("low_conf_min", 0.25)) <= conf <= float(tracking.get("low_conf_max", 0.45)):
            buckets["low_confidence"].append(row)
        if frames <= int(tracking.get("ephemeral_max_frames", 2)):
            buckets["potential_fp"].append(row)
        small = float(row.area_fraction) <= float(tracking.get("hard_max_area_fraction", 0.004))
        near = float(row.mask_distance_px) <= float(tracking.get("hard_mask_margin_px", 48))
        if (small or near) and conf >= float(tracking.get("hard_min_conf", 0.5)) and frames >= int(tracking.get("hard_min_track_frames", 5)):
            buckets["hard_positives"].append(row)
    root = resolve_path(cfg["paths"]["outputs"]) / "error_analysis"
    counts = {}
    by_video = {}
    for shift, paths in videos.items():
        for path in paths:
            by_video[path.name] = path
    for name, rows in buckets.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.jpg"):
            old.unlink()
        chosen = []
        per_shift = {}
        ordered = rows
        if name == "low_confidence":
            ordered = sorted(rows, key=lambda item: abs(float(item.conf) - 0.35))
        elif name == "potential_fp":
            ordered = sorted(rows, key=lambda item: float(item.conf), reverse=True)
        else:
            ordered = sorted(rows, key=lambda item: float(item.area_fraction))
        for row in ordered:
            shift = row.shift
            per_shift.setdefault(shift, 0)
            if per_shift[shift] >= 8 or len(chosen) >= 32:
                continue
            if row.video not in by_video:
                continue
            per_shift[shift] += 1
            chosen.append(row)
        wanted = {}
        for row in chosen:
            wanted.setdefault(row.video, {})[int(row.frame_idx)] = wanted.setdefault(row.video, {}).get(int(row.frame_idx), [])
            wanted[row.video][int(row.frame_idx)].append(row)
        saved = 0
        for video_name, frames in wanted.items():
            capture = cv2.VideoCapture(str(by_video[video_name]))
            index = 0
            pending = dict(frames)
            while pending:
                ok, frame = capture.read()
                if not ok:
                    break
                if index in pending:
                    for row in pending.pop(index):
                        x1, y1, x2, y2 = float(row.x1), float(row.y1), float(row.x2), float(row.y2)
                        pad_x = 0.35 * (x2 - x1)
                        pad_y = 0.35 * (y2 - y1)
                        height, width = frame.shape[:2]
                        cx1 = max(0, int(x1 - pad_x))
                        cy1 = max(0, int(y1 - pad_y))
                        cx2 = min(width, int(x2 + pad_x))
                        cy2 = min(height, int(y2 + pad_y))
                        crop = frame[cy1:cy2, cx1:cx2].copy()
                        if crop.size == 0:
                            continue
                        cv2.rectangle(crop, (int(x1) - cx1, int(y1) - cy1), (int(x2) - cx1, int(y2) - cy1), (40, 220, 255), 2)
                        filename = f"{row.shift}_f{int(row.frame_idx):06d}_{row.class_name}_{float(row.conf):.2f}.jpg"
                        cv2.imwrite(str(folder / filename), crop)
                        saved += 1
                index += 1
            capture.release()
        counts[name] = saved
        log(f"Recortes {name}: {saved}")
    return counts


def render_doc(cfg: dict, summary, plan: dict | None, detection: dict | None, produced: dict, demo: dict | None, missing: list[str]) -> str:
    shift_rows = []
    if summary is not None and not summary.empty:
        for row in summary.itertuples(index=False):
            shift_rows.append(
                [
                    SHIFT_LABEL.get(row.shift, row.shift),
                    row.video,
                    int(row.frames),
                    fmt_num(row.duration_s, 1),
                    int(row.unique_carro),
                    int(row.unique_moto),
                    int(row.unique_pesado),
                    fmt_num(row.ucp_cycle_mean_a, 2),
                    fmt_num(row.ucp_cycle_mean_b, 2),
                    fmt_num(row.idle_a_s, 1),
                    fmt_num(row.idle_b_s, 1),
                    fmt_num(row.residual_a_mean, 2),
                    fmt_num(row.residual_b_mean, 2),
                    int(row.rejected_mask),
                ]
            )
    plan_rows = []
    formulas = []
    if summary is not None and not summary.empty:
        for row in summary.itertuples(index=False):
            plan_rows.append(
                [
                    SHIFT_LABEL.get(row.shift, row.shift),
                    fmt_num(row.t_cycle_s, 2),
                    fmt_num(row.t_green_a_s, 2),
                    fmt_num(row.t_green_b_s, 2),
                    fmt_num(row.t_green_a_adapt_s, 2),
                    fmt_num(row.t_green_b_adapt_s, 2),
                    fmt_num(row.idle_reduction_pct, 1),
                    fmt_num(row.wait_reduction_pct, 1),
                    "sim" if str(row.night_mode).strip().lower() in {"1", "true", "sim", "yes"} else "não",
                ]
            )
            if isinstance(row.formula, str) and row.formula and row.formula != "nan":
                formulas.append(f"- **{SHIFT_LABEL.get(row.shift, row.shift)}:** {row.formula}")
    links = []
    for label, relative in produced.items():
        links.append(f"- [{label}]({relative})")
    demo_text = "O vídeo demo não foi gerado nesta execução."
    if demo:
        duration = float(demo.get("duration") or 0)
        demo_text = (
            f"`outputs/demo_video/demo_final.mp4`: codec {demo.get('codec_name')}, pixel {demo.get('pix_fmt')}, "
            f"{demo.get('width')}x{demo.get('height')}, {fmt_num(duration, 2)} s, {fmt_num(demo.get('size_mb'), 2)} MB, CRF {demo.get('crf')}."
        )
    missing_text = "\n".join(f"- {item}" for item in missing) if missing else "- Nenhum insumo obrigatório em falta."
    assumptions = ""
    if plan and plan.get("assumptions"):
        assumptions = "\n".join(f"- {item}" for item in plan["assumptions"])
    return f"""# Análise semafórica e resultados

Gerado por `src/06_generate_visuals_and_demo.py` em {now_stamp()}.
Comando: `docker compose run --rm vc-app python src/06_generate_visuals_and_demo.py --config config.yaml`.

## O quê

Resultados por turno: volume, UCP, verde ocioso, fila residual e a proposta de split. Os gráficos e o vídeo só aparecem quando o insumo correspondente existe.

## Como

UCP: moto {cfg['ucp']['moto']}, carro {cfg['ucp']['carro']}, pesado {cfg['ucp']['pesado']}.
Limites do verde adaptativo: {cfg['adaptive']['t_min_s']} s a {cfg['adaptive']['t_max_s']} s.
Limiar do modo noturno: {cfg['adaptive']['night_ucp_per_cycle_threshold']} UCP por ciclo.

{assumptions or "As premissas do plano entram no JSON quando o script 05 roda."}

## Resultados por turno

{md_table(["turno", "vídeo", "frames", "duração (s)", "carro", "moto", "pesado", "UCP/ciclo A", "UCP/ciclo B", "ocioso A (s)", "ocioso B (s)", "fila residual A", "fila residual B", "rejeitados pela máscara"], shift_rows) if shift_rows else "Ainda não há `outputs/metrics/shift_summary.csv`."}

Contagens de carro, moto e pesado são veículos únicos no vídeo inteiro cuja base entrou na ROI. UCP/ciclo é a média dos ciclos usados no plano.

## Plano adaptativo

{md_table(["turno", "ciclo (s)", "verde A fixo", "verde B fixo", "verde A adapt.", "verde B adapt.", "redução do ocioso (%)", "redução da espera (%)", "modo noturno"], plan_rows) if plan_rows else "Sem plano calculado."}

### Memória de cálculo

{chr(10).join(formulas) if formulas else "Sem fórmula numérica ainda. Ela é gravada pelo script 05 em `shift_summary.csv`."}

A redução do verde ocioso aplica a regra da cauda sobre os ciclos observados. A redução da espera é UCP médio vezes a mudança do tempo em que a via não está verde. Não é uma simulação de chegadas veículo a veículo.

## Evidências

{chr(10).join(links) if links else "- Nenhum arquivo de evidência foi gerado nesta execução."}

## Vídeo demo

{demo_text}

O mosaico é 2×2, na ordem manhã, meio-dia, fim de tarde e madrugada. Os ids do ByteTrack nesse vídeo nascem no trecho exibido. Os ids do `detections.csv` cobrem o vídeo inteiro.

## Limitações

- As imagens vêm do GTA VI. O semáforo e o detector não foram medidos numa câmera de rua.
- A leitura HSV usa a lente calibrada. Se a via B não tem retângulo próprio, o estado dela é o complemento da via A, e o amarelo da via B não aparece.
- O heatmap soma coordenadas normalizadas de todos os turnos sobre um frame de referência. Um deslocamento de câmera entre gravações não é homografado.
- A máscara zera o Jason no heatmap e tira da fila qualquer caixa cujo centro caia nela, ou cuja interseção passe de 50%.
- O modo noturno é uma recomendação quando a demanda média do ciclo fica abaixo do limiar. Ele não substitui os segundos do split proporcional na tabela.

## Insumos em falta

{missing_text}
"""


def self_test() -> None:
    import cv2
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    summary = pd.DataFrame(
        [
            {
                "shift": "manha",
                "unique_carro": 10,
                "unique_moto": 2,
                "unique_pesado": 1,
                "ucp_cycle_mean_a": 8,
                "ucp_cycle_mean_b": 3,
                "idle_a_s": 12,
                "idle_b_s": 4,
                "idle_a_adapt_s": 5,
                "idle_b_adapt_s": 4,
            }
        ]
    )
    dest = Path("/tmp/vc_chart_selftest.png")
    chart_mix(summary, dest)
    assert dest.exists() and dest.stat().st_size > 1000
    plt.close("all")
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    polygon = denorm_points([[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]], 40, 40)
    heat_image, active = build_heatmap(frame, [(0.1, 0.1), (0.8, 0.8)], polygon, sigma=1)
    assert heat_image[2, 2].tolist() == [30, 30, 30]
    assert heat_image[30, 30].tolist() != [30, 30, 30]
    assert active > 0
    assert len(sample_indices(30, 10)) == 10
    assert detect_shift("cruzamento_principal_fim_tarde.mp4") == "fim_tarde"
    log("self-test 06 ok")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    import pandas as pd

    cfg, _ = load_config(args.config)
    assert_taxonomy(cfg)
    outputs = resolve_path(cfg["paths"]["outputs"])
    metrics = outputs / "metrics"
    charts = outputs / "charts"
    heatmaps = outputs / "heatmaps"
    charts.mkdir(parents=True, exist_ok=True)
    heatmaps.mkdir(parents=True, exist_ok=True)
    produced = {}
    missing = []
    summary = None
    summary_path = metrics / "shift_summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        if summary.empty:
            summary = None
            missing.append("shift_summary.csv está vazio")
    else:
        missing.append("outputs/metrics/shift_summary.csv (script 05)")
    if summary is not None:
        chart_mix(summary, charts / "01_mix_veicular_por_turno.png")
        produced["Mix veicular"] = "../outputs/charts/01_mix_veicular_por_turno.png"
        if {"ucp_cycle_mean_a", "ucp_cycle_mean_b"}.issubset(summary.columns):
            chart_ucp(summary, charts / "02_pressao_ucp_por_via.png")
            produced["Pressão em UCP"] = "../outputs/charts/02_pressao_ucp_por_via.png"
        if {"idle_a_adapt_s", "idle_b_adapt_s"}.issubset(summary.columns) and summary["idle_a_adapt_s"].notna().any():
            chart_idle(summary, charts / "03_verde_ocioso_fixo_vs_adaptativo.png")
            produced["Verde ocioso"] = "../outputs/charts/03_verde_ocioso_fixo_vs_adaptativo.png"
    detection = None
    detection_path = metrics / "detection_comparison.json"
    if detection_path.exists():
        detection = json.loads(detection_path.read_text(encoding="utf-8"))
        if detection.get("models"):
            chart_detection(detection, charts / "04_metricas_deteccao_zeroshot_vs_finetuned.png")
            produced["Métricas de detecção"] = "../outputs/charts/04_metricas_deteccao_zeroshot_vs_finetuned.png"
        else:
            missing.append("detection_comparison.json sem modelos")
    else:
        missing.append("outputs/metrics/detection_comparison.json (script 04)")
    plan = None
    plan_path = metrics / "adaptive_plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        produced["Plano adaptativo"] = "../outputs/metrics/adaptive_plan.json"
    else:
        missing.append("outputs/metrics/adaptive_plan.json (script 05)")
    detections = None
    detections_path = metrics / "detections.csv"
    if detections_path.exists():
        detections = pd.read_csv(detections_path)
        produced["Detecções"] = "../outputs/metrics/detections.csv"
    else:
        missing.append("outputs/metrics/detections.csv (script 05)")
    reference_shift = str((cfg.get("heatmap") or {}).get("reference_shift", "manha"))
    clean = metrics / "clean_frames" / f"{reference_shift}.jpg"
    if not clean.exists():
        alternatives = sorted((metrics / "clean_frames").glob("*.jpg")) if (metrics / "clean_frames").exists() else []
        clean = alternatives[0] if alternatives else None
    if detections is not None and clean is not None:
        import cv2

        frame = cv2.imread(str(clean))
        if frame is None:
            missing.append(f"frame limpo ilegível: {clean}")
        else:
            height, width = frame.shape[:2]
            polygon = denorm_points(resolved_rois(cfg, reference_shift).get("static_mask_polygon") or [], width, height)
            sigma = float((cfg.get("heatmap") or {}).get("sigma", 18))
            points = list(zip(detections["base_x"], detections["base_y"]))
            general, _ = build_heatmap(frame, points, polygon, sigma)
            cv2.imwrite(str(heatmaps / "heatmap_geral.png"), general)
            produced["Heatmap geral"] = "../outputs/heatmaps/heatmap_geral.png"
            heavy = detections.loc[detections["class_name"] == "pesado"]
            pesado, _ = build_heatmap(frame, list(zip(heavy["base_x"], heavy["base_y"])), polygon, sigma)
            cv2.imwrite(str(heatmaps / "heatmap_pesado.png"), pesado)
            produced["Heatmap de pesados"] = "../outputs/heatmaps/heatmap_pesado.png"
    else:
        if clean is None:
            missing.append("frame limpo em outputs/metrics/clean_frames/ (script 05)")
    videos = videos_by_shift(resolve_path(cfg["paths"]["raw_videos"]) / "test_principal")
    if detections is not None:
        counts = export_errors(cfg, detections, videos)
        for name, count in counts.items():
            if count:
                produced[f"Recortes {name}"] = f"../outputs/error_analysis/{name}/"
    frame_log = None
    frame_log_path = metrics / "frame_log.csv"
    if frame_log_path.exists():
        frame_log = pd.read_csv(frame_log_path)
    demo = None
    try:
        demo = render_demo(cfg, frame_log, videos)
    except Exception as exc:
        missing.append(f"vídeo demo falhou: {exc}")
        log(f"Demo falhou: {exc}")
    if demo:
        produced["Vídeo demo"] = "../outputs/demo_video/demo_final.mp4"
        duration = float(demo.get("duration") or 0)
        if demo.get("codec_name") != "h264" or demo.get("pix_fmt") != "yuv420p":
            missing.append(f"demo fora de H.264/yuv420p: {demo.get('codec_name')} {demo.get('pix_fmt')}")
        if not (45 <= duration <= 60):
            missing.append(f"duração do demo fora de 45–60 s: {duration}")
        if demo.get("size_mb", 99) >= 45:
            missing.append(f"demo com {demo.get('size_mb'):.2f} MB, acima de 45 MB")
    else:
        missing.append("outputs/demo_video/demo_final.mp4")
    for shift in SHIFT_ORDER:
        if not videos.get(shift):
            missing.append(f"vídeo de teste do turno {shift}")
    doc = render_doc(cfg, summary, plan, detection, produced, demo, missing)
    doc_path = resolve_path(cfg["paths"]["docs"]) / "04_ANALISE_SEMAFORICA_E_RESULTADOS.md"
    write_markdown(doc_path, doc)
    log(f"Documento atualizado: {doc_path}")
    append_progress(
        "Script 06 — visuais e demo",
        "Comando: `docker compose run --rm vc-app python src/06_generate_visuals_and_demo.py --config config.yaml`.\n\n"
        f"Evidências geradas: {len(produced)}. Pendências: {len(missing)}.",
    )
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
