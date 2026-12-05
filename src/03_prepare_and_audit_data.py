#!/usr/bin/env python3
"""Audita o dataset YOLO e reescreve docs/02_DADOS_E_PREPROCESSAMENTO.md.

Confere par imagem/rótulo, caixas, vazamento entre splits, contagem por
classe e a fração de frames sem veículo. Não altera os rótulos.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from utils.doc_writer import append_progress, fmt_num, load_config, log, md_table, now_stamp, resolve_path, write_markdown
from utils.traffic_logic import CLASS_NAMES, TURNS, assert_taxonomy, resolved_rois, rois_configured

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita o dataset YOLO e atualiza docs/02.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--self-test", action="store_true", help="Audita um dataset sintético temporário")
    return parser.parse_args()


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_label(path: Path) -> tuple[list[dict], list[dict]]:
    rows = []
    issues = []
    text = path.read_text(encoding="utf-8")
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            issues.append({"file": str(path), "line": line_no, "reason": "a linha não tem 5 campos"})
            continue
        try:
            class_id = int(float(parts[0]))
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            issues.append({"file": str(path), "line": line_no, "reason": "número inválido"})
            continue
        if class_id not in CLASS_NAMES:
            issues.append({"file": str(path), "line": line_no, "reason": f"classe {class_id} fora de 0, 1, 2"})
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            issues.append({"file": str(path), "line": line_no, "reason": "caixa fora de (0, 1] ou centro fora de [0, 1]"})
            continue
        if xc - bw / 2.0 < -1e-3 or xc + bw / 2.0 > 1.0 + 1e-3 or yc - bh / 2.0 < -1e-3 or yc + bh / 2.0 > 1.0 + 1e-3:
            issues.append({"file": str(path), "line": line_no, "reason": "caixa ultrapassa a borda da imagem"})
            continue
        rows.append({"class_id": class_id, "xc": xc, "yc": yc, "w": bw, "h": bh})
    return rows, issues


def audit_dataset(dataset: Path) -> dict:
    report = {"splits": {}, "invalid_boxes": [], "leakage": [], "manifest_issues": [], "image_total": 0}
    hashes: dict[str, list[str]] = {}
    stems: dict[str, set[str]] = {}
    for split in SPLITS:
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        images = sorted(path for path in image_dir.glob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTS) if image_dir.exists() else []
        labels = sorted(path for path in label_dir.glob("*.txt") if path.is_file()) if label_dir.exists() else []
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        missing = sorted(image_stems - label_stems)
        orphans = sorted(label_stems - image_stems)
        counts = {name: 0 for name in CLASS_NAMES.values()}
        background = 0
        unreadable = []
        split_stems = set()
        try:
            import cv2
        except ImportError:
            cv2 = None
        for image in images:
            if cv2 is not None:
                decoded = cv2.imread(str(image))
                if decoded is None:
                    unreadable.append(image.name)
            digest = file_md5(image)
            hashes.setdefault(digest, []).append(f"{split}/{image.name}")
            parts = image.stem.split("__")
            video_stem = "__".join(parts[1:-1]) if len(parts) >= 3 else image.stem
            split_stems.add(video_stem)
        stems[split] = split_stems
        for label in labels:
            if label.stem not in image_stems:
                continue
            boxes, issues = parse_label(label)
            report["invalid_boxes"].extend(issues)
            if not boxes and not issues:
                background += 1
            elif not boxes and issues:
                pass
            for box in boxes:
                counts[CLASS_NAMES[box["class_id"]]] += 1
            if boxes and not any(issue["file"] == str(label) for issue in issues):
                pass
            if not boxes and label.stem in image_stems and not issues:
                pass
        # Frames com caixa inválida e nenhuma caixa válida também contam como não-background.
        empty_and_clean = 0
        for label in labels:
            if label.stem not in image_stems:
                continue
            boxes, issues = parse_label(label)
            if not boxes and not issues:
                empty_and_clean += 1
        background = empty_and_clean
        total = len(images)
        report["splits"][split] = {
            "images": total,
            "labels": len(labels),
            "background": background,
            "background_pct": (background / total) if total else 0.0,
            "class_counts": counts,
            "missing_labels": missing,
            "orphan_labels": orphans,
            "unreadable": unreadable,
        }
        report["image_total"] += total
    for digest, places in hashes.items():
        splits_hit = {place.split("/", 1)[0] for place in places}
        if len(splits_hit) > 1:
            report["leakage"].append({"type": "md5", "detail": f"{digest} em {', '.join(places)}"})
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            shared = stems[left] & stems[right]
            shared.discard("")
            for stem in sorted(shared):
                report["leakage"].append({"type": "video_stem", "detail": f"{stem} aparece em {left} e {right}"})
    manifest = dataset / "manifest.csv"
    if manifest.exists():
        import pandas as pd

        table = pd.read_csv(manifest)
        required = {"filename", "split", "source_video"}
        if not required.issubset(table.columns):
            report["manifest_issues"].append("manifest.csv sem as colunas filename, split e source_video")
        else:
            by_source: dict[str, set[str]] = {}
            for row in table.itertuples(index=False):
                by_source.setdefault(str(row.source_video), set()).add(str(row.split))
                image = dataset / "images" / str(row.split) / str(row.filename)
                if not image.exists():
                    report["manifest_issues"].append(f"manifesto aponta arquivo ausente: {row.split}/{row.filename}")
            for source, splits_hit in sorted(by_source.items()):
                if len(splits_hit) > 1:
                    report["leakage"].append(
                        {"type": "source_video", "detail": f"{source} está nos splits {', '.join(sorted(splits_hit))}"}
                    )
    return report


def probe_videos(raw_root: Path) -> list[dict]:
    rows = []
    if not raw_root.exists():
        return rows
    import cv2

    for path in sorted(raw_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        capture = cv2.VideoCapture(str(path))
        opened = capture.isOpened()
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) if opened else 0.0
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if opened else 0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0) if opened else 0
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0) if opened else 0
        capture.release()
        duration = (frames / fps) if fps else 0.0
        rows.append(
            {
                "video": path.relative_to(raw_root).as_posix(),
                "fps": fps,
                "frames": frames,
                "duration_s": duration,
                "width": width,
                "height": height,
                "opened": opened,
            }
        )
    return rows


def candidate_summary(frames_root: Path) -> list[dict]:
    path = frames_root / "candidates.csv"
    if not path.exists():
        return []
    import pandas as pd

    table = pd.read_csv(path)
    rows = []
    for split, group in table.groupby("split"):
        kept = int(group["kept"].sum()) if "kept" in group.columns else 0
        rows.append(
            {
                "split": split,
                "candidates": int(len(group)),
                "kept": kept,
                "negatives_kept": int(((group["kept"]) & (group["is_negative"])).sum()) if "kept" in group.columns else 0,
            }
        )
    return rows


def roi_rows(cfg: dict) -> list[list[object]]:
    rows = []
    for turn in TURNS:
        rois = resolved_rois(cfg, turn)
        own = (cfg.get("rois") or {}).get(turn)
        origin = "próprio" if turn == "default" or (isinstance(own, dict) and own) else "herda default"
        rows.append(
            [
                turn,
                origin,
                len(rois.get("static_mask_polygon") or []),
                len(rois.get("roi_via_a") or []),
                len(rois.get("roi_via_b") or []),
                len(rois.get("traffic_light_rois") or []),
                "sim" if rois_configured(rois) else "não",
            ]
        )
    return rows


def render_doc(cfg: dict, report: dict, videos: list[dict], candidates: list[dict]) -> str:
    train_cfg = cfg.get("training") or {}
    extraction = cfg.get("extraction") or {}
    class_rows = []
    for split in SPLITS:
        info = report["splits"].get(split) or {}
        counts = info.get("class_counts") or {}
        class_rows.append(
            [
                split,
                info.get("images", 0),
                info.get("background", 0),
                fmt_num(100.0 * float(info.get("background_pct", 0.0)), 1) + "%",
                counts.get("carro", 0),
                counts.get("moto", 0),
                counts.get("pesado", 0),
            ]
        )
    video_rows = [
        [
            item["video"],
            fmt_num(item["fps"], 3),
            item["frames"],
            fmt_num(item["duration_s"], 1),
            f"{item['width']}x{item['height']}",
            "sim" if item["opened"] else "não",
        ]
        for item in videos
    ]
    candidate_rows = [[item["split"], item["candidates"], item["kept"], item["negatives_kept"]] for item in candidates]
    issues = []
    for split, info in report["splits"].items():
        for name in info["missing_labels"]:
            issues.append(f"{split}: imagem sem rótulo `{name}`")
        for name in info["orphan_labels"]:
            issues.append(f"{split}: rótulo órfão `{name}`")
        for name in info["unreadable"]:
            issues.append(f"{split}: imagem ilegível `{name}`")
    for item in report["invalid_boxes"]:
        issues.append(f"{item['file']}:{item['line']} — {item['reason']}")
    for item in report["leakage"]:
        issues.append(f"vazamento ({item['type']}): {item['detail']}")
    for item in report["manifest_issues"]:
        issues.append(item)
    issue_text = "\n".join(f"- {item}" for item in issues) if issues else "- Nenhum problema estrutural encontrado."
    if report["image_total"] == 0:
        issue_text = "- O dataset ainda não tem imagens. Rode o script 01 depois de colocar os MP4 em `data/raw_videos/`.\n" + issue_text
    fps = extraction.get("fps") or {}
    aug_rows = [
        ["mosaic", train_cfg.get("mosaic")],
        ["fliplr", train_cfg.get("fliplr")],
        ["hsv_h", train_cfg.get("hsv_h")],
        ["hsv_s", train_cfg.get("hsv_s")],
        ["hsv_v", train_cfg.get("hsv_v")],
        ["degrees", train_cfg.get("degrees")],
        ["translate", train_cfg.get("translate")],
        ["scale", train_cfg.get("scale")],
        ["mixup", train_cfg.get("mixup")],
        ["imgsz", train_cfg.get("imgsz")],
        ["epochs", train_cfg.get("epochs")],
        ["batch", train_cfg.get("batch")],
        ["optimizer", train_cfg.get("optimizer")],
        ["lr0", train_cfg.get("lr0")],
        ["seed", cfg.get("seed")],
    ]
    return f"""# Dados e pré-processamento

Gerado por `src/03_prepare_and_audit_data.py` em {now_stamp()}.
Comando: `docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml`.

## O quê

Inventário dos vídeos brutos, dos frames que entraram no dataset YOLO e da auditoria de integridade. As três classes são `0 carro`, `1 moto` e `2 pesado`.

## Como

A extração usa {fmt_num(fps.get("train"), 2)} fps em train, {fmt_num(fps.get("val"), 2)} fps em val e {fmt_num(fps.get("test"), 2)} fps como piscina de candidatos do teste. O teste fica com {extraction.get("test_frames_per_video", "—")} frames por vídeo, amostrados de forma uniforme. JPEG qualidade {extraction.get("jpeg_quality", "—")}. A faixa pedida de frames sem veículo é {extraction.get("negative_ratio_min", "—")}–{extraction.get("negative_ratio_max", "—")}, quando o vídeo oferece negativos suficientes. Alvos: {extraction.get("train_target_frames", "—")} frames de treino e {extraction.get("val_target_frames", "—")} de validação.

## Inventário de vídeos brutos

{md_table(["vídeo", "fps", "frames", "duração (s)", "resolução", "abriu"], video_rows) if video_rows else "Nenhum MP4 em `data/raw_videos/` neste momento."}

## Frames candidatos e frames mantidos

{md_table(["split", "candidatos", "mantidos", "negativos mantidos"], candidate_rows) if candidate_rows else "Ainda não existe `data/frames_raw/candidates.csv`. Esse arquivo aparece depois do script 01 e não vai para o Git."}

## Instâncias por classe

{md_table(["split", "imagens", "background", "% background", "carro", "moto", "pesado"], class_rows)}

Background é um `.txt` vazio e válido. A contagem de classe é o número de caixas, não de imagens.

## Vazamento e integridade

{issue_text}

O teste de vazamento usa três evidências: o mesmo MD5 de imagem em splits diferentes, o mesmo radical de vídeo no nome do frame e, quando o manifesto existe, a coluna `source_video`.

## ROIs e máscara

Coordenadas normalizadas. Vértice conta o tamanho do polígono; semáforo conta retângulos. O desenho em si está no `config.yaml`.

{md_table(["turno", "origem", "vértices máscara", "vértices via A", "vértices via B", "semáforos", "alguma forma"], roi_rows(cfg))}

## Aumentos usados no treino

Registrados aqui para o dataset e o treino ficarem no mesmo documento. O script 04 aplica estes valores.

{md_table(["parâmetro", "valor"], aug_rows)}

## Por quê

Separar cruzamentos entre train, val e test evita que o mAP reflita memorização da mesma câmera. A faixa de background existe para o modelo ver pista vazia. A máscara do Jason não entra neste script: ela só filtra a inferência, para não apagar um veículo real do aprendizado se o pré-rótulo tiver errado a região.
"""


def self_test() -> None:
    import cv2
    import numpy as np

    root = Path("/tmp/vc_audit_selftest")
    if root.exists():
        import shutil

        shutil.rmtree(root)
    for split in SPLITS:
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :] = (20, 40, 60)
    cv2.imwrite(str(root / "images" / "train" / "train__cruz_a__f000001.jpg"), image)
    cv2.imwrite(str(root / "images" / "val" / "val__cruz_a__f000001.jpg"), image)
    (root / "labels" / "train" / "train__cruz_a__f000001.txt").write_text(
        "0 0.500000 0.500000 0.250000 0.250000\n",
        encoding="utf-8",
    )
    (root / "labels" / "val" / "val__cruz_a__f000001.txt").write_text("", encoding="utf-8")
    (root / "images" / "test").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "test").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "images" / "test" / "test_principal__cruz_b__f000010.jpg"), image + 1)
    (root / "labels" / "test" / "test_principal__cruz_b__f000010.txt").write_text(
        "9 0.5 0.5 0.2 0.2\n",
        encoding="utf-8",
    )
    report = audit_dataset(root)
    assert report["splits"]["train"]["class_counts"]["carro"] == 1
    assert report["splits"]["val"]["background"] == 1
    assert any(item["type"] == "md5" for item in report["leakage"])
    assert any(item["type"] == "video_stem" for item in report["leakage"])
    assert any("classe 9" in item["reason"] for item in report["invalid_boxes"])
    log("self-test 03 ok")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    cfg, _ = load_config(args.config)
    assert_taxonomy(cfg)
    dataset = resolve_path(cfg["paths"]["dataset"])
    raw_root = resolve_path(cfg["paths"]["raw_videos"])
    frames_root = resolve_path(cfg["paths"]["frames_raw"])
    docs = resolve_path(cfg["paths"]["docs"])
    for split in SPLITS:
        (dataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset / "labels" / split).mkdir(parents=True, exist_ok=True)
    report = audit_dataset(dataset)
    videos = probe_videos(raw_root)
    candidates = candidate_summary(frames_root)
    document = render_doc(cfg, report, videos, candidates)
    dest = docs / "02_DADOS_E_PREPROCESSAMENTO.md"
    write_markdown(dest, document)
    problems = (
        report["invalid_boxes"]
        or report["leakage"]
        or report["manifest_issues"]
        or any(info["missing_labels"] or info["orphan_labels"] or info["unreadable"] for info in report["splits"].values())
    )
    log(f"Documento atualizado: {dest}")
    log(
        "Imagens: "
        + ", ".join(f"{split}={report['splits'][split]['images']}" for split in SPLITS)
        + f"; problemas={len(report['invalid_boxes']) + len(report['leakage']) + len(report['manifest_issues'])}"
    )
    status = "com pendências" if problems or report["image_total"] == 0 else "sem pendências estruturais"
    append_progress(
        "Script 03 — auditoria dos dados",
        f"Comando: `docker compose run --rm vc-app python src/03_prepare_and_audit_data.py --config config.yaml`.\n\n"
        f"Resultado: {status}. Imagens no dataset: {report['image_total']}. "
        f"Vídeos brutos visíveis: {len(videos)}. Detalhe em `docs/02_DADOS_E_PREPROCESSAMENTO.md`.",
    )
    if report["image_total"] == 0 or problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
