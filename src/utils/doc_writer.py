"""Leitura de config e escrita padronizada dos Markdown em docs/."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import yaml

LOG_MARK = "<!-- /LOG -->"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def log(message: str) -> None:
    print(message, flush=True)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return project_root() / path


def load_config(path: str | Path = "config.yaml") -> tuple[dict, Path]:
    candidate = Path(path)
    if not candidate.is_absolute():
        rooted = project_root() / candidate
        if rooted.exists() or not candidate.exists():
            candidate = rooted
    if not candidate.exists():
        raise SystemExit(f"Config não encontrada: {candidate}")
    with candidate.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config inválida (esperado um mapa YAML): {candidate}")
    return data, candidate


def prepare_cache_env() -> None:
    defaults = {
        "YOLO_CONFIG_DIR": "/cache/ultralytics",
        "TORCH_HOME": "/cache/torch",
        "MPLCONFIGDIR": "/cache/matplotlib",
        "HOME": "/cache/home",
        "MPLBACKEND": "Agg",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
        try:
            Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
        except OSError:
            continue


def prepare_yolo() -> Path:
    prepare_cache_env()
    weights = Path(os.environ.get("YOLO_CONFIG_DIR", "/cache/ultralytics")) / "weights"
    try:
        weights.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log(f"Não foi possível criar {weights}: {exc}")
        return weights
    try:
        from ultralytics import settings

        settings.update({"weights_dir": str(weights), "runs_dir": str(project_root() / "runs")})
    except Exception as exc:  # biblioteca ainda importável; o diretório já existe
        log(f"Ajuste de settings do Ultralytics não aplicado: {exc}")
    return weights


def resolve_weights(name: str) -> Path:
    """Caminho absoluto no volume de cache. O Ultralytics grava o download nesse arquivo."""
    path = Path(name)
    if path.is_file():
        return path.resolve()
    cached = prepare_yolo() / path.name
    cached.parent.mkdir(parents=True, exist_ok=True)
    return cached


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content if content.endswith("\n") else content + "\n"
    path.write_text(text, encoding="utf-8")


def append_progress(title: str, body: str) -> None:
    path = project_root() / "docs" / "00_PROGRESSO.md"
    entry = f"\n### {now_stamp()} — {title}\n\n{body.strip()}\n"
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        text = "# Diário de progresso\n\n<!-- LOG -->\n" + LOG_MARK + "\n"
    if LOG_MARK not in text:
        text = text.rstrip() + "\n\n<!-- LOG -->\n" + entry + LOG_MARK + "\n"
    else:
        text = text.replace(LOG_MARK, entry + LOG_MARK, 1)
    path.write_text(text, encoding="utf-8")


def md_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    head = "| " + " | ".join(md_cell(item) for item in headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(md_cell(item) for item in row) + " |" for row in rows]
    if not body:
        body = ["| " + " | ".join("—" for _ in headers) + " |"]
    return "\n".join([head, sep, *body])


def fmt_num(value: object, digits: int = 3) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN
        return "—"
    return f"{number:.{digits}f}"
