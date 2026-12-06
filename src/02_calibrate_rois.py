#!/usr/bin/env python3
"""Calibra máscara, vias e semáforos no navegador e grava o config.yaml.

Não abre janela do OpenCV. O servidor escuta em 0.0.0.0:8080.
Coordenadas persistidas são normalizadas em [0, 1].

    docker compose run --rm --service-ports vc-app python src/02_calibrate_rois.py
    docker compose --profile calibrator up calibrator

`--preview` desenha as ROIs já salvas em outputs/metrics/roi_previews/ e encerra.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from utils.doc_writer import append_progress, load_config, log, project_root, resolve_path
from utils.traffic_logic import ROI_KEYS, TURNS, ordered_rois, render_rois, resolved_rois, rois_configured, round_shapes

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
BEGIN = "# BEGIN ROIS"
END = "# END ROIS"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrador web de ROIs (porta 8080) e preview PNG.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--preview", action="store_true", help="Salva PNG com as ROIs e não sobe o servidor")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--self-test", action="store_true", help="Testa herança de ROI e a reescrita do config, sem rede")
    return parser.parse_args()


def list_videos(raw_root: Path) -> list[str]:
    if not raw_root.exists():
        return []
    videos = []
    for path in sorted(raw_root.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            videos.append(path.relative_to(raw_root).as_posix())
    return videos


def safe_video(raw_root: Path, relative: str) -> Path:
    root = raw_root.resolve()
    target = (root / relative).resolve()
    if not str(target).startswith(str(root) + "/") and target != root:
        raise ValueError("Caminho de vídeo fora de data/raw_videos")
    if not target.is_file():
        raise ValueError(f"Vídeo não encontrado: {relative}")
    return target


def first_frame(path: Path):
    import cv2

    capture = cv2.VideoCapture(str(path))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError(f"Não foi possível ler o primeiro frame de {path}")
    return frame


def splice_rois(text: str, rois_mapping: dict) -> str:
    start = text.find(BEGIN)
    end_at = text.find(END)
    if start < 0 or end_at < 0 or end_at < start:
        raise RuntimeError("config.yaml precisa dos marcadores '# BEGIN ROIS' e '# END ROIS'")
    end_line = text.find("\n", end_at)
    suffix_at = len(text) if end_line < 0 else end_line + 1
    dumped = yaml.safe_dump({"rois": ordered_rois(rois_mapping)}, sort_keys=False, allow_unicode=True)
    if not dumped.endswith("\n"):
        dumped += "\n"
    block = "# BEGIN ROIS (managed by 02_calibrate_rois.py)\n" + dumped + "# END ROIS\n"
    return text[:start] + block + text[suffix_at:]


def write_rois(config_path: Path, rois_mapping: dict) -> None:
    original = config_path.read_text(encoding="utf-8")
    updated = splice_rois(original, rois_mapping)
    # config.yaml entra no container como bind de um arquivo. rename() por cima
    # desse mount falha ou não chega ao host. Escrever no próprio inode funciona.
    config_path.write_text(updated, encoding="utf-8")


def validate_shapes(shapes: dict) -> dict:
    cleaned = round_shapes(shapes)

    def in_unit(value: float) -> bool:
        return 0.0 <= value <= 1.0

    for key in ("static_mask_polygon", "roi_via_a", "roi_via_b"):
        points = cleaned[key]
        if not points:
            continue
        if len(points) < 3:
            raise ValueError(f"{key} precisa de pelo menos 3 vértices")
        for point in points:
            if len(point) < 2 or not in_unit(point[0]) or not in_unit(point[1]):
                raise ValueError(f"{key} tem coordenada fora de [0, 1]")
    rects = []
    for rect in cleaned["traffic_light_rois"]:
        if len(rect) != 4:
            raise ValueError("Retângulo de semáforo precisa de 4 valores")
        x1, y1, x2, y2 = rect
        if not all(in_unit(value) for value in (x1, y1, x2, y2)):
            raise ValueError("Retângulo de semáforo fora de [0, 1]")
        left, right = min(x1, x2), max(x1, x2)
        top, bottom = min(y1, y2), max(y1, y2)
        if right - left < 1e-4 or bottom - top < 1e-4:
            raise ValueError("Retângulo de semáforo degenerado")
        rects.append([left, top, right, bottom])
    cleaned["traffic_light_rois"] = rects
    return cleaned


def load_roi_map(cfg: dict) -> dict:
    return ordered_rois(cfg.get("rois") or {})


def preview(cfg: dict) -> None:
    import cv2

    raw_root = resolve_path(cfg["paths"]["raw_videos"])
    videos = list_videos(raw_root)
    if not videos:
        raise SystemExit("Nenhum vídeo em data/raw_videos/. O preview precisa de pelo menos um MP4.")
    out_dir = resolve_path(cfg["paths"]["outputs"]) / "metrics" / "roi_previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for relative in videos:
        frame = first_frame(safe_video(raw_root, relative))
        stem = Path(relative).stem
        for turn in TURNS:
            rois = resolved_rois(cfg, turn)
            image = render_rois(frame, rois)
            if not rois_configured(rois):
                cv2.putText(
                    image,
                    "ROIs ainda nao calibradas",
                    (24, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (240, 240, 240),
                    2,
                    cv2.LINE_AA,
                )
            dest = out_dir / f"{turn}__{stem}.png"
            if not cv2.imwrite(str(dest), image):
                raise RuntimeError(f"Falha ao gravar {dest}")
            saved.append(dest)
    log(f"Previews gravados: {len(saved)} em {out_dir}")
    append_progress(
        "Script 02 — preview das ROIs",
        f"Foram gravados {len(saved)} PNG em `outputs/metrics/roi_previews/` a partir de {len(videos)} vídeo(s). "
        "O servidor web não foi iniciado.",
    )


def create_app(cfg: dict, config_path: Path) -> FastAPI:
    import cv2

    raw_root = resolve_path(cfg["paths"]["raw_videos"])
    frame_cache: dict[str, bytes] = {}
    app = FastAPI(title="Calibracao de ROIs")

    def snapshot() -> dict:
        current, _ = load_config(config_path)
        return load_roi_map(current)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return HTML_PAGE

    @app.get("/api/bootstrap")
    def bootstrap() -> JSONResponse:
        return JSONResponse(
            {
                "videos": list_videos(raw_root),
                "turns": list(TURNS),
                "tools": [
                    {"id": "static_mask_polygon", "label": "Máscara do Jason"},
                    {"id": "roi_via_a", "label": "Via A"},
                    {"id": "roi_via_b", "label": "Via B"},
                    {"id": "traffic_light_rois", "label": "Semáforos"},
                ],
                "rois": snapshot(),
            }
        )

    @app.get("/api/frame")
    def frame(src: str) -> Response:
        try:
            path = safe_video(raw_root, src)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        cache_key = f"{path}:{path.stat().st_mtime_ns}"
        if cache_key not in frame_cache:
            image = first_frame(path)
            ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                raise HTTPException(status_code=500, detail="Falha ao codificar o frame")
            frame_cache.clear()
            frame_cache[cache_key] = encoded.tobytes()
        return Response(content=frame_cache[cache_key], media_type="image/jpeg")

    @app.post("/api/rois")
    async def save_rois(request: Request) -> JSONResponse:
        payload = await request.json()
        turn = str(payload.get("turn") or "")
        if turn not in TURNS:
            raise HTTPException(status_code=400, detail="Turno inválido")
        try:
            shapes = validate_shapes({key: payload.get(key) or [] for key in ROI_KEYS})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        current = snapshot()
        if turn == "default":
            current["default"] = shapes
        else:
            current[turn] = shapes
        write_rois(config_path, current)
        log(f"ROIs do turno {turn} gravadas em {config_path}")
        return JSONResponse({"ok": True, "rois": snapshot(), "turn": turn})

    @app.post("/api/inherit")
    async def inherit(request: Request) -> JSONResponse:
        payload = await request.json()
        turn = str(payload.get("turn") or "")
        if turn not in TURNS or turn == "default":
            raise HTTPException(status_code=400, detail="Herdar só se aplica a um turno específico")
        current = snapshot()
        current[turn] = {}
        write_rois(config_path, current)
        log(f"Turno {turn} voltou a herdar default")
        return JSONResponse({"ok": True, "rois": snapshot(), "turn": turn})

    return app


def serve(cfg: dict, config_path: Path, host: str, port: int) -> None:
    import uvicorn

    log(f"Calibrador em http://{host}:{port}  (no host: http://localhost:{port})")
    log("Encerre com Ctrl+C. As ROIs são gravadas em config.yaml ao clicar em Salvar.")
    uvicorn.run(create_app(cfg, config_path), host=host, port=port, log_level="info")


HTML_PAGE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Calibração de ROIs</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; font-family: "Segoe UI", sans-serif; background: #121417; color: #e8eaed; }
  header { display: flex; justify-content: space-between; gap: 16px; align-items: center; padding: 12px 16px; border-bottom: 1px solid #2c313a; }
  h1 { font-size: 18px; margin: 0; font-weight: 600; }
  main { display: grid; grid-template-columns: 300px 1fr; height: calc(100vh - 54px); }
  aside { padding: 12px 14px; border-right: 1px solid #2c313a; overflow: auto; }
  .stage { overflow: auto; padding: 12px; }
  canvas { background: #000; max-width: 100%; height: auto; cursor: crosshair; touch-action: none; }
  label { display: block; margin-top: 10px; font-size: 12px; color: #aeb6c2; }
  select, button { font: inherit; }
  select { width: 100%; margin-top: 4px; padding: 6px; background: #1b2028; color: inherit; border: 1px solid #3a4150; border-radius: 6px; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  button { background: #1b2028; color: inherit; border: 1px solid #3a4150; border-radius: 6px; padding: 6px 10px; }
  button.active { border-color: #8ab4f8; color: #8ab4f8; }
  button.primary { background: #1f3b2c; border-color: #3dd68c; }
  .hint { color: #aeb6c2; font-size: 13px; line-height: 1.45; }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; }
  #status { min-height: 2.4em; font-size: 14px; padding: 8px; border-radius: 6px; }
  #status.error { background: #3a1d1d; color: #ffb4b4; }
  #status.ok { background: #1a3326; color: #b6f0d0; }
  ul { padding-left: 18px; margin: 8px 0; font-size: 12px; color: #c5cad3; }
</style>
</head>
<body>
<header>
  <h1>Calibração de ROIs do cruzamento</h1>
  <div id="cursor" class="hint">x — y —</div>
</header>
<main>
  <aside>
    <label>Vídeo de referência</label>
    <select id="video"></select>
    <label>Turno</label>
    <select id="turn"></select>
    <div class="row" id="tools"></div>
    <p class="hint">Clique para acrescentar vértices. Arraste um vértice para ajustá-lo. No semáforo, arraste um retângulo sobre a lente. Coordenadas salvas em [0, 1].</p>
    <div class="row">
      <button id="undo" type="button">Desfazer ponto</button>
      <button id="clear" type="button">Limpar ferramenta</button>
    </div>
    <div class="row">
      <button id="save" class="primary" type="button">Salvar turno</button>
      <button id="inherit" type="button">Herdar default</button>
    </div>
    <p id="status" class="hint"></p>
    <ul>
      <li><span class="swatch" style="background:#ff5a5a"></span>Máscara do Jason e da base</li>
      <li><span class="swatch" style="background:#3dd68c"></span>Via A, avenida principal</li>
      <li><span class="swatch" style="background:#4da3ff"></span>Via B, aproximação transversal</li>
      <li><span class="swatch" style="background:#ffd166"></span>Lentes dos semáforos</li>
    </ul>
  </aside>
  <div class="stage"><canvas id="board" width="960" height="540"></canvas></div>
</main>
<script>
const KEYS = ["static_mask_polygon", "roi_via_a", "roi_via_b", "traffic_light_rois"];
const POLY = ["static_mask_polygon", "roi_via_a", "roi_via_b"];
const COLORS = {
  static_mask_polygon: "#ff5a5a",
  roi_via_a: "#3dd68c",
  roi_via_b: "#4da3ff",
  traffic_light_rois: "#ffd166"
};
const state = {
  videos: [],
  turns: [],
  rois: {},
  video: "",
  turn: "default",
  tool: "static_mask_polygon",
  working: empty(),
  inherits: false,
  image: null,
  drag: null
};
const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");

function empty() {
  return {static_mask_polygon: [], roi_via_a: [], roi_via_b: [], traffic_light_rois: []};
}
function clone(value) { return JSON.parse(JSON.stringify(value)); }
function resolved(turn) {
  const base = Object.assign(empty(), clone(state.rois.default || {}));
  if (turn === "default") return base;
  const over = state.rois[turn];
  if (!over || Object.keys(over).length === 0) return base;
  const out = clone(base);
  KEYS.forEach((key) => { if (Object.prototype.hasOwnProperty.call(over, key)) out[key] = clone(over[key] || []); });
  return out;
}
function setStatus(text, kind) {
  const el = document.getElementById("status");
  el.textContent = text;
  el.className = kind === "error" ? "error" : (kind === "ok" ? "ok" : "hint");
}
function errorText(payload) {
  const detail = payload && payload.detail;
  if (!detail) return "Falha ao salvar";
  if (typeof detail === "string") return detail;
  return JSON.stringify(detail);
}
function pointFromEvent(ev) {
  const rect = canvas.getBoundingClientRect();
  const px = (ev.clientX - rect.left) * (canvas.width / rect.width);
  const py = (ev.clientY - rect.top) * (canvas.height / rect.height);
  return {
    x: Math.min(1, Math.max(0, px / canvas.width)),
    y: Math.min(1, Math.max(0, py / canvas.height)),
    px, py
  };
}
function near(px, py, x, y) {
  const dx = px - x * canvas.width;
  const dy = py - y * canvas.height;
  return Math.hypot(dx, dy) <= 10;
}
function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (state.image) ctx.drawImage(state.image, 0, 0, canvas.width, canvas.height);
  POLY.forEach((key) => {
    const pts = state.working[key] || [];
    if (!pts.length) return;
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = p[0] * canvas.width, y = p[1] * canvas.height;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    if (pts.length >= 3) ctx.closePath();
    ctx.globalAlpha = 0.28;
    ctx.fillStyle = COLORS[key];
    if (pts.length >= 3) ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = COLORS[key];
    ctx.lineWidth = key === state.tool ? 3 : 1.5;
    ctx.stroke();
    if (key === state.tool) {
      pts.forEach((p) => {
        ctx.beginPath();
        ctx.arc(p[0] * canvas.width, p[1] * canvas.height, 5, 0, Math.PI * 2);
        ctx.fillStyle = COLORS[key];
        ctx.fill();
      });
    }
  });
  (state.working.traffic_light_rois || []).forEach((rect) => {
    const x = rect[0] * canvas.width, y = rect[1] * canvas.height;
    const w = (rect[2] - rect[0]) * canvas.width, h = (rect[3] - rect[1]) * canvas.height;
    ctx.strokeStyle = COLORS.traffic_light_rois;
    ctx.lineWidth = state.tool === "traffic_light_rois" ? 3 : 1.5;
    ctx.strokeRect(x, y, w, h);
  });
  if (state.drag && state.drag.kind === "new-rect") {
    const a = state.drag.anchor, b = state.drag.current;
    const x = Math.min(a.x, b.x) * canvas.width;
    const y = Math.min(a.y, b.y) * canvas.height;
    const w = Math.abs(b.x - a.x) * canvas.width;
    const h = Math.abs(b.y - a.y) * canvas.height;
    ctx.strokeStyle = COLORS.traffic_light_rois;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
  }
}
function hitPolyVertex(pt) {
  const pts = state.working[state.tool] || [];
  for (let i = 0; i < pts.length; i++) {
    if (near(pt.px, pt.py, pts[i][0], pts[i][1])) return i;
  }
  return -1;
}
function hitRectCorner(pt) {
  const rects = state.working.traffic_light_rois || [];
  for (let i = rects.length - 1; i >= 0; i--) {
    const r = rects[i];
    const corners = [[r[0], r[1], 0], [r[2], r[1], 1], [r[2], r[3], 2], [r[0], r[3], 3]];
    for (const corner of corners) {
      if (near(pt.px, pt.py, corner[0], corner[1])) return {index: i, corner: corner[2]};
    }
  }
  return null;
}
function markEdited() {
  state.inherits = false;
}
canvas.addEventListener("mousedown", (ev) => {
  if (!state.image) return;
  const pt = pointFromEvent(ev);
  if (state.tool === "traffic_light_rois") {
    const hit = hitRectCorner(pt);
    if (hit) {
      state.drag = {kind: "rect", index: hit.index, corner: hit.corner};
    } else {
      state.drag = {kind: "new-rect", anchor: pt, current: pt};
    }
  } else {
    const index = hitPolyVertex(pt);
    if (index >= 0) state.drag = {kind: "poly", index};
    else {
      state.working[state.tool].push([Number(pt.x.toFixed(6)), Number(pt.y.toFixed(6))]);
      markEdited();
      draw();
    }
  }
});
window.addEventListener("mousemove", (ev) => {
  const pt = pointFromEvent(ev);
  document.getElementById("cursor").textContent = "x " + pt.x.toFixed(4) + "   y " + pt.y.toFixed(4);
  if (!state.drag) return;
  if (state.drag.kind === "poly") {
    state.working[state.tool][state.drag.index] = [Number(pt.x.toFixed(6)), Number(pt.y.toFixed(6))];
    markEdited();
  } else if (state.drag.kind === "rect") {
    const rect = state.working.traffic_light_rois[state.drag.index];
    const nx = Number(pt.x.toFixed(6)), ny = Number(pt.y.toFixed(6));
    if (state.drag.corner === 0) { rect[0] = nx; rect[1] = ny; }
    if (state.drag.corner === 1) { rect[2] = nx; rect[1] = ny; }
    if (state.drag.corner === 2) { rect[2] = nx; rect[3] = ny; }
    if (state.drag.corner === 3) { rect[0] = nx; rect[3] = ny; }
    markEdited();
  } else if (state.drag.kind === "new-rect") {
    state.drag.current = pt;
  }
  draw();
});
window.addEventListener("mouseup", () => {
  if (!state.drag) return;
  if (state.drag.kind === "new-rect") {
    const a = state.drag.anchor, b = state.drag.current;
    const x1 = Math.min(a.x, b.x), y1 = Math.min(a.y, b.y);
    const x2 = Math.max(a.x, b.x), y2 = Math.max(a.y, b.y);
    if ((x2 - x1) > 0.004 && (y2 - y1) > 0.004) {
      state.working.traffic_light_rois.push([
        Number(x1.toFixed(6)), Number(y1.toFixed(6)), Number(x2.toFixed(6)), Number(y2.toFixed(6))
      ]);
      markEdited();
    }
  } else if (state.drag.kind === "rect") {
    const rect = state.working.traffic_light_rois[state.drag.index];
    const x1 = Math.min(rect[0], rect[2]), y1 = Math.min(rect[1], rect[3]);
    const x2 = Math.max(rect[0], rect[2]), y2 = Math.max(rect[1], rect[3]);
    state.working.traffic_light_rois[state.drag.index] = [x1, y1, x2, y2];
  }
  state.drag = null;
  draw();
});
canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
document.getElementById("undo").onclick = () => {
  if (state.tool === "traffic_light_rois") state.working.traffic_light_rois.pop();
  else state.working[state.tool].pop();
  markEdited();
  draw();
};
document.getElementById("clear").onclick = () => {
  state.working[state.tool] = [];
  markEdited();
  draw();
};
document.getElementById("save").onclick = async () => {
  const body = Object.assign({turn: state.turn}, state.working);
  const response = await fetch("/api/rois", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const payload = await response.json();
  if (!response.ok) { setStatus(errorText(payload), "error"); return; }
  state.rois = payload.rois;
  state.inherits = false;
  setStatus("Salvo em config.yaml para o turno " + state.turn + ".", "ok");
};
document.getElementById("inherit").onclick = async () => {
  if (state.turn === "default") { setStatus("O turno default é a base. Não há o que herdar."); return; }
  const response = await fetch("/api/inherit", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({turn: state.turn})});
  const payload = await response.json();
  if (!response.ok) { setStatus(errorText(payload), "error"); return; }
  state.rois = payload.rois;
  loadTurn(state.turn);
  setStatus("Turno " + state.turn + " herda o default.");
};
function loadTurn(turn) {
  state.turn = turn;
  const over = state.rois[turn];
  state.inherits = turn !== "default" && (!over || Object.keys(over).length === 0);
  state.working = resolved(turn);
  draw();
  setStatus(state.inherits ? "Exibindo a herança do default. Salvar grava um override deste turno." : "Override próprio deste turno.");
}
async function loadVideo(src) {
  state.video = src;
  if (!src) { state.image = null; draw(); return; }
  const image = new Image();
  image.onload = () => {
    state.image = image;
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    draw();
  };
  image.src = "/api/frame?src=" + encodeURIComponent(src);
}
function selectTool(id) {
  state.tool = id;
  document.querySelectorAll("#tools button").forEach((button) => button.classList.toggle("active", button.dataset.tool === id));
  draw();
}
async function boot() {
  const response = await fetch("/api/bootstrap");
  const payload = await response.json();
  state.rois = payload.rois || {};
  state.turns = payload.turns || ["default"];
  const video = document.getElementById("video");
  const turn = document.getElementById("turn");
  video.innerHTML = "";
  if (!payload.videos.length) {
    video.innerHTML = "<option value=''>Nenhum MP4 em data/raw_videos</option>";
    setStatus("Coloque os vídeos em data/raw_videos e recarregue a página.");
  } else {
    payload.videos.forEach((item) => {
      const option = document.createElement("option");
      option.value = item;
      option.textContent = item;
      video.appendChild(option);
    });
  }
  turn.innerHTML = "";
  state.turns.forEach((item) => {
    const option = document.createElement("option");
    option.value = item;
    option.textContent = item;
    turn.appendChild(option);
  });
  const tools = document.getElementById("tools");
  (payload.tools || []).forEach((tool) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.tool = tool.id;
    button.textContent = tool.label;
    button.onclick = () => selectTool(tool.id);
    tools.appendChild(button);
  });
  selectTool("static_mask_polygon");
  video.onchange = () => loadVideo(video.value);
  turn.onchange = () => loadTurn(turn.value);
  loadTurn("default");
  if (payload.videos.length) loadVideo(payload.videos[0]);
}
boot();
</script>
</body>
</html>
"""


def self_test() -> None:
    sample = """seed: 42
# BEGIN ROIS (managed by 02_calibrate_rois.py)
rois:
  default:
    static_mask_polygon: []
    roi_via_a: []
    roi_via_b: []
    traffic_light_rois: []
  manha: {}
  meio_dia: {}
  fim_tarde: {}
  madrugada: {}
# END ROIS
signal:
  min_color_ratio: 0.08
"""
    rois = {
        "default": {
            "static_mask_polygon": [[0.1, 0.2], [0.2, 0.2], [0.15, 0.4]],
            "roi_via_a": [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]],
            "roi_via_b": [],
            "traffic_light_rois": [[0.40, 0.10, 0.42, 0.16]],
        },
        "manha": {},
        "meio_dia": {},
        "fim_tarde": {},
        "madrugada": {
            "static_mask_polygon": [],
            "roi_via_a": [[0.1, 0.5], [0.6, 0.5], [0.6, 1.0], [0.1, 1.0]],
            "roi_via_b": [],
            "traffic_light_rois": [],
        },
    }
    updated = splice_rois(sample, rois)
    assert "signal:" in updated and updated.strip().endswith("0.08") or "min_color_ratio: 0.08" in updated
    loaded = yaml.safe_load(updated)
    assert loaded["signal"]["min_color_ratio"] == 0.08
    cfg = {"rois": loaded["rois"]}
    assert resolved_rois(cfg, "manha")["static_mask_polygon"][0] == [0.1, 0.2]
    assert resolved_rois(cfg, "madrugada")["static_mask_polygon"] == []
    assert resolved_rois(cfg, "madrugada")["roi_via_a"][0] == [0.1, 0.5]
    assert resolved_rois(cfg, "default")["traffic_light_rois"][0][0] == 0.4
    try:
        validate_shapes({"static_mask_polygon": [[0.1, 0.1], [0.2, 0.2]], "roi_via_a": [], "roi_via_b": [], "traffic_light_rois": []})
        raise AssertionError("polígono curto deveria falhar")
    except ValueError:
        pass
    validate_shapes(
        {
            "static_mask_polygon": [],
            "roi_via_a": [],
            "roi_via_b": [],
            "traffic_light_rois": [[0.2, 0.2, 0.1, 0.4]],
        }
    )
    import asyncio
    import json

    real_cfg, real_path = load_config("config.yaml")
    original = real_path.read_text(encoding="utf-8")
    temporary = Path("/tmp/vc_roi_save.yaml")
    temporary.write_text(original, encoding="utf-8")
    app = create_app(real_cfg, temporary)
    payload = json.dumps(
        {
            "turn": "default",
            "static_mask_polygon": [[0.1, 0.2], [0.4, 0.2], [0.25, 0.55]],
            "roi_via_a": [],
            "roi_via_b": [],
            "traffic_light_rois": [],
        }
    ).encode()

    async def post_rois() -> tuple[int, bytes]:
        sent = False

        async def receive():
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": payload, "more_body": False}

        messages = []

        async def send(message):
            messages.append(message)

        await app(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/rois",
                "raw_path": b"/api/rois",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode()),
                ],
                "client": ("test", 123),
                "server": ("test", 80),
            },
            receive,
            send,
        )
        status = next(message["status"] for message in messages if message["type"] == "http.response.start")
        body = b"".join(message.get("body", b"") for message in messages if message["type"] == "http.response.body")
        return status, body

    status, body = asyncio.run(post_rois())
    assert status == 200, body.decode()
    assert "0.25" in temporary.read_text(encoding="utf-8")
    assert real_path.read_text(encoding="utf-8") == original
    log("self-test 02 ok")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    cfg, config_path = load_config(args.config)
    if args.preview:
        preview(cfg)
        return
    host = args.host or str((cfg.get("calibrator") or {}).get("host", "0.0.0.0"))
    port = int(args.port or (cfg.get("calibrator") or {}).get("port", 8080))
    serve(cfg, config_path, host, port)


if __name__ == "__main__":
    main()
