"""UCP, geometria das ROIs, máscara do Jason e plano semafórico adaptativo.

O plano literal é

    T_verde_A = clip(T_verde_total * UCP_A / (UCP_A + UCP_B), T_min, T_max)
    T_verde_B = T_verde_total - T_verde_A

Se o complemento de B sair de [T_min, T_max], os dois verdes são projetados
de volta ao intervalo preservando a soma. A memória de cálculo guarda o
valor da fórmula e o valor factível.
"""

from __future__ import annotations

import cv2
import numpy as np

CLASS_NAMES = {0: "carro", 1: "moto", 2: "pesado"}
COCO_TO_LOCAL = {2: 0, 3: 1, 5: 2, 7: 2}
COCO_VEHICLE_IDS = [2, 3, 5, 7]
DEFAULT_UCP = {"moto": 0.5, "carro": 1.0, "pesado": 2.5}
ROI_KEYS = ("static_mask_polygon", "roi_via_a", "roi_via_b", "traffic_light_rois")
TURNS = ("default", "manha", "meio_dia", "fim_tarde", "madrugada")
SHIFT_TOKENS = ("meio_dia", "fim_tarde", "madrugada", "manha")


def assert_taxonomy(cfg: dict) -> dict[int, int]:
    names = {int(key): str(value) for key, value in (cfg.get("classes") or {}).get("names", {}).items()}
    if names != CLASS_NAMES:
        raise SystemExit(f"Taxonomia inválida em config.yaml: {names}. Esperado {CLASS_NAMES}.")
    mapping = {int(key): int(value) for key, value in (cfg.get("classes") or {}).get("coco_to_local", {}).items()}
    if mapping != COCO_TO_LOCAL:
        raise SystemExit(f"Remapeamento COCO inválido: {mapping}. Esperado {COCO_TO_LOCAL}.")
    raw_ids = [int(item) for item in (cfg.get("classes") or {}).get("coco_vehicle_ids", [])]
    if raw_ids != COCO_VEHICLE_IDS:
        raise SystemExit(f"IDs COCO inválidos: {raw_ids}. Esperado {COCO_VEHICLE_IDS}.")
    return mapping


def ucp_weights(cfg: dict) -> dict[int, float]:
    table = cfg.get("ucp") or DEFAULT_UCP
    return {
        0: float(table.get("carro", DEFAULT_UCP["carro"])),
        1: float(table.get("moto", DEFAULT_UCP["moto"])),
        2: float(table.get("pesado", DEFAULT_UCP["pesado"])),
    }


def counts_to_ucp(counts: dict, weights: dict[int, float] | None = None) -> float:
    weights = weights or {0: 1.0, 1: 0.5, 2: 2.5}
    total = 0.0
    for key, amount in counts.items():
        if isinstance(key, str) and key in CLASS_NAMES.values():
            class_id = {name: idx for idx, name in CLASS_NAMES.items()}[key]
        else:
            class_id = int(key)
        total += float(amount) * float(weights.get(class_id, 0.0))
    return total


def adaptive_greens(
    ucp_a: float,
    ucp_b: float,
    t_green_total: float,
    t_min: float,
    t_max: float,
) -> dict:
    """Divide o verde total na proporção da demanda e respeita os limites quando a soma permite."""
    total = float(t_green_total)
    t_min = float(t_min)
    t_max = float(t_max)
    denom = float(ucp_a) + float(ucp_b)
    raw = total / 2.0 if denom <= 1e-9 else total * (float(ucp_a) / denom)
    formula_a = min(max(raw, t_min), t_max)
    formula_b = total - formula_a
    limits_infeasible = total < (2.0 * t_min) - 1e-9 or total > (2.0 * t_max) + 1e-9

    lo = t_min
    hi = t_max
    if total < 2.0 * t_min:
        lo = 0.0
    if total > 2.0 * t_max:
        hi = total
    a_lo = max(lo, total - hi)
    a_hi = min(hi, total - lo)
    if a_lo <= a_hi:
        t_a = min(max(formula_a, a_lo), a_hi)
    else:
        t_a = total / 2.0
    t_b = total - t_a
    adjusted = abs(t_a - formula_a) > 1e-6 or abs(t_b - formula_b) > 1e-6
    return {
        "raw_unclipped": float(raw),
        "t_green_a_formula": float(formula_a),
        "t_green_b_formula": float(formula_b),
        "t_green_a": float(t_a),
        "t_green_b": float(t_b),
        "bounds_adjusted": bool(adjusted),
        "limits_infeasible": bool(limits_infeasible),
    }


def estimate_idle_after_resize(idle_s: float, t_fixed: float, t_adapt: float) -> float:
    """Trata o verde ocioso como a cauda do verde.

    Encurtar o verde remove essa cauda primeiro. Alongar o verde não cria
    ociosidade nova: os segundos extras foram para a via que tem demanda.
    """
    idle = max(0.0, float(idle_s))
    fixed = float(t_fixed)
    adapt = float(t_adapt)
    if fixed <= 1e-6:
        return 0.0
    if adapt >= fixed:
        return idle
    return max(0.0, idle - (fixed - adapt))


def night_demand_mode(mean_ucp_per_cycle: float, threshold: float) -> bool:
    return float(mean_ucp_per_cycle) < float(threshold)


def wait_exposure(ucp_a: float, ucp_b: float, t_cycle: float, t_green_a: float, t_green_b: float) -> float:
    """UCP vezes o tempo em que a via não está verde. A soma dos vermelhos é estável; o peso muda."""
    return float(ucp_a) * max(0.0, float(t_cycle) - float(t_green_a)) + float(ucp_b) * max(
        0.0, float(t_cycle) - float(t_green_b)
    )


def detect_shift(name: str) -> str:
    """Reconhece o turno pelo nome do arquivo, com o token isolado por '_'."""
    stem = str(name).replace("\\", "/").split("/")[-1]
    stem = stem.rsplit(".", 1)[0].lower().replace("-", "_")
    padded = f"_{stem}_"
    for token in SHIFT_TOKENS:
        if f"_{token}_" in padded:
            return token
    return "default"


def empty_roi_block() -> dict:
    return {key: [] for key in ROI_KEYS}


def _as_block(value) -> dict | None:
    if not isinstance(value, dict) or not value:
        return None
    return value


def resolved_rois(cfg: dict, shift: str) -> dict:
    raw = cfg.get("rois") or {}
    default = empty_roi_block()
    default.update({key: (raw.get("default") or {}).get(key) or [] for key in ROI_KEYS})
    if shift in (None, "", "default"):
        return default
    block = raw.get(shift)
    if not isinstance(block, dict) or not block:
        return default
    merged = dict(default)
    for key in ROI_KEYS:
        if key in block:
            merged[key] = block.get(key) or []
    return merged


def rois_configured(rois: dict) -> bool:
    return any(len(rois.get(key) or []) >= 3 for key in ("static_mask_polygon", "roi_via_a", "roi_via_b")) or bool(
        rois.get("traffic_light_rois")
    )


def denorm_points(points, width: int, height: int) -> np.ndarray:
    if not points:
        return np.zeros((0, 1, 2), dtype=np.int32)
    arr = []
    for point in points:
        x = int(np.clip(round(float(point[0]) * (width - 1)), 0, width - 1))
        y = int(np.clip(round(float(point[1]) * (height - 1)), 0, height - 1))
        arr.append([x, y])
    return np.array(arr, dtype=np.int32).reshape((-1, 1, 2))


def denorm_rect(rect, width: int, height: int) -> tuple[int, int, int, int]:
    x1 = int(np.clip(round(float(rect[0]) * (width - 1)), 0, width - 1))
    y1 = int(np.clip(round(float(rect[1]) * (height - 1)), 0, height - 1))
    x2 = int(np.clip(round(float(rect[2]) * (width - 1)), 0, width - 1))
    y2 = int(np.clip(round(float(rect[3]) * (height - 1)), 0, height - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def point_in_polygon(x: float, y: float, polygon: np.ndarray) -> bool:
    if polygon is None or len(polygon) < 3:
        return False
    return cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0


def bbox_polygon_overlap(x1: float, y1: float, x2: float, y2: float, polygon: np.ndarray) -> float:
    if polygon is None or len(polygon) < 3:
        return 0.0
    ix1, iy1, ix2, iy2 = int(np.floor(x1)), int(np.floor(y1)), int(np.ceil(x2)), int(np.ceil(y2))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    area = float((ix2 - ix1) * (iy2 - iy1))
    if area <= 0:
        return 0.0
    if area > 4_000_000:
        return 1.0 if point_in_polygon((x1 + x2) / 2.0, (y1 + y2) / 2.0, polygon) else 0.0
    sub = np.zeros((iy2 - iy1, ix2 - ix1), dtype=np.uint8)
    shifted = polygon.reshape((-1, 2)).copy()
    shifted[:, 0] -= ix1
    shifted[:, 1] -= iy1
    cv2.fillPoly(sub, [shifted.reshape((-1, 1, 2))], 1)
    return float(sub.mean())


def detection_rejected_by_mask(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    polygon: np.ndarray,
    threshold: float = 0.5,
) -> bool:
    if polygon is None or len(polygon) < 3:
        return False
    cx = (float(x1) + float(x2)) / 2.0
    cy = (float(y1) + float(y2)) / 2.0
    if point_in_polygon(cx, cy, polygon):
        return True
    return bbox_polygon_overlap(x1, y1, x2, y2, polygon) > float(threshold)


def base_point(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    return (float(x1) + float(x2)) / 2.0, float(y2)


def which_via(bx: float, by: float, roi_a: np.ndarray, roi_b: np.ndarray) -> str | None:
    in_a = point_in_polygon(bx, by, roi_a)
    in_b = point_in_polygon(bx, by, roi_b)
    if in_a and not in_b:
        return "A"
    if in_b and not in_a:
        return "B"
    if in_a and in_b:
        return "A" if _polygon_area(roi_a) <= _polygon_area(roi_b) else "B"
    return None


def _polygon_area(polygon: np.ndarray) -> float:
    if polygon is None or len(polygon) < 3:
        return 0.0
    return abs(float(cv2.contourArea(polygon)))


def distance_to_polygon(x: float, y: float, polygon: np.ndarray) -> float:
    if polygon is None or len(polygon) < 3:
        return float("inf")
    return abs(float(cv2.pointPolygonTest(polygon, (float(x), float(y)), True)))


def render_rois(frame: np.ndarray, rois_norm: dict, alpha: float = 0.35) -> np.ndarray:
    height, width = frame.shape[:2]
    overlay = frame.copy()
    colors = {
        "static_mask_polygon": (60, 60, 220),
        "roi_via_a": (80, 180, 70),
        "roi_via_b": (220, 140, 40),
    }
    polygons = {}
    for key, color in colors.items():
        poly = denorm_points(rois_norm.get(key) or [], width, height)
        polygons[key] = poly
        if len(poly) >= 3:
            cv2.fillPoly(overlay, [poly], color)
    blended = cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)
    for key, color in colors.items():
        poly = polygons[key]
        if len(poly) >= 3:
            cv2.polylines(blended, [poly], True, color, 2, cv2.LINE_AA)
    for rect in rois_norm.get("traffic_light_rois") or []:
        x1, y1, x2, y2 = denorm_rect(rect, width, height)
        cv2.rectangle(blended, (x1, y1), (x2, y2), (40, 220, 255), 2, cv2.LINE_AA)
    return blended


def round_shapes(shapes: dict) -> dict:
    def num(value: object) -> float:
        return round(float(value), 6)

    out = {}
    for key in ("static_mask_polygon", "roi_via_a", "roi_via_b"):
        points = []
        for point in shapes.get(key) or []:
            points.append([num(point[0]), num(point[1])])
        out[key] = points
    rects = []
    for rect in shapes.get("traffic_light_rois") or []:
        rects.append([num(rect[0]), num(rect[1]), num(rect[2]), num(rect[3])])
    out["traffic_light_rois"] = rects
    return out


def ordered_rois(raw: dict) -> dict:
    raw = raw or {}
    ordered = {}
    for turn in TURNS:
        block = raw.get(turn, {} if turn != "default" else empty_roi_block())
        if turn != "default" and (not isinstance(block, dict) or not block):
            ordered[turn] = {}
            continue
        if not isinstance(block, dict):
            block = {}
        if turn != "default" and set(block.keys()).isdisjoint(ROI_KEYS):
            ordered[turn] = {}
            continue
        ordered[turn] = round_shapes(block if turn == "default" or block else empty_roi_block())
    return ordered
