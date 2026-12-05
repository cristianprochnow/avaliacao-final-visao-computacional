"""Leitura do semáforo por cor em ROI fixa.

HSV no OpenCV: H em [0, 179], S e V em [0, 255]. As lentes do pórtico
ocupam poucos pixels e, de dia, competem com o céu; de noite, com faróis
e outdoors. Um detector de objeto não é estável nesse alvo. A cor da
lente, restrita a um retângulo calibrado, é.

A saída estável passa por voto majoritário numa janela e só troca de
estado depois de N frames consecutivos do novo voto (histerese).
"""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

COLORS = ("VERDE", "AMARELO", "VERMELHO")
UNKNOWN = "DESCONHECIDO"


def _as_ranges(value) -> list[tuple[int, int]]:
    if not value:
        return []
    first = value[0]
    if isinstance(first, (list, tuple)):
        return [(int(pair[0]), int(pair[1])) for pair in value]
    return [(int(value[0]), int(value[1]))]


def _majority(labels: list[str]) -> str:
    counts = Counter(labels)
    best = max(counts.values())
    tied = {label for label, count in counts.items() if count == best}
    for label in reversed(labels):
        if label in tied:
            return label
    return labels[-1]


def _opposite(state: str) -> str:
    if state == "VERDE":
        return "VERMELHO"
    if state == "AMARELO":
        return "VERMELHO"
    if state == "VERMELHO":
        return "VERDE"
    return UNKNOWN


class SignalReader:
    def __init__(self, cfg: dict, shift: str):
        signal = cfg.get("signal") or {}
        night = set(signal.get("night_shifts") or ["madrugada"])
        profile_name = "night" if shift in night else "day"
        profiles = signal.get("hsv") or {}
        profile = profiles.get(profile_name) or profiles.get("day") or {}
        self.profile_name = profile_name
        self.s_min = int(profile.get("s_min", 80))
        self.v_min = int(profile.get("v_min", 80))
        self.ranges = {
            "VERDE": _as_ranges(profile.get("green_h", [35, 85])),
            "AMARELO": _as_ranges(profile.get("yellow_h", [18, 34])),
            "VERMELHO": _as_ranges(profile.get("red_h", [[0, 10], [170, 179]])),
        }
        self.min_ratio = float(signal.get("min_color_ratio", 0.08))
        self.window = max(1, int(signal.get("smooth_window", 7)))
        self.hysteresis = max(1, int(signal.get("hysteresis_frames", 4)))
        self.via_a_idx = [int(item) for item in (signal.get("via_a_light_indices") or [0])]
        self.via_b_idx = [int(item) for item in (signal.get("via_b_light_indices") or [1])]
        self.infer_opposing = bool(signal.get("infer_opposing_via", True))
        self._history = {"A": [], "B": []}
        self._stable = {"A": UNKNOWN, "B": UNKNOWN}
        self._pending = {"A": None, "B": None}
        self._pending_count = {"A": 0, "B": 0}

    def classify_crop(self, frame_bgr: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[str, float]:
        height, width = frame_bgr.shape[:2]
        x1, y1, x2, y2 = rect
        x1 = max(0, min(width - 1, int(x1)))
        x2 = max(0, min(width - 1, int(x2)))
        y1 = max(0, min(height - 1, int(y1)))
        y2 = max(0, min(height - 1, int(y2)))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        crop = frame_bgr[y1 : y2 + 1, x1 : x2 + 1]
        if crop.size == 0:
            return UNKNOWN, 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        active = (sat >= self.s_min) & (val >= self.v_min)
        ratios = {}
        for color in COLORS:
            mask = np.zeros(hue.shape, dtype=bool)
            for low, high in self.ranges[color]:
                mask |= (hue >= low) & (hue <= high)
            ratios[color] = float((mask & active).mean())
        color, ratio = max(ratios.items(), key=lambda item: item[1])
        if ratio < self.min_ratio:
            return UNKNOWN, ratio
        return color, ratio

    def _aggregate(self, readings: list[tuple[str, float]], indices: list[int]) -> tuple[str, bool]:
        picked = []
        for index in indices:
            if 0 <= index < len(readings):
                picked.append(readings[index][0])
        known = [item for item in picked if item != UNKNOWN]
        if not known:
            return UNKNOWN, False
        return _majority(known), True

    def _smooth(self, via: str, raw: str) -> str:
        history = self._history[via]
        history.append(raw)
        del history[: max(0, len(history) - self.window)]
        vote = _majority(history)
        if vote == self._stable[via]:
            self._pending[via] = None
            self._pending_count[via] = 0
            return self._stable[via]
        if vote == self._pending[via]:
            self._pending_count[via] += 1
        else:
            self._pending[via] = vote
            self._pending_count[via] = 1
        if self._pending_count[via] >= self.hysteresis:
            self._stable[via] = vote
            self._pending[via] = None
            self._pending_count[via] = 0
        return self._stable[via]

    def read_frame(self, frame_bgr: np.ndarray, rects: list[tuple[int, int, int, int]]) -> dict:
        readings = [self.classify_crop(frame_bgr, rect) for rect in rects]
        raw_a, measured_a = self._aggregate(readings, self.via_a_idx)
        raw_b, measured_b = self._aggregate(readings, self.via_b_idx)
        inferred_b = False
        if raw_b == UNKNOWN and self.infer_opposing and measured_a:
            raw_b = _opposite(raw_a)
            inferred_b = True
        state_a = self._smooth("A", raw_a)
        state_b = self._smooth("B", raw_b)
        return {
            "raw_a": raw_a,
            "raw_b": raw_b,
            "state_a": state_a,
            "state_b": state_b,
            "label_a": f"{state_a}_VIA_A",
            "label_b": f"{state_b}_VIA_B",
            "inferred_b": inferred_b,
            "measured_b": measured_b,
            "lights": [item[0] for item in readings],
            "light_ratios": [round(item[1], 4) for item in readings],
            "profile": self.profile_name,
        }
