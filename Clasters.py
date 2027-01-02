"""Кластеризация и поиск похожих речевых участков.

В вычислительной части используется тот же подход, что и в Cload:
эмбеддинги скользящих окон, RMS-фильтр, центрирование, L2-нормализация,
K-means и объединение соседних временных ячеек.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable
import numpy as np

@dataclass
class ClusterPiece:
    start_ms: float
    end_ms: float

@dataclass
class Cluster:
    id: str
    color: str
    pieces: list[ClusterPiece]
    cluster_id: int | str
    size_windows: int
    kind: str = "cluster"
    seed_ms: float | None = None

@dataclass
class ClusterReport:
    requested_k: int | str
    effective_k: int
    windows_total: int
    windows_used: int
    clusters: list[Cluster]
    diagnostics: dict[str, Any]


def _colors(n: int) -> list[str]:
    # Яркая насыщенная палитра: цвета должны различаться на тёмном фоне
    # таймлайна даже при полупрозрачной заливке.
    palette = ["#FF453A", "#30D158", "#0A84FF", "#FFD60A", "#BF5AF2",
               "#FF9F0A", "#64D2FF", "#FF375F", "#A1E44D", "#DA8FFF"]
    if n <= len(palette):
        return palette[:n]
    import colorsys
    return ["#%02X%02X%02X" % tuple(round(c * 255) for c in colorsys.hsv_to_rgb(i / n, .7, .94))
            for i in range(n)]


def _merge(intervals: Iterable[tuple[float, float]], max_gap_ms: float = 0.0):
    out: list[list[float]] = []
    for s, e in sorted((float(a), float(b)) for a, b in intervals if b > a):
        if out and s <= out[-1][1] + max_gap_ms:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _time_cells(centers_ms: np.ndarray, duration_ms: float,
                window_ms: float) -> list[tuple[float, float]]:
    c = np.asarray(centers_ms, dtype=np.float64).reshape(-1)
    if c.size == 0:
        return []
    if c.size == 1:
        half = max(1.0, float(window_ms) / 2.0)
        return [(max(0.0, c[0] - half), min(duration_ms, c[0] + half))]
    mid = (c[:-1] + c[1:]) / 2.0
    left0 = c[0] - (mid[0] - c[0])
    rightn = c[-1] + (c[-1] - mid[-1])
    edges = np.r_[left0, mid, rightn]
    return [(max(0.0, float(edges[i])), min(float(duration_ms), float(edges[i + 1])))
            for i in range(len(c))]


def _run_kmeans(x: np.ndarray, k: int, seed: int = 42, iterations: int = 50):
    """scipy kmeans2 wrapper with sensible handling of duplicate vectors."""
    from scipy.cluster.vq import kmeans2
    if len(x) < k:
        k = len(x)
    if k <= 1:
        return np.zeros(len(x), dtype=np.int32), 0.0
    try:
        centroids, labels = kmeans2(x, k, minit="++", seed=seed, iter=iterations,
                                    missing="warn")
    except TypeError:  # Older scipy has no missing argument.
        centroids, labels = kmeans2(x, k, minit="++", seed=seed, iter=iterations)
    labels = np.asarray(labels, dtype=np.int32)
    # Re-seed empty clusters by assigning the worst represented points.
    if len(np.unique(labels)) < k:
        distances = np.sum((x - centroids[labels]) ** 2, axis=1)
        for new_id in range(k):
            if not np.any(labels == new_id):
                point = int(np.argmax(distances))
                labels[point] = new_id
                centroids[new_id] = x[point]
                distances[point] = -1
    sse = float(np.sum((x - centroids[labels]) ** 2))
    return labels, sse


def _select_k_auto(x: np.ndarray, seed: int = 42, max_k: int = 12) -> tuple[int, dict]:
    """Выбрать K по BIC-подобному критерию для сферических кластеров."""
    n, dim = x.shape
    if n < 3:
        return max(1, n), {"auto_scores": {max(1, n): 0.0}}
    upper = min(int(max_k), max(2, int(np.sqrt(n)) + 1), n - 1)
    scores: dict[int, float] = {}
    for k in range(2, upper + 1):
        labels, sse = _run_kmeans(x, k, seed + k, 35)
        # BIC-like balance: reduction in within-cluster error vs added parameters.
        variance = max(sse / max(1, n * dim), 1e-12)
        params = k * (dim + 1)
        score = n * dim * np.log(variance) + params * np.log(max(n, 2))
        scores[k] = float(score)
    return min(scores, key=scores.get), {"auto_scores": scores}


def cluster_embeddings(embeddings: np.ndarray, rms: np.ndarray,
                       window_centers_ms: np.ndarray, duration_ms: float,
                       k: int | str = 4, window_ms: float = 500.0,
                       rms_filter_frac: float = 0.05, merge_gap_ms: float = 0.0,
                       seed: int = 42, center_embeddings: bool = True) -> ClusterReport:
    """Разбить временные окна на акустические кластеры.

    k=0 или k='auto' включает автоматический выбор количества кластеров.
    Возвращаемые куски не перекрываются: каждой временной ячейке назначен
    кластер одного центрального окна.
    """
    e = np.asarray(embeddings, dtype=np.float64)
    r = np.asarray(rms, dtype=np.float64).reshape(-1)
    centers = np.asarray(window_centers_ms, dtype=np.float64).reshape(-1)
    if e.ndim != 2 or e.shape[0] == 0:
        return ClusterReport(k, 0, 0, 0, [], {"reason": "empty embeddings"})
    if len(r) != len(e) or len(centers) != len(e):
        raise ValueError("embeddings, rms и window_centers_ms должны иметь одинаковое число строк")
    e = np.nan_to_num(e, copy=False)
    if center_embeddings and len(e) > 1:
        e = e - e.mean(axis=0, keepdims=True)
    p95 = float(np.percentile(r, 95)) if len(r) else 0.0
    threshold = max(0.0, float(rms_filter_frac)) * p95
    valid = (r >= threshold) if rms_filter_frac > 0 else np.ones(len(r), dtype=bool)
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return ClusterReport(k, 0, len(e), 0, [], {"p95_rms": p95, "rms_threshold": threshold})
    ev = e[valid_idx]
    norms = np.linalg.norm(ev, axis=1, keepdims=True)
    unit = ev / np.maximum(norms, 1e-12)
    auto_diag = {}
    if k in (0, "auto", None):
        k_eff, auto_diag = _select_k_auto(unit, seed)
    else:
        k_eff = int(k)
        if k_eff < 2 and len(unit) > 1:
            k_eff = 2
        k_eff = min(max(1, k_eff), len(unit))
    labels, sse = _run_kmeans(unit, k_eff, seed)
    cells = _time_cells(centers, float(duration_ms), float(window_ms))
    cols = _colors(k_eff)
    clusters: list[Cluster] = []
    sizes = {}
    for cid in range(k_eff):
        members = valid_idx[labels == cid]
        if not len(members):
            continue
        merged = _merge((cells[int(j)] for j in members if int(j) < len(cells)), merge_gap_ms)
        pieces = [ClusterPiece(round(a, 2), round(b, 2)) for a, b in merged if b > a]
        if pieces:
            c = Cluster(f"c_{cid:02d}", cols[cid], pieces, cid, int(len(members)))
            clusters.append(c)
            sizes[c.id] = int(len(members))
    diag = {"p95_rms": p95, "rms_threshold": threshold,
            "sse": sse, "sizes": sizes, **auto_diag}
    return ClusterReport(k, k_eff, len(e), len(valid_idx), clusters, diag)


def find_similar_windows(embeddings: np.ndarray, rms: np.ndarray,
                         window_centers_ms: np.ndarray, duration_ms: float,
                         anchor_ms: float, distance_limit: float = 0.5,
                         window_ms: float = 500.0,
                         rms_filter_frac: float = 0.05) -> Cluster | None:
    """Найти участки, похожие на окно под курсором (cosine distance)."""
    e = np.asarray(embeddings, dtype=np.float64)
    r = np.asarray(rms, dtype=np.float64).reshape(-1)
    c = np.asarray(window_centers_ms, dtype=np.float64).reshape(-1)
    if e.ndim != 2 or e.shape[0] == 0 or len(c) != len(e):
        return None
    if len(e) > 1:
        e = e - e.mean(axis=0, keepdims=True)
    valid = r >= rms_filter_frac * float(np.percentile(r, 95)) if rms_filter_frac > 0 else np.ones(len(r), bool)
    valid_ids = np.flatnonzero(valid)
    if not len(valid_ids):
        return None
    anchor = int(np.argmin(np.abs(c - float(anchor_ms))))
    if not valid[anchor]:
        anchor = int(valid_ids[np.argmin(np.abs(c[valid_ids] - float(anchor_ms)))])
    norms = np.linalg.norm(e, axis=1)
    if norms[anchor] <= 1e-12:
        return None
    anchor_vec = e[anchor] / norms[anchor]
    valid_norm = e[valid_ids] / np.maximum(norms[valid_ids, None], 1e-12)
    dist = 1.0 - valid_norm @ anchor_vec
    members = valid_ids[dist <= float(distance_limit)]
    cells = _time_cells(c, float(duration_ms), float(window_ms))
    merged = _merge((cells[int(i)] for i in members), 0.0)
    pieces = [ClusterPiece(round(a, 2), round(b, 2)) for a, b in merged if b > a]
    if not pieces:
        return None
    return Cluster("similar", "#25A6C8", pieces, "similar", int(len(members)),
                   kind="similar", seed_ms=float(anchor_ms))


def compute_embeddings(samples: np.ndarray, sample_rate: int,
                        model_name: str = "microsoft/wavlm-base-plus",
                        layer: int = 6, window_ms: int = 500,
                        step_ms: int = 250, progress=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Получить эмбеддинги трансформерной аудиомодели.

    Возвращает (embeddings[N,D], rms[N], centers_ms[N]). Требуются torch и
    transformers; модель при первом запуске скачивается Hugging Face.
    """
    try:
        import torch
        from transformers import AutoModel, AutoFeatureExtractor
    except Exception as exc:
        raise RuntimeError("Для вычисления эмбеддингов запустите install.bat из папки программы") from exc
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sample_rate != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(int(sample_rate), 16000)
        x = resample_poly(x, 16000 // g, int(sample_rate) // g).astype(np.float32)
        sample_rate = 16000
    win = max(1600, int(window_ms * sample_rate / 1000))
    hop = max(800, int(step_ms * sample_rate / 1000))
    starts = list(range(0, max(1, len(x) - win + 1), hop))
    if not starts:
        starts = [0]
    # WavLM использует только обработчик аудиосигнала. AutoProcessor может
    # пытаться дополнительно разрешить tokenizer-файлы, которых у базовой
    # модели microsoft/wavlm-base-plus нет. AutoFeatureExtractor загружает
    # непосредственно preprocessor_config.json и не требует tokenizer.
    from models import ensure_model
    model_path = ensure_model(model_name)
    try:
        processor = AutoFeatureExtractor.from_pretrained(model_path)
    except Exception as exc:
        raise RuntimeError(
            f"Не удалось загрузить обработчик аудио модели '{model_name}': {exc}"
        ) from exc
    try:
        model = AutoModel.from_pretrained(model_path)
    except Exception as exc:
        raise RuntimeError(
            f"Не удалось загрузить веса модели '{model_name}': {exc}"
        ) from exc
    model.eval()
    rows, rms, centers = [], [], []
    with torch.no_grad():
        for i, start in enumerate(starts):
            chunk = x[start:start + win]
            if len(chunk) < win:
                chunk = np.pad(chunk, (0, win - len(chunk)))
            inputs = processor(chunk, sampling_rate=16000, return_tensors="pt", padding=True)
            output = model(**inputs, output_hidden_states=True)
            hstates = output.hidden_states
            li = min(max(0, int(layer)), len(hstates) - 1)
            vector = hstates[li].mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)
            rows.append(vector)
            rms.append(float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64)))))
            centers.append((start + min(win, len(x)) / 2.0) * 1000.0 / sample_rate)
            if progress:
                progress((i + 1) / len(starts), f"Эмбеддинги: {i + 1}/{len(starts)}")
    return np.vstack(rows), np.asarray(rms, np.float32), np.asarray(centers, np.float32)


# --- PySide6 panel ---------------------------------------------------------
try:
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QHBoxLayout,
                                   QLabel, QPushButton, QSpinBox, QWidget)

    class ClustersPanel(QWidget):
        clusterRequested = Signal(object)
        previousRequested = Signal(int)
        markRequested = Signal()
        displayToggled = Signal(bool)

        def __init__(self, parent=None, k=4):
            super().__init__(parent)
            self.k_mode = QComboBox(); self.k_mode.addItem("K кластеров", "fixed")
            self.k_mode.addItem("Auto", "auto")
            self.k_spin = QSpinBox(); self.k_spin.setRange(2, 50); self.k_spin.setValue(max(2, int(k)))
            self.run_btn = QPushButton("🔍 Кластеризовать")
            self.show_check = QCheckBox("отображать кластеры"); self.show_check.setChecked(True)
            self.prev_btn = QPushButton("← кластер"); self.next_btn = QPushButton("кластер →")
            self.mark_btn = QPushButton("🏷 Пометить кластер")
            self.report = QLabel("Эмбеддинги не рассчитаны")
            self.report.setWordWrap(True)
            row = QHBoxLayout(self); row.setContentsMargins(0, 0, 0, 0)
            form = QFormLayout(); form.addRow("Число кластеров", self.k_mode)
            form.addRow("K", self.k_spin); row.addLayout(form)
            for w in (self.run_btn, self.show_check, self.prev_btn, self.next_btn, self.mark_btn):
                row.addWidget(w)
            row.addWidget(self.report, 1)
            self.run_btn.clicked.connect(self._run)
            self.prev_btn.clicked.connect(lambda: self.previousRequested.emit(-1))
            self.next_btn.clicked.connect(lambda: self.previousRequested.emit(+1))
            self.mark_btn.clicked.connect(self.markRequested.emit)
            self.show_check.toggled.connect(self.displayToggled.emit)
            self.k_mode.currentIndexChanged.connect(
                lambda _index: self.k_spin.setEnabled(self.k_mode.currentData() == "fixed"))
            self.k_spin.setEnabled(self.k_mode.currentData() == "fixed")

        def _run(self):
            value = "auto" if self.k_mode.currentData() == "auto" else self.k_spin.value()
            self.clusterRequested.emit(value)

        def set_report(self, text: str):
            self.report.setText(text)

        def set_embedding_available(self, enabled: bool):
            """Включить команды, требующие предварительно рассчитанных эмбеддингов."""
            enabled = bool(enabled)
            for widget in (self.run_btn, self.prev_btn, self.next_btn, self.mark_btn,
                           self.k_mode, self.k_spin):
                widget.setEnabled(enabled)
            self.show_check.setEnabled(enabled)
            if enabled:
                if self.report.text().startswith("Эмбеддинги не рассчитаны"):
                    self.report.setText("Эмбеддинги рассчитаны")
            else:
                self.report.setText("Эмбеддинги не рассчитаны. Используйте «Эмбеддинг → Настройки…».")
except ImportError:
    ClustersPanel = None  # type: ignore
