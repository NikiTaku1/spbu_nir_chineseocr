"""
Chinese Character Recognition App
==================================
Models used:
  - PaddleOCR 3.7 / PP-OCRv6 (ch) — detection + recognition for printed & handwritten Chinese
  - pypinyin                      — pinyin / tone lookup (offline)
  - torchvision EfficientNet-B0   — deep feature extraction for handwriting comparison (1280-d)

Install dependencies:
    pip install "paddlepaddle>=3.7" "paddleocr>=3.7" pypinyin torch torchvision pillow numpy opencv-python PyQt6

Notes on the PaddleOCR 3.x / PP-OCRv6 API:
  - The old `PaddleOCR(use_angle_cls=..., show_log=...)` + `.ocr(path, cls=True)` API
    (PaddleOCR 2.x) has been replaced by `PaddleOCR(use_textline_orientation=...)` +
    `.predict(path)`.
  - `.predict()` returns a list of Result objects (one per image/page). Each behaves like
    a dict with keys such as 'rec_texts', 'rec_scores', 'rec_boxes' (axis-aligned
    [x1, y1, x2, y2] boxes per recognized text line).
"""

import sys
import os
import math
import unicodedata
import traceback
import threading

# ── Подавляем C++ логи PaddlePaddle ──
os.environ["GLOG_minloglevel"] = "3"

import numpy as np
import cv2
from PIL import Image

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTabWidget,
    QTextEdit, QScrollArea, QGridLayout,
    QListWidget, QFrame, QProgressBar, QSizePolicy,
    QListWidgetItem,
)
from PyQt6.QtGui import QPixmap, QFont, QImage, QColor, QPainter, QPen
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QMutex, QRectF

# ─────────────────────────────────────────────
#  ERROR LOGGING
# ─────────────────────────────────────────────

_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocr_error.log")

def _write_log(text: str):
    """Append error text to ocr_error.log next to the script."""
    try:
        import datetime
        with open(_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"{datetime.datetime.now()}\n")
            f.write(text)
            f.write("\n")
    except Exception:
        pass


def _report_error(context: str, tb: str) -> str:
    """
    Full tracebacks go to the terminal (stderr) and to ocr_error.log next to
    the script. The GUI only ever sees a short one-line summary, so the app
    window never gets clipped/unreadable error dumps.

    Returns the short message meant for GUI labels.
    """
    print(f"\n[{context}] Ошибка:\n{tb}", file=sys.stderr)
    _write_log(f"[{context}]\n{tb}")

    # Last non-empty line of the traceback is normally "ExceptionType: message"
    last_line = next(
        (line for line in reversed(tb.strip().splitlines()) if line.strip()),
        "Неизвестная ошибка",
    )
    return f"❌ {context}: {last_line} (полный текст — в терминале и ocr_error.log)"



# Size of character buttons on the "Фото текста" tab
BTN_SIZE = 44
BTN_FONT = 14


def is_cjk(ch: str) -> bool:
    return '\u4e00' <= ch <= '\u9fff'


def is_punct(ch: str) -> bool:
    """Punctuation (ASCII and CJK / fullwidth): . , ! ? 。 ， 、 「」 …"""
    return unicodedata.category(ch).startswith('P')


def is_wanted_char(ch: str) -> bool:
    """Only Chinese characters, digits and punctuation. Latin letters etc. are dropped."""
    if ch.isspace():
        return False
    return is_cjk(ch) or ch.isdigit() or is_punct(ch)


def char_weight(ch: str) -> int:
    """Relative glyph width: wide (CJK / fullwidth) = 2, narrow (digits, Latin, . ,) = 1."""
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def char_kind(ch: str) -> str:
    if is_cjk(ch):
        return "Иероглиф"
    if ch.isdigit():
        return "Цифра"
    if is_punct(ch):
        return "Знак препинания"
    return "Символ"


def char_meaning(ch: str) -> str:
    """Return a short English gloss for a CJK character (or a type for other chars)."""
    if not is_cjk(ch):
        name = unicodedata.name(ch, "")
        return f"{char_kind(ch)}" + (f" ({name})" if name else "")
    #if ch in MINI_DICT:
    #    return MINI_DICT[ch]
    # Try hanzipy if installed
    try:
        from hanzipy.decomposer import HanziDecomposer
        decomposer = HanziDecomposer()
        result = decomposer.decompose(ch, 1)
        if result and result.get("meaning"):
            return result["meaning"]
    except Exception:
        pass
    # Unicode name fallback
    try:
        name = unicodedata.name(ch, "")
        if name.startswith("CJK UNIFIED IDEOGRAPH"):
            return "(definition will be added later)"
        return name
    except Exception:
        return "(unknown)"


# ─────────────────────────────────────────────
#  BACKGROUND WORKERS
# ─────────────────────────────────────────────

class ModelLoader(QThread):
    """Loads PaddleOCR and EfficientNet-B0 in a background thread."""
    progress = pyqtSignal(str)
    finished = pyqtSignal(object, object)   # ocr_reader, feature_extractor
    error = pyqtSignal(str)

    def run(self):
        try:
            self.progress.emit("Загрузка PaddleOCR (PP-OCRv6)")
            import logging
            logging.getLogger("ppocr").setLevel(logging.ERROR)
            from paddleocr import PaddleOCR
            # PaddleOCR 3.x / PP-OCRv6: use_angle_cls -> use_textline_orientation,
            # show_log was removed (use the logging module instead).
            #
            # enable_mkldnn=False works around a known PaddlePaddle 3.3.x CPU bug:
            # NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support
            # [pir::ArrayAttribute<pir::DoubleAttribute>]. It's a break between the
            # oneDNN/PIR backend and the PP-OCRv6 detection model's conv ops on CPU —
            # see https://github.com/PaddlePaddle/PaddleOCR/issues/18162 and
            # https://github.com/PaddlePaddle/Paddle/issues/77340. Not needed if you
            # run on GPU (device="gpu").
            reader = PaddleOCR(
                lang="ch",
                ocr_version="PP-OCRv6",
                use_textline_orientation=True,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                enable_mkldnn=False,
            )

            self.progress.emit("Загрузка EfficientNet-B0")
            import torch
            import torchvision.models as models
            import torchvision.transforms as T

            efficientnet = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.DEFAULT
            )
            efficientnet.classifier = torch.nn.Identity()
            efficientnet.eval()

            transform = T.Compose([
                T.Resize((224, 224)),
                T.Grayscale(num_output_channels=3),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
            ])

            self.progress.emit("Модели готовы")
            self.finished.emit(reader, (efficientnet, transform))

        except Exception as e:
            err = traceback.format_exc()
            short = _report_error("Загрузка моделей", err)
            self.error.emit(short)


_OCR_LOCK = threading.Lock()   # PaddleOCR reader is shared between all workers


class OCRWorker(QThread):
    """Runs PaddleOCR on an image path."""
    finished = pyqtSignal(list)   # list of (char, x_center, y_center, crop_pil, row_index, bbox)
                                  # bbox = (x0, y0, x1, y1) in original image pixels
    error = pyqtSignal(str)

    def __init__(self, reader, image_path, parent=None):
        super().__init__(parent)
        self.reader = reader
        self.image_path = image_path

    @staticmethod
    def _line_ink_mask(img_arr, x_min, y_min, x_max, y_max):
        """Build a clean foreground mask for one OCR text-line box."""
        h, w = img_arr.shape[:2]
        x0, y0 = max(0, int(x_min)), max(0, int(y_min))
        x1, y1 = min(w, int(x_max)), min(h, int(y_max))
        if x1 <= x0 or y1 <= y0:
            return None, (x0, y0, x1, y1)

        gray = cv2.cvtColor(img_arr[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)

        # Otsu is deliberately used only to obtain the ink mask.  Character
        # boundaries themselves are then inferred from the real ink columns.
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, mask = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Suppress isolated camera/compression noise without erasing thin strokes.
        kernel = np.ones((2, 2), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # If the image is unusual (dark background / light text), Otsu can select
        # the wrong polarity.  Pick the sparser polarity, since text is normally
        # much sparser than the background.
        if np.count_nonzero(mask) > mask.size * 0.55:
            mask = cv2.bitwise_not(mask)

        return mask, (x0, y0, x1, y1)

    @staticmethod
    def _segment_line(img_arr, text, x_min, y_min, x_max, y_max):
        """
        Split a PaddleOCR text-line box into character boxes from image content.

        PaddleOCR's `rec_boxes` are line boxes, so simply dividing the width by
        character weights creates a grid and often puts the border between
        characters in the wrong place.  Here the vertical ink projection supplies
        the actual valleys between glyphs; dynamic programming chooses a set of
        valleys that also respects the expected number/relative width of chars.
        """
        n = len(text)
        if n == 0:
            return []

        mask, (x0, y0, x1, y1) = OCRWorker._line_ink_mask(
            img_arr, x_min, y_min, x_max, y_max
        )
        if mask is None:
            return [None] * n

        h, w = mask.shape
        if w < n * 2:
            # Degenerate OCR box: there is physically not enough room to make
            # useful character boxes.  Return one conservative box per char.
            return [(x0, y0, x1, y1)] * n

        # Build the segmentation signal from slightly dilated glyph ink.
        # This is important for characters made of several disconnected strokes
        # (for example Latin i/j, punctuation, or CJK radicals).  Without this,
        # an internal gap inside ONE character can look like a character
        # boundary and the character gets split.  The dilation is only used for
        # finding boundaries; the final bbox is still measured from the original
        # mask below.
        seg_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        seg_mask = cv2.dilate(seg_mask, np.ones((3, 3), np.uint8), iterations=1)
        projection = (seg_mask > 0).sum(axis=0).astype(np.float32)

        # Trim only completely empty margins.  We never use these margins as
        # character boundaries, so the result follows the actual glyphs.
        active = np.where(projection > 0)[0]
        if active.size:
            left, right = int(active[0]), int(active[-1]) + 1
        else:
            return [(x0, y0, x1, y1)] * n

        ink = projection[left:right]
        ink_w = max(1, right - left)

        # Smooth only the 1-D projection.  A low point therefore represents a
        # likely inter-character gap while preserving broad stroke structure.
        smooth = cv2.GaussianBlur(ink.reshape(1, -1), (0, 0), sigmaX=3.0).ravel()
        peak = max(float(smooth.max()), 1.0)

        # Expected widths are only a weak prior; they are NOT used to place the
        # boundaries directly.
        weights = np.array([char_weight(c) for c in text], dtype=np.float32)
        targets = ink_w * weights / max(float(weights.sum()), 1.0)

        # Candidate boundaries: all plausible columns around each expected
        # cumulative position.  This keeps the DP fast on very wide photos.
        candidates = []
        cumulative = 0.0
        for j in range(1, n):
            cumulative += float(targets[j - 1])
            radius = max(12, int(targets[j - 1] * 0.90))
            lo = max(1, int(round(cumulative - radius)))
            hi = min(ink_w - 1, int(round(cumulative + radius)))
            candidates.append(range(lo, hi + 1))

        # Boundary cost: low ink is cheap, dense ink is expensive.  This is the
        # key difference from a grid: a boundary moves to the real visual valley.
        norm = smooth / peak
        boundary_cost = np.empty(ink_w + 1, dtype=np.float32)
        boundary_cost[:] = 1.0
        boundary_cost[1:ink_w] = norm[:-1] * 4.0

        # Dynamic programming over character boundaries.
        # dp[j][p] = best cost after placing j characters ending at p.
        inf = 1e30
        dp = [dict() for _ in range(n + 1)]
        prev = [dict() for _ in range(n + 1)]
        dp[0][0] = 0.0

        for j in range(1, n + 1):
            target = max(float(targets[j - 1]), 1.0)

            if j == n:
                ends = [ink_w]
            else:
                ends = candidates[j - 1]

            for end in ends:
                best_cost = inf
                best_start = None

                # The previous boundary should stay near the expected cumulative
                # position, but the actual optimum is still selected from image
                # evidence rather than forced to a fixed grid.
                min_seg = max(2, int(target * 0.25))
                max_seg = max(min_seg + 1, int(target * 1.75))

                for start, base in dp[j - 1].items():
                    seg_w = end - start
                    if seg_w < min_seg or seg_w > max_seg:
                        continue

                    # Soft width prior.  A true ink valley can beat this prior.
                    width_penalty = ((seg_w - target) / target) ** 2 * 0.55

                    # Reject segments containing virtually no ink.  This protects
                    # against a cut drifting into a large blank area.
                    seg_ink = float(ink[start:end].sum())
                    min_ink = max(1.0, 0.015 * h * seg_w)
                    empty_penalty = 0.0 if seg_ink >= min_ink else 3.0

                    cut = 0.0 if j == n else float(boundary_cost[end])
                    cost = base + width_penalty + empty_penalty + cut

                    if cost < best_cost:
                        best_cost = cost
                        best_start = start

                if best_start is not None:
                    dp[j][end] = best_cost
                    prev[j][end] = best_start

        if ink_w <= 0 or ink_w < n:
            return [(x0, y0, x1, y1)] * n

        # If the constrained DP could not find a valid path, use valley-based
        # greedy cuts rather than falling back to the old uniform grid.
        if ink_w not in dp[n]:
            cuts = []
            cumulative = 0.0
            for j in range(1, n):
                cumulative += float(targets[j - 1])
                radius = max(8, int(targets[j - 1] * 0.75))
                lo = max(1, int(round(cumulative - radius)))
                hi = min(ink_w - 1, int(round(cumulative + radius)))
                cut = lo + int(np.argmin(norm[lo:hi + 1]))
                cuts.append(cut)
        else:
            cuts = []
            pos = ink_w
            for j in range(n, 1, -1):
                pos = prev[j][pos]
                cuts.append(pos)
            cuts.reverse()

        bounds = [0] + cuts + [ink_w]
        result = []

        for i in range(n):
            sx, ex = int(bounds[i]), int(bounds[i + 1])
            if ex <= sx:
                result.append(None)
                continue

            seg_mask = mask[:, left + sx:left + ex]
            rows = np.where((seg_mask > 0).any(axis=1))[0]

            # Character box follows the actual ink vertically as well.  Add a
            # tiny padding so the highlight does not clip the outer stroke.
            if rows.size:
                sy = max(0, int(rows[0]) - 1)
                ey = min(h, int(rows[-1]) + 2)
            else:
                sy, ey = 0, h

            bx0 = x0 + left + sx
            bx1 = x0 + left + ex
            by0 = y0 + sy
            by1 = y0 + ey

            # Keep a minimum clickable area, but do not expand into neighboring
            # characters more than necessary.
            if bx1 <= bx0 or by1 <= by0:
                result.append(None)
            else:
                result.append((bx0, by0, bx1, by1))

        return result

    @staticmethod
    def _group_rows(lines):
        """
        lines: list of (text, x_min, y_min, x_max, y_max).
        Groups boxes that lie on the same horizontal line into rows.
        Returns a list of rows (top -> bottom); each row is sorted left -> right.
        """
        lines = sorted(lines, key=lambda l: (l[2] + l[4]) / 2)
        rows = []   # {"items": [...], "yc": float, "h": float}
        for item in lines:
            y0, y1 = item[2], item[4]
            yc, h = (y0 + y1) / 2, max(y1 - y0, 1)
            if rows and abs(yc - rows[-1]["yc"]) < 0.5 * max(h, rows[-1]["h"]):
                r = rows[-1]
                r["items"].append(item)
                r["yc"] += (yc - r["yc"]) / len(r["items"])
                r["h"] = max(r["h"], h)
            else:
                rows.append({"items": [item], "yc": yc, "h": h})
        return [sorted(r["items"], key=lambda l: l[1]) for r in rows]

    def run(self):
        try:
            # PaddleOCR 3.x / PP-OCRv6: predict() → list of Result objects (one per
            # image/page). Each Result behaves like a dict with 'rec_texts' (list of
            # recognized text lines) and 'rec_boxes' (Nx4 axis-aligned [x1,y1,x2,y2]).
            with _OCR_LOCK:
                results = self.reader.predict(self.image_path)
            img_pil = Image.open(self.image_path).convert("RGB")
            img_arr = np.array(img_pil)

            characters = []
            if not results:
                self.finished.emit(characters)
                return

            res = results[0]
            rec_texts = res.get("rec_texts", []) if hasattr(res, "get") else res["rec_texts"]
            rec_boxes = res.get("rec_boxes", []) if hasattr(res, "get") else res["rec_boxes"]

            # Text boxes found by the detector
            lines = []
            for text, box in zip(rec_texts, rec_boxes):
                if not text.strip():
                    continue
                x_min, y_min, x_max, y_max = [int(v) for v in box]
                lines.append((text, x_min, y_min, x_max, y_max))

            # Group boxes into visual rows (as on the photo), top -> bottom
            rows = self._group_rows(lines)

            for row_idx, row in enumerate(rows):
                for text, x_min, y_min, x_max, y_max in row:
                    # PaddleOCR gives us a box for the WHOLE text line, not for
                    # every character.  Do not split that box into an artificial
                    # uniform grid: estimate the actual character boundaries from
                    # the ink in the image using vertical projection + dynamic
                    # programming.  This is especially important for Chinese text,
                    # where glyphs have very different amounts of white space.
                    segments = self._segment_line(
                        img_arr, text, x_min, y_min, x_max, y_max
                    )

                    for ch, bbox in zip(text, segments):
                        if not is_wanted_char(ch) or bbox is None:
                            continue

                        cx_start, cy_start, cx_end, cy_end = bbox
                        crop = img_pil.crop((cx_start, cy_start, cx_end, cy_end))
                        x_center = (cx_start + cx_end) // 2
                        y_center = (cy_start + cy_end) // 2
                        characters.append((ch, x_center, y_center, crop, row_idx, bbox))

            self.finished.emit(characters)
        except Exception as e:
            tb = traceback.format_exc()
            short = _report_error("OCR текста", tb)
            self.error.emit(short)


class SingleOCRWorker(QThread):
    """Runs PaddleOCR on a single-character image."""
    finished = pyqtSignal(str, float)   # (detected_text, confidence)
    error = pyqtSignal(str)

    def __init__(self, reader, image_path, parent=None):
        super().__init__(parent)
        self.reader = reader
        self.image_path = image_path

    def run(self):
        try:
            # PaddleOCR 3.x / PP-OCRv6: predict() → list of Result objects.
            # Result['rec_texts'] / Result['rec_scores'] line up index-for-index.
            with _OCR_LOCK:
                results = self.reader.predict(self.image_path)
            if not results:
                self.finished.emit("", 0.0)
                return

            res = results[0]
            rec_texts  = res.get("rec_texts", []) if hasattr(res, "get") else res["rec_texts"]
            rec_scores = res.get("rec_scores", []) if hasattr(res, "get") else res["rec_scores"]

            if not rec_texts:
                self.finished.emit("", 0.0)
                return

            # Берём строку с наибольшей уверенностью
            best_idx = max(range(len(rec_texts)), key=lambda i: rec_scores[i])
            raw_text = rec_texts[best_idx].strip()
            conf     = float(rec_scores[best_idx])

            text = "".join(ch for ch in raw_text if is_wanted_char(ch))
            if not text:
                self.finished.emit("", 0.0)
            else:
                self.finished.emit(text, conf)
        except Exception as e:
            tb = traceback.format_exc()
            short = _report_error("OCR символа", tb)
            self.error.emit(short)


class HandwritingWorker(QThread):
    """
    Computes pairwise handwriting similarity using EfficientNet-B0 features.
    Also adds stroke-level features from OpenCV for higher accuracy.
    """
    finished = pyqtSignal(float, str) 
    error = pyqtSignal(str)

    def __init__(self, feature_extractor, image_paths, parent=None):
        super().__init__(parent)
        self.efficientnet, self.transform = feature_extractor
        self.image_paths = image_paths

    # ---- helpers ----

    @staticmethod
    def _stroke_features(path: str) -> np.ndarray:
        """
        Extract simple stroke-style features:
          - mean stroke width (via skeleton)
          - stroke slant angle (via Hough lines)
          - ink density
        Returns a 3-d feature vector.
        """
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            raise ValueError(f"OpenCV не смог прочитать изображение: {path}")
        #if img is None:
        #   return np.zeros(3)

        # Binarise
        _, bw = cv2.threshold(img, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Ink density
        density = bw.mean() / 255.0

        # Stroke width via skeleton → distance transform
        dist = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
        mean_stroke_w = float(dist[dist > 0].mean()) if dist[dist > 0].size else 0.0

        # Slant via HoughLinesP on Canny edges
        edges = cv2.Canny(img, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                                threshold=20, minLineLength=15, maxLineGap=5)
        angles = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                angles.append(angle)
        slant = float(np.mean(angles)) if angles else 0.0

        return np.array([density, mean_stroke_w / 50.0, slant / 90.0])

    def _deep_features(self, path: str) -> np.ndarray:
        import torch
        img = Image.open(path).convert("RGB")
        tensor = self.transform(img).unsqueeze(0)
        with torch.no_grad():
            feat = self.efficientnet(tensor)
        return feat.squeeze().numpy()

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def run(self):
        try:
            paths = self.image_paths
            n = len(paths)

            # Extract features for each image
            deep_feats   = [self._deep_features(p)   for p in paths]
            stroke_feats = [self._stroke_features(p) for p in paths]

            # Pairwise comparisons
            deep_sims, stroke_sims = [], []
            for i in range(n):
                for j in range(i + 1, n):
                    deep_sims.append(self._cosine(deep_feats[i], deep_feats[j]))
                    # stroke: use 1 - L2 distance (normalised)
                    s_dist = np.linalg.norm(stroke_feats[i] - stroke_feats[j])
                    stroke_sims.append(max(0.0, 1.0 - s_dist))

            deep_mean   = float(np.mean(deep_sims))
            stroke_mean = float(np.mean(stroke_sims))

            # Weighted combination (deep features are more reliable)
            combined = 0.75 * deep_mean + 0.25 * stroke_mean

            # Map cosine similarity [−1,1] → probability [0,1]
            # Empirically: same writer ≈ cos > 0.85, different ≈ cos < 0.65
            # Use a calibrated sigmoid
            probability = 1.0 / (1.0 + math.exp(-12.0 * (combined - 0.78)))
            probability = max(0.0, min(1.0, probability))

            detail = (
                f"Глубокие признаки (EfficientNet-B0): {deep_mean:.3f}\n"
                f"Признаки штриха (OpenCV):            {stroke_mean:.3f}\n"
                f"Взвешенная схожесть:                 {combined:.3f}\n"
                f"Вероятность одного автора:           {probability * 100:.1f}%"
            )
            self.finished.emit(probability, detail)

        except Exception as e:
            tb = traceback.format_exc()
            short = _report_error("Сравнение почерка", tb)
            self.error.emit(short)


# ─────────────────────────────────────────────
#  IMAGE WITH HOVER HIGHLIGHT
# ─────────────────────────────────────────────

class HighlightImageLabel(QLabel):
    """
    Shows an image (keeping aspect ratio) and, when the cursor is over a recognized
    character, draws a rectangle over that character and over every other box with
    the same character. `hover_changed` lets several widgets share one highlight.
    """
    hover_changed = pyqtSignal(str)   # hovered character, "" when none

    HL_COLOR = QColor(255, 215, 64)

    def __init__(self, placeholder="", parent=None):
        super().__init__(placeholder, parent)
        self._placeholder = placeholder
        self._pm        = None     # QPixmap of the original image
        self._boxes     = []       # [(char, (x0, y0, x1, y1)), ...] in image pixels
        self._highlight = ""
        self.setMouseTracking(True)

    # ---- public API ----

    def set_image(self, pixmap: QPixmap):
        self._pm        = pixmap
        self._boxes     = []
        self._highlight = ""
        self.setText("")
        self.unsetCursor()
        self.update()

    def clear_image(self):
        self._pm        = None
        self._boxes     = []
        self._highlight = ""
        self.setText(self._placeholder)
        self.unsetCursor()
        self.update()

    def set_boxes(self, boxes):
        self._boxes     = [(ch, tuple(bb)) for ch, bb in boxes]
        self._highlight = ""
        self.update()

    def set_highlight(self, ch: str):
        if ch != self._highlight:
            self._highlight = ch
            self.update()

    # ---- geometry ----

    def _geometry(self):
        """(target QRectF where the image is drawn, scale) or None."""
        if self._pm is None or self._pm.isNull():
            return None
        area = self.rect().adjusted(8, 8, -8, -8)
        if area.width() <= 0 or area.height() <= 0:
            return None
        scale = min(area.width() / self._pm.width(), area.height() / self._pm.height())
        w, h  = self._pm.width() * scale, self._pm.height() * scale
        x = area.x() + (area.width() - w) / 2
        y = area.y() + (area.height() - h) / 2
        return QRectF(x, y, w, h), scale

    def _hit(self, pos) -> str:
        geo = self._geometry()
        if geo is None or not self._boxes:
            return ""
        rect, scale = geo
        x = (pos.x() - rect.x()) / scale
        y = (pos.y() - rect.y()) / scale
        best, best_area = "", None
        for ch, (x0, y0, x1, y1) in self._boxes:
            if x0 <= x <= x1 and y0 <= y <= y1:
                area = (x1 - x0) * (y1 - y0)
                if best_area is None or area < best_area:
                    best, best_area = ch, area
        return best

    # ---- events ----

    def mouseMoveEvent(self, event):
        ch = self._hit(event.position())
        self.setCursor(Qt.CursorShape.PointingHandCursor if ch
                       else Qt.CursorShape.ArrowCursor)
        if ch != self._highlight:
            self.set_highlight(ch)
            self.hover_changed.emit(ch)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        if self._highlight:
            self.set_highlight("")
            self.hover_changed.emit("")
        super().leaveEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)          # border / placeholder text
        geo = self._geometry()
        if geo is None:
            return
        rect, scale = geo
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.drawPixmap(rect, self._pm, QRectF(self._pm.rect()))

        if self._highlight:
            fill = QColor(self.HL_COLOR)
            fill.setAlpha(70)
            p.setPen(QPen(self.HL_COLOR, 2))
            p.setBrush(fill)
            for ch, (x0, y0, x1, y1) in self._boxes:
                if ch == self._highlight:
                    p.drawRect(QRectF(rect.x() + x0 * scale, rect.y() + y0 * scale,
                                      (x1 - x0) * scale, (y1 - y0) * scale))
        p.end()


# ─────────────────────────────────────────────
#  MAIN WINDOW
# ─────────────────────────────────────────────

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chinese Character Recognition")
        self.setMinimumSize(1280, 780)
        self.setStyleSheet(self.global_style())

        # ML models (filled after ModelLoader finishes)
        self._ocr_reader        = None
        self._feature_extractor = None

        # Active workers (keep refs to avoid GC)
        self._active_worker = None
        self._keepalive     = []     # extra running workers (avoid GC while running)

        root = QVBoxLayout()

        # ── Status bar ──
        self._status_label = QLabel("Загрузка моделей")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setWordWrap(True)
        self._status_label.setStyleSheet("color: #ffd740; font-size: 13px; padding: 4px;")
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)    # indeterminate
        self._progress_bar.setFixedHeight(6)
        self._progress_bar.setTextVisible(False)
        root.addWidget(self._status_label)
        root.addWidget(self._progress_bar)

        # ── Tabs ──
        self.tabs = QTabWidget()
        self.tabs.setEnabled(False)   # disabled until models load
        self.tabs.addTab(self._build_single_tab(), "Один символ")
        self.tabs.addTab(self._build_text_tab(),   "Фото текста")
        self.tabs.addTab(self._build_hw_tab(),     "Сравнение почерка(wip)")
        root.addWidget(self.tabs)

        self.setLayout(root)

        # Start model loading
        self._loader = ModelLoader()
        self._loader.progress.connect(self._on_load_progress)
        self._loader.finished.connect(self._on_models_ready)
        self._loader.error.connect(self._on_load_error)
        self._loader.start()

    # ──────────────────────────────────────────
    # STYLE
    # ──────────────────────────────────────────

    def global_style(self):
        return """
        QWidget {
            background-color: #1e1e2f;
            color: #e0e0e0;
            font-size: 15px;
        }
        QTabBar::tab {
            background: #2c2c3e;
            padding: 10px 26px;
            border-radius: 8px;
            margin: 4px;
            color: #aaa;
        }
        QTabBar::tab:selected { background: #3d5afe; color: white; }
        QPushButton {
            background-color: #3d5afe;
            border-radius: 8px;
            padding: 9px 14px;
            color: white;
        }
        QPushButton:hover  { background-color: #536dfe; }
        QPushButton:disabled { background-color: #444; color: #888; }
        QTextEdit, QListWidget {
            background-color: #252536;
            border: 1px solid #3a3a55;
            border-radius: 10px;
            padding: 6px;
        }
        QScrollArea { border: none; background: transparent; }
        QProgressBar {
            background: #2c2c3e;
            border-radius: 3px;
        }
        QProgressBar::chunk { background: #3d5afe; border-radius: 3px; }
        """

    def _card(self):
        f = QFrame()
        f.setStyleSheet(
            "QFrame { background-color: #252536; border-radius: 14px; padding: 16px; }"
        )
        return f

    # ──────────────────────────────────────────
    # MODEL LOADING CALLBACKS
    # ──────────────────────────────────────────

    def _on_load_progress(self, msg: str):
        self._status_label.setText(f"{msg}")

    def _on_models_ready(self, reader, feature_extractor):
        self._ocr_reader        = reader
        self._feature_extractor = feature_extractor
        self._progress_bar.setRange(0, 1)
        self._progress_bar.setValue(1)
        self._status_label.setText("Модели загружены")
        self._status_label.setStyleSheet("color: #69f0ae; font-size: 13px; padding: 4px;")
        self.tabs.setEnabled(True)

    def _on_load_error(self, msg: str):
        self._progress_bar.setRange(0, 1)
        self._status_label.setText(f"Ошибка загрузки: {msg}")
        self._status_label.setStyleSheet("color: #ff5252; font-size: 13px; padding: 4px;")

    # ──────────────────────────────────────────
    # TAB 1 — SINGLE CHARACTER
    # ──────────────────────────────────────────

    def _build_single_tab(self):
        tab = QWidget()
        outer = QHBoxLayout()

        card = self._card()
        lay  = QVBoxLayout()

        btn = QPushButton("Загрузить фото символа")
        btn.clicked.connect(self._load_single_image)

        self._single_img_lbl = QLabel("Загрузите изображение символа")
        self._single_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._single_img_lbl.setMinimumHeight(220)
        self._single_img_lbl.setStyleSheet(
            "border: 2px dashed #3d5afe; border-radius: 12px; color: #888;"
        )

        self._single_status = QLabel("")
        self._single_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._single_status.setWordWrap(True)
        self._single_status.setStyleSheet("color: #ffd740; font-size: 13px;")

        self._single_char_big = QLabel("")
        self._single_char_big.setFont(QFont("Microsoft YaHei", 100))
        self._single_char_big.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._single_char_info = QTextEdit()
        self._single_char_info.setReadOnly(True)
        self._single_char_info.setPlaceholderText("Здесь появится информация о символе")

        lay.addWidget(btn)
        lay.addWidget(self._single_img_lbl)
        lay.addWidget(self._single_status)
        lay.addWidget(self._single_char_big)
        lay.addWidget(self._single_char_info)
        card.setLayout(lay)
        outer.addWidget(card)
        tab.setLayout(outer)
        return tab

    def _load_single_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите изображение", "",
            "Изображения (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not path:
            return

        px = QPixmap(path)
        self._single_img_lbl.setPixmap(
            px.scaled(280, 280, Qt.AspectRatioMode.KeepAspectRatio,
                      Qt.TransformationMode.SmoothTransformation)
        )
        self._single_char_big.setText("")
        self._single_char_info.setText("")
        self._single_status.setText("Распознавание")

        worker = SingleOCRWorker(self._ocr_reader, path)
        worker.finished.connect(self._on_single_ocr_done)
        worker.error.connect(lambda e: self._single_status.setText(f"❌ {e}"))
        self._active_worker = worker
        worker.start()

    def _on_single_ocr_done(self, text: str, conf: float):
        if not text:
            self._single_status.setText("Символ не распознан")
            return

        # Show first recognised character prominently
        #first_char = text[0]
        #self._single_char_big.setText(first_char)

        from pypinyin import pinyin, Style
        py_list = pinyin(text, style=Style.TONE)
        py_str  = " ".join(item[0] for item in py_list)

        # Collect meanings for each character in text
        meanings = [f"  {ch}  →  {char_meaning(ch)}" for ch in text]
        meaning_block = "\n".join(meanings)

        self._single_char_info.setText(
            f"Распознанный текст: {text}\n"
            f"Пиньинь:  {py_str}\n"
            f"Уверенность модели: {conf * 100:.1f}%\n\n"
            f"Значения:\n{meaning_block}"
        )
        self._single_status.setText("Готово")
        self._single_status.setStyleSheet("color: #69f0ae; font-size: 13px;")

    # ──────────────────────────────────────────
    # TAB 2 — TEXT PAGE
    # ──────────────────────────────────────────

    def _build_text_tab(self):
        tab    = QWidget()
        outer  = QHBoxLayout()
        left_l = QVBoxLayout()

        btn = QPushButton("Загрузить фото текста")
        btn.clicked.connect(self._load_text_image)

        self._text_path = None
        self._text_img_lbl = HighlightImageLabel("Загрузите изображение текста")
        self._text_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._text_img_lbl.setMinimumHeight(260)
        self._text_img_lbl.setSizePolicy(QSizePolicy.Policy.Expanding,
                                         QSizePolicy.Policy.Expanding)
        self._text_img_lbl.setStyleSheet(
            "border: 2px dashed #3d5afe; border-radius: 12px; color: #888;"
        )

        self._text_status = QLabel("")
        self._text_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._text_status.setWordWrap(True)
        self._text_status.setStyleSheet("color: #ffd740; font-size: 13px;")

        self._chars_area   = QScrollArea()
        self._chars_widget = QWidget()
        self._chars_layout = QGridLayout()
        self._chars_layout.setSpacing(4)
        self._chars_widget.setLayout(self._chars_layout)
        self._chars_area.setWidget(self._chars_widget)
        self._chars_area.setWidgetResizable(True)

        left_l.addWidget(btn)
        left_l.addWidget(self._text_img_lbl, 3)
        left_l.addWidget(self._text_status)
        left_l.addWidget(self._chars_area, 2)

        # Info panel
        info_card = self._card()
        info_l    = QVBoxLayout()

        self._sel_char_lbl = QLabel("—")
        self._sel_char_lbl.setFont(QFont("Microsoft YaHei", 72))
        self._sel_char_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._sel_char_lbl.setMinimumHeight(0)

        self._char_info_te = QTextEdit()
        self._char_info_te.setReadOnly(True)
        self._char_info_te.setPlaceholderText("Нажмите на символ, чтобы увидеть информацию")

        # Thumbnail of the cropped character
        self._crop_lbl = QLabel()
        self._crop_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._crop_lbl.setFixedHeight(0)

        info_l.addWidget(self._crop_lbl)
        #info_l.addWidget(self._sel_char_lbl)
        info_l.addWidget(self._char_info_te)
        info_card.setLayout(info_l)

        outer.addLayout(left_l, 2)
        outer.addWidget(info_card, 1)
        tab.setLayout(outer)
        return tab

    def _load_text_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите изображение", "",
            "Изображения (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not path:
            return

        px = QPixmap(path)
        if px.isNull():
            self._text_status.setText("❌ Не удалось открыть изображение")
            return
        self._text_path = path
        self._text_img_lbl.set_image(px)
        self._text_status.setText("PaddleOCR сегментирует символы")

        # Clear old buttons
        self._clear_chars()

        worker = OCRWorker(self._ocr_reader, path)
        worker.finished.connect(
            lambda chars, p=path: self._on_text_ocr_done(chars) if p == self._text_path else None
        )
        worker.error.connect(lambda e: self._text_status.setText(f"❌ {e}"))
        self._keep_worker(worker)
        worker.start()

    def _keep_worker(self, worker):
        self._keepalive = [w for w in self._keepalive if w.isRunning()]
        self._keepalive.append(worker)

    def _clear_chars(self):
        lay = self._chars_layout
        for i in reversed(range(lay.count())):
            w = lay.itemAt(i).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        for c in range(lay.columnCount()):
            lay.setColumnStretch(c, 0)
        for r in range(lay.rowCount()):
            lay.setRowStretch(r, 0)

    def _on_text_ocr_done(self, characters):
        """characters: list of (char, x_center, y_center, crop_pil, row_index, bbox)"""
        self._text_img_lbl.set_boxes([(c[0], c[5]) for c in characters])
        if not characters:
            self._text_status.setText("Текст не найден")
            return

        # Rows top -> bottom, characters left -> right inside a row
        characters.sort(key=lambda c: (c[4], c[1]))

        # Original row indices may have gaps (rows without CJK chars) — compact them
        row_map = {r: i for i, r in enumerate(sorted({c[4] for c in characters}))}

        next_col = {}
        max_col  = 0
        for ch, xc, yc, crop, row, _bbox in characters:
            r   = row_map[row]
            col = next_col.get(r, 0)
            next_col[r] = col + 1
            max_col = max(max_col, col)

            if is_punct(ch):
                # Punctuation: no button, just the sign itself between buttons
                lbl = QLabel(ch)
                lbl.setFixedSize(18, BTN_SIZE)
                lbl.setFont(QFont("Microsoft YaHei", BTN_FONT))
                lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                lbl.setStyleSheet(
                    "background: transparent; color: #e0e0e0; padding: 0;"
                )
                self._chars_layout.addWidget(lbl, r, col)
            else:
                btn = QPushButton(ch)
                btn.setFixedSize(BTN_SIZE, BTN_SIZE)
                btn.setFont(QFont("Microsoft YaHei", BTN_FONT))
                btn.setStyleSheet("padding: 0;")
                btn.setToolTip(f"({xc}, {yc})")
                btn.clicked.connect(
                    lambda _, c=ch, cr=crop: self._show_char_info(c, cr)
                )
                self._chars_layout.addWidget(btn, r, col)

        # Stretch after the last row / column keeps the buttons packed top-left
        self._chars_layout.setColumnStretch(max_col + 1, 1)
        self._chars_layout.setRowStretch(len(row_map), 1)

        n_buttons = sum(1 for c in characters if not is_punct(c[0]))
        self._text_status.setText(
            f"Найдено символов: {n_buttons} (строк: {len(row_map)})"
        )
        self._text_status.setStyleSheet("color: #69f0ae; font-size: 13px;")

    def _show_char_info(self, ch: str, crop: Image.Image):
        self._sel_char_lbl.setText(ch)

        # Show crop thumbnail
        try:
            qimg = self._pil_to_qimage(crop)
            px   = QPixmap.fromImage(qimg).scaled(
                80, 80,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self._crop_lbl.setPixmap(px)
        except Exception:
            self._crop_lbl.clear()

        from pypinyin import pinyin, Style
        if is_cjk(ch):
            py_list = pinyin(ch, style=Style.TONE)
            py_str  = " ".join(item[0] for item in py_list)
        else:
            py_str = "—"
        meaning = char_meaning(ch)

        self._char_info_te.setText(
            f"Символ:   {ch}\n"
            f"Пиньинь:  {py_str}\n"
            f"Значение: {meaning}"
        )

    # ──────────────────────────────────────────
    # TAB 3 — HANDWRITING COMPARISON
    # ──────────────────────────────────────────

    _HW_PLACEHOLDER = "Изображение не выбрано"
    _HW_VERDICT_DEFAULT = "Выберите 2\nизображения"

    def _build_hw_tab(self):
        tab    = QWidget()
        outer  = QHBoxLayout()

        # Exactly two slots: paths + widgets
        self._hw_paths    = [None, None]
        self._hw_previews = []
        self._hw_names    = []
        self._hw_ocr_pending = set()

        # Left: two image slots + controls
        left_c = self._card()
        left_l = QVBoxLayout()

        slots_l = QHBoxLayout()
        for idx in range(2):
            col = QVBoxLayout()

            title = QLabel(f"Изображение {idx + 1}")
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.setStyleSheet("font-weight: bold; padding: 0;")

            preview = HighlightImageLabel(self._HW_PLACEHOLDER)
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setMinimumSize(250, 240)
            preview.setSizePolicy(QSizePolicy.Policy.Expanding,
                                  QSizePolicy.Policy.Expanding)
            preview.setStyleSheet(
                "border: 2px dashed #3d5afe; border-radius: 12px; "
                "color: #888; padding: 4px;"
            )

            name = QLabel("")
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name.setStyleSheet("color: #aaa; font-size: 12px; padding: 0;")

            btn = QPushButton(f"Выбрать изображение {idx + 1}")
            btn.clicked.connect(lambda _, i=idx: self._hw_pick_image(i))

            col.addWidget(title)
            col.addWidget(preview, 1)
            col.addWidget(name)
            col.addWidget(btn)
            slots_l.addLayout(col, 1)

            self._hw_previews.append(preview)
            self._hw_names.append(name)

        # Hovering a character on one image highlights the same character on both
        for preview in self._hw_previews:
            preview.hover_changed.connect(self._hw_set_highlight)

        clr_btn = QPushButton("Очистить")
        clr_btn.clicked.connect(self._hw_clear)
        clr_btn.setStyleSheet(
            "QPushButton { background: #c62828; } QPushButton:hover { background: #e53935; }"
        )

        cmp_btn = QPushButton("Сравнить почерк")
        cmp_btn.clicked.connect(self._hw_compare)

        self._hw_status = QLabel("")
        self._hw_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hw_status.setWordWrap(True)
        self._hw_status.setStyleSheet("color: #ffd740; font-size: 13px;")

        self._hw_hint = QLabel("")
        self._hw_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hw_hint.setWordWrap(True)
        self._hw_hint.setStyleSheet("color: #aaa; font-size: 12px;")

        left_l.addLayout(slots_l, 1)
        left_l.addWidget(clr_btn)
        left_l.addWidget(cmp_btn)
        left_l.addWidget(self._hw_status)
        left_l.addWidget(self._hw_hint)
        left_c.setLayout(left_l)

        # Right: result panel
        right_c = self._card()
        right_l = QVBoxLayout()

        self._hw_verdict = QLabel(self._HW_VERDICT_DEFAULT)
        self._hw_verdict.setFont(QFont("Arial", 22, QFont.Weight.Bold))
        self._hw_verdict.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hw_verdict.setWordWrap(True)

        self._hw_prob_bar = QProgressBar()
        self._hw_prob_bar.setRange(0, 100)
        self._hw_prob_bar.setValue(0)
        self._hw_prob_bar.setFixedHeight(22)
        self._hw_prob_bar.setFormat("%v%")

        self._hw_detail = QTextEdit()
        self._hw_detail.setReadOnly(True)
        self._hw_detail.setPlaceholderText("Детали сравнения появятся здесь…")

        right_l.addWidget(self._hw_verdict)
        right_l.addSpacing(10)
        right_l.addWidget(QLabel("Вероятность одного автора:"))
        right_l.addWidget(self._hw_prob_bar)
        right_l.addSpacing(10)
        right_l.addWidget(QLabel("Подробности:"))
        right_l.addWidget(self._hw_detail)
        right_c.setLayout(right_l)

        outer.addWidget(left_c, 3)
        outer.addWidget(right_c, 2)
        tab.setLayout(outer)
        return tab

    def _hw_reset_result(self):
        self._hw_verdict.setText(self._HW_VERDICT_DEFAULT)
        self._hw_verdict.setStyleSheet("")
        self._hw_detail.clear()
        self._hw_prob_bar.setValue(0)

    def _hw_pick_image(self, idx: int):
        path, _ = QFileDialog.getOpenFileName(
            self, f"Выберите изображение {idx + 1}", "",
            "Изображения (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not path:
            return

        px = QPixmap(path)
        if px.isNull():
            self._hw_status.setText("❌ Не удалось открыть изображение")
            self._hw_status.setStyleSheet("color: #ff5252; font-size: 13px;")
            return

        other = self._hw_paths[1 - idx]
        if other and os.path.abspath(other) == os.path.abspath(path):
            self._hw_status.setText("Выберите два разных изображения")
            self._hw_status.setStyleSheet("color: #ffd740; font-size: 13px;")
            return

        self._hw_paths[idx] = path
        self._hw_previews[idx].set_image(px)
        name = os.path.basename(path)
        self._hw_names[idx].setText(
            self._hw_names[idx].fontMetrics().elidedText(
                name, Qt.TextElideMode.ElideMiddle, 300)
        )
        self._hw_names[idx].setToolTip(path)

        self._hw_reset_result()
        self._hw_status.setStyleSheet("color: #ffd740; font-size: 13px;")
        if all(self._hw_paths):
            self._hw_status.setText("Оба изображения выбраны — можно сравнивать")
        else:
            self._hw_status.setText("Выберите второе изображение")

        self._hw_start_ocr(idx, path)

    # ---- OCR for hover highlighting ----

    def _hw_start_ocr(self, idx: int, path: str):
        self._hw_ocr_pending.add(idx)
        self._hw_update_hint()

        worker = OCRWorker(self._ocr_reader, path)
        worker.finished.connect(
            lambda chars, i=idx, p=path: self._on_hw_ocr_done(i, p, chars)
        )
        worker.error.connect(
            lambda e, i=idx, p=path: self._on_hw_ocr_error(i, p)
        )
        self._keep_worker(worker)
        worker.start()

    def _on_hw_ocr_done(self, idx: int, path: str, characters):
        if self._hw_paths[idx] != path:      # image was replaced / cleared meanwhile
            return
        self._hw_previews[idx].set_boxes([(c[0], c[5]) for c in characters])
        self._hw_ocr_pending.discard(idx)
        self._hw_update_hint()

    def _on_hw_ocr_error(self, idx: int, path: str):
        if self._hw_paths[idx] != path:
            return
        self._hw_ocr_pending.discard(idx)
        self._hw_hint.setText("Не удалось распознать символы для подсветки")

    def _hw_update_hint(self):
        if self._hw_ocr_pending:
            self._hw_hint.setText("Распознаю символы для подсветки…")
        elif not any(self._hw_paths):
            self._hw_hint.setText("")
        elif not any(p._boxes for p in self._hw_previews):
            self._hw_hint.setText("Символы на изображениях не найдены")
        else:
            self._hw_hint.setText(
                "Наведите курсор на символ — такие же символы подсветятся на обоих изображениях"
            )

    def _hw_set_highlight(self, ch: str):
        """
        Highlight only an EXACT character match that exists in BOTH images.

        The OCR result supplies a text-line detection box (rec_box), while the
        character bbox stored in each preview is the finalized character box
        derived inside that model box.  Hovering one image must therefore never
        make a character that exists only in the other image light up.
        """
        if not ch or len(ch) != 1:
            for preview in self._hw_previews:
                preview.set_highlight("")
            return

        loaded = [p for p in self._hw_previews if p._pm is not None and p._boxes]
        if len(loaded) < 2:
            for preview in self._hw_previews:
                preview.set_highlight("")
            return

        # Exact Unicode character intersection, not fuzzy matching and not
        # substring matching.  A character is highlighted only if OCR found
        # that exact character in both images.
        present = [
            any(box_ch == ch for box_ch, _bbox in preview._boxes)
            for preview in loaded
        ]
        shared = all(present)

        for preview in self._hw_previews:
            preview.set_highlight(ch if shared else "")

    def _hw_clear(self):
        self._hw_paths = [None, None]
        self._hw_ocr_pending.clear()
        for preview, name in zip(self._hw_previews, self._hw_names):
            preview.clear_image()
            name.setText("")
            name.setToolTip("")
        self._hw_reset_result()
        self._hw_status.setText("")
        self._hw_hint.setText("")

    def _hw_compare(self):
        if not all(self._hw_paths):
            self._hw_status.setStyleSheet("color: #ffd740; font-size: 13px;")
            self._hw_status.setText("Нужно выбрать ровно 2 изображения")
            return

        paths = list(self._hw_paths)
        self._hw_status.setStyleSheet("color: #ffd740; font-size: 13px;")
        self._hw_status.setText("Анализ почерка")
        self._hw_verdict.setText("…")
        self._hw_verdict.setStyleSheet("")

        worker = HandwritingWorker(self._feature_extractor, paths)
        worker.finished.connect(self._on_hw_done)
        worker.error.connect(lambda e: self._hw_status.setText(f"❌ {e}"))
        self._active_worker = worker
        worker.start()

    def _on_hw_done(self, prob: float, detail: str):
        pct = int(prob * 100)
        self._hw_prob_bar.setValue(pct)

        if prob >= 0.75:
            verdict = f"Вероятно один автор\n({pct}%)"
            color   = "#69f0ae"
        elif prob >= 0.45:
            verdict = f"Неоднозначно\n({pct}%)"
            color   = "#ffd740"
        else:
            verdict = f"Вероятно разные авторы\n({pct}%)"
            color   = "#ff5252"

        self._hw_verdict.setText(verdict)
        self._hw_verdict.setStyleSheet(f"color: {color};")
        self._hw_detail.setText(detail)
        self._hw_status.setText("Анализ завершён")
        self._hw_status.setStyleSheet("color: #69f0ae; font-size: 13px;")

    # ──────────────────────────────────────────
    # UTILS
    # ──────────────────────────────────────────

    @staticmethod
    def _pil_to_qimage(pil_img: Image.Image) -> QImage:
        pil_img = pil_img.convert("RGBA")
        data    = pil_img.tobytes("raw", "RGBA")
        return QImage(data, pil_img.width, pil_img.height,
                      QImage.Format.Format_RGBA8888)


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())