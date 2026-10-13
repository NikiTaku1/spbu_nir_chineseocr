"""
Chinese Character Recognition App
==================================
Models used:
  - PaddleOCR 3.7 / PP-OCRv6 (ch) — detection + recognition for printed & handwritten Chinese
  - pypinyin                      — pinyin / tone lookup (offline)
  - torchvision EfficientNet-B0   — deep feature extraction for handwriting comparison (1280-d)

Install dependencies:
    pip install "paddlepaddle>=3.7" "paddleocr>=3.7" pypinyin torch torchvision pillow numpy opencv-python PyQt6

Hover-highlighting ("Фото текста" and "Сравнение почерка" tabs):
  - every text line is split into characters from the INK itself (see the
    "PER-CHARACTER SEGMENTATION" section), PaddleOCR's `return_word_box` is only used
    for the approximate x-position of each character.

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
from PIL import Image, ImageOps

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QTabWidget,
    QTextEdit, QScrollArea, QGridLayout,
    QListWidget, QFrame, QProgressBar, QSizePolicy,
    QListWidgetItem,
)
from PyQt6.QtGui import QPixmap, QFont, QImage, QColor, QPainter, QPolygonF, QPen
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QMutex, QPointF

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
#  IMAGE HELPERS + PER-CHARACTER SEGMENTATION
# ─────────────────────────────────────────────
#
# PaddleOCR recognises text per LINE. To get a region for every single character
# (needed for hover-highlighting) two things are combined:
#
#   1. PaddleOCR itself: predict(..., return_word_box=True) returns, for every
#      line, the CTC position of each character. Paddle gives every Chinese
#      character a box of the SAME width (average pitch) -> that is a grid, which
#      breaks on handwriting with uneven glyph sizes. So only the CENTRES of
#      those boxes are used, as anchors ("roughly here is character #i").
#
#   2. Ink analysis: the line is straightened (perspective warp by the detected
#      quad, so tilted lines work), binarised, and split into connected
#      components. The components are assigned to the characters in reading
#      order (dynamic programming, anchors decide who is who) and every
#      character's box is the union of ITS OWN ink. Glyphs that touch each other
#      are cut at the ink valley between neighbouring anchors.
#
# If word boxes are unavailable (old PaddleOCR / inconsistent output) the anchors
# are laid out proportionally over the ink extent of the line instead.

_OCR_LOCK = threading.Lock()   # the Paddle predictor is not thread-safe


def load_image_rgb(path: str) -> np.ndarray:
    """Load an image as RGB ndarray, honouring EXIF orientation (phone photos)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.array(im.convert("RGB"))


def rgb_to_qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


class CharRegion:
    """One recognised character and where it sits on the image (original pixel coords)."""
    __slots__ = ("ch", "poly", "row", "bbox", "xc", "yc", "crop")

    def __init__(self, ch, poly, row=0, crop=None):
        self.ch   = ch
        self.poly = poly                      # 4 (x, y) points, may be tilted
        self.row  = row
        self.crop = crop                      # PIL crop of the character
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        self.bbox = (min(xs), min(ys), max(xs), max(ys))
        self.xc   = int((self.bbox[0] + self.bbox[2]) / 2)
        self.yc   = int((self.bbox[1] + self.bbox[3]) / 2)


def _order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _paddle_anchors(text, word_items, word_boxes, poly):
    """
    Character centres (as fractions 0..1 of the line length) from Paddle's
    word boxes. Non-CJK "words" (digits, Latin) come as one box -> split by glyph
    weight. Returns None if Paddle's output is not consistent with `text`.
    """
    try:
        if word_items is None or word_boxes is None:
            return None
        word_items = [str(w) for w in word_items]
        if len(word_items) != len(word_boxes) or "".join(word_items) != text:
            return None
        poly = np.asarray(poly, dtype=float).reshape(-1, 2)
        if len(poly) != 4:
            return None
        x0, x1 = poly[0][0], poly[1][0]       # same reference Paddle used
        if x1 - x0 < 4:
            return None

        out = []
        for item, box in zip(word_items, word_boxes):
            b = np.asarray(box, dtype=float).reshape(-1, 2)
            a = (b[:, 0].min() - x0) / (x1 - x0)
            c = (b[:, 0].max() - x0) / (x1 - x0)
            ws, acc = [char_weight(ch) for ch in item], 0.0
            tot = float(sum(ws)) or 1.0
            for w in ws:
                out.append(a + (c - a) * (acc + w / 2.0) / tot)
                acc += w
        if len(out) != len(text):
            return None
        if any(out[i + 1] < out[i] - 0.01 for i in range(len(out) - 1)):
            return None
        return [float(v) for v in np.maximum.accumulate(out)]
    except Exception:
        return None


def _weighted_anchors(text, x_lo, x_hi):
    """Fallback anchors: glyphs laid out proportionally (CJK = 2 units, narrow = 1)."""
    weights = [char_weight(c) for c in text]
    unit = max(x_hi - x_lo, 1.0) / max(sum(weights), 1)
    out, acc = [], 0.0
    for w in weights:
        out.append(x_lo + (acc + w / 2.0) * unit)
        acc += w
    return out


def _binarize(strip: np.ndarray) -> np.ndarray:
    """Ink = 255. Background is flattened first, so shadows / uneven light on photos don't matter."""
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    if np.median(gray) < 110:                   # light ink on a dark background
        gray = 255 - gray
    h = gray.shape[0]
    k = max(7, int(h * 0.35)) | 1
    bg = cv2.dilate(gray, np.ones((k, k), np.uint8))          # paper brightness estimate
    bg = cv2.GaussianBlur(bg, (0, 0), max(1.0, k / 4.0))
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    norm = cv2.GaussianBlur(norm, (3, 3), 0)
    if int(norm.max()) - int(norm.min()) < 25:               # blank strip
        return np.zeros_like(norm)
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return bw


def _line_components(bw: np.ndarray):
    H = bw.shape[0]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    min_area = max(4, int(0.0016 * H * H))
    comps = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if a < min_area:
            continue
        # slivers of the neighbouring lines, cut off by the edge of the line box
        if (y == 0 or y + h >= H) and h < 0.3 * H:
            continue
        comps.append({"id": i, "x0": x, "y0": y, "x1": x + w, "y1": y + h})
    return lab, comps


def _split_wide(lab, comp, anchors, cw):
    """A component much wider than a character that contains several anchors = touching glyphs.
    Cut it at the ink valley between neighbouring anchors."""
    x0, y0, x1, y1 = comp["x0"], comp["y0"], comp["x1"], comp["y1"]
    if x1 - x0 <= 1.45 * cw:
        return [comp]
    inside = [a for a in anchors if x0 + 0.2 * cw < a < x1 - 0.2 * cw]
    if len(inside) < 2:
        return [comp]

    mask = lab[y0:y1, x0:x1] == comp["id"]
    proj = np.convolve(mask.sum(axis=0).astype(float), np.ones(3) / 3.0, mode="same")
    pmax = max(proj.max(), 1.0)
    cuts = []
    for a, b in zip(inside, inside[1:]):
        d = b - a
        lo = int(max(a + 0.25 * d, x0)) - x0
        hi = int(min(a + 0.75 * d, x1 - 1)) - x0
        mid = (a + b) / 2.0
        if hi <= lo:
            cuts.append(int(mid) - x0)
            continue
        xs = np.arange(lo, hi + 1)
        score = proj[xs] / pmax + 0.3 * np.abs(xs + x0 - mid) / d
        cuts.append(int(xs[np.argmin(score)]))

    bounds = [0] + sorted(cuts) + [mask.shape[1]]
    pieces = []
    for s, e in zip(bounds, bounds[1:]):
        ys, xs = np.nonzero(mask[:, s:e])
        if len(xs) < 4:
            continue
        pieces.append({"id": comp["id"],
                       "x0": x0 + s + int(xs.min()), "x1": x0 + s + int(xs.max()) + 1,
                       "y0": y0 + int(ys.min()),     "y1": y0 + int(ys.max()) + 1})
    return pieces or [comp]


def _assign_components(xs, anchors, skip_pen, cw):
    """
    Monotonic assignment of components (sorted by x) to characters (sorted by anchor):
    minimises sum of squared normalised distances, a character left without any ink
    costs skip_pen[i]. Returns char index per component.
    """
    M, N = len(xs), len(anchors)
    INF = float("inf")
    S = [0.0] * (N + 1)
    for i in range(N):
        S[i + 1] = S[i] + skip_pen[i]

    def cost(k, i):
        return ((xs[k] - anchors[i]) / cw) ** 2

    dp   = [[INF] * N for _ in range(M)]
    back = [[-1] * N for _ in range(M)]
    for i in range(N):
        dp[0][i] = S[i] + cost(0, i)
    for k in range(1, M):
        best, best_i = INF, -1          # min over i' < i of dp[k-1][i'] - S[i'+1]
        for i in range(N):
            stay = dp[k - 1][i]
            move = S[i] + best if best_i >= 0 else INF
            if stay <= move:
                dp[k][i], back[k][i] = stay + cost(k, i), i
            else:
                dp[k][i], back[k][i] = move + cost(k, i), best_i
            v = dp[k - 1][i] - S[i + 1]
            if v < best:
                best, best_i = v, i

    end = [dp[M - 1][i] + (S[N] - S[i + 1]) for i in range(N)]
    i = int(np.argmin(end))
    assign = [0] * M
    for k in range(M - 1, -1, -1):
        assign[k] = i
        i = back[k][i]
    return assign


def segment_line(strip: np.ndarray, text: str, anchors_frac=None):
    """
    strip: straightened line image (RGB, text runs left -> right).
    Returns for every character of `text` its tight ink box (x0, y0, x1, y1) in
    strip coordinates, or None if no ink was found for it.
    """
    n = len(text)
    H, W = strip.shape[:2]
    out = [None] * n
    if n == 0:
        return out

    lab, comps = _line_components(_binarize(strip))
    if not comps:
        return out

    if anchors_frac is not None:
        anchors = [t * W for t in anchors_frac]
    else:
        anchors = _weighted_anchors(text, min(c["x0"] for c in comps),
                                          max(c["x1"] for c in comps))
    if n > 1:
        d = np.diff(anchors)
        d = d[d > 1]
        cw = float(np.median(d)) if len(d) else float(H)
        cw = min(max(cw, 0.35 * H), 1.6 * H)
    else:
        cw = float(H)

    pieces = []
    for c in comps:
        pieces += _split_wide(lab, c, anchors, cw)
    pieces.sort(key=lambda c: c["x0"] + c["x1"])

    xs     = [(c["x0"] + c["x1"]) / 2.0 for c in pieces]
    skip   = [0.0 if ch.isspace() else 2.0 for ch in text]
    assign = _assign_components(xs, anchors, skip, cw)

    boxes = [None] * n
    for c, i in zip(pieces, assign):
        b = boxes[i]
        if b is None:
            boxes[i] = [c["x0"], c["y0"], c["x1"], c["y1"]]
        else:
            b[0], b[1] = min(b[0], c["x0"]), min(b[1], c["y0"])
            b[2], b[3] = max(b[2], c["x1"]), max(b[3], c["y1"])

    pad = max(1, int(round(0.04 * H)))
    for i, b in enumerate(boxes):
        if b is not None:
            out[i] = (max(0, b[0] - pad), max(0, b[1] - pad),
                      min(W, b[2] + pad), min(H, b[3] + pad))
    return out


def line_char_regions(img_rgb, text, poly, word_items=None, word_boxes=None):
    """
    Per-character regions for one recognised text line.
    Returns a list (one entry per char of `text`) of 4-point polygons in ORIGINAL
    image coordinates, or None for a character without ink.
    """
    n = len(text)
    quad_raw = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    if len(quad_raw) == 4:
        quad = _order_quad(quad_raw)
    else:
        quad = _order_quad(cv2.boxPoints(cv2.minAreaRect(quad_raw)))

    w = max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3]))
    h = max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
    if w < 4 or h < 4:
        return [None] * n

    vertical = h >= 1.5 * w and n >= 2 and all(is_cjk(c) for c in text)
    text_h = w if vertical else h
    s = max(1.0, 40.0 / text_h)              # upscale tiny lines for a cleaner binarisation
    W, H = max(int(round(w * s)), 2), max(int(round(h * s)), 2)

    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(quad, dst).astype(np.float64)
    strip = cv2.warpPerspective(img_rgb, M, (W, H), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)
    if vertical:                             # top->bottom text becomes left->right
        strip = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE)
        R = np.array([[0, 1, 0], [-1, 0, W - 1], [0, 0, 1]], dtype=np.float64)
        M = R @ M
    Minv = np.linalg.inv(M)

    anchors = None if vertical else _paddle_anchors(text, word_items, word_boxes, poly)
    boxes = segment_line(strip, text, anchors)

    result = []
    for b in boxes:
        if b is None:
            result.append(None)
            continue
        corners = np.float32([[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]])
        pts = cv2.perspectiveTransform(corners, Minv)[0]
        result.append([(float(x), float(y)) for x, y in pts])
    return result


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


class OCRWorker(QThread):
    """
    Runs PaddleOCR on an image (RGB ndarray) and splits every recognised line into
    characters. Emits a list of CharRegion (reading order is given by .row / .xc).
    """
    finished = pyqtSignal(list)   # list of CharRegion
    error = pyqtSignal(str)

    def __init__(self, reader, image_rgb, parent=None):
        super().__init__(parent)
        self.reader = reader
        self.image  = image_rgb

    @staticmethod
    def _group_rows(lines):
        """
        lines: list of (text, x_min, y_min, x_max, y_max, ...).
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

    def _predict(self, bgr):
        """predict() with character-level positions; falls back to the plain call."""
        with _OCR_LOCK:
            try:
                return self.reader.predict(bgr, return_word_box=True)
            except TypeError:                       # PaddleOCR without return_word_box
                return self.reader.predict(bgr)
            except Exception:                       # e.g. word-box post-processing failed
                _write_log("[return_word_box] fallback to plain predict\n"
                           + traceback.format_exc())
                return self.reader.predict(bgr)

    def run(self):
        try:
            img_arr = self.image
            img_pil = Image.fromarray(img_arr)
            img_h, img_w = img_arr.shape[:2]

            # Paddle treats ndarray input as BGR (cv2 convention)
            results = self._predict(cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR))
            if not results:
                self.finished.emit([])
                return

            res = results[0]
            rec_texts = res.get("rec_texts", [])
            rec_polys = res.get("rec_polys", [])
            rec_boxes = res.get("rec_boxes", [])
            text_word = res.get("text_word", None)           # only with return_word_box
            word_regs = res.get("text_word_region", None)

            # Text lines found by the detector
            lines = []
            for i, text in enumerate(rec_texts):
                if not text.strip():
                    continue
                if i < len(rec_polys):
                    poly = np.asarray(rec_polys[i], dtype=np.float32).reshape(-1, 2)
                elif i < len(rec_boxes):
                    x1, y1, x2, y2 = [float(v) for v in rec_boxes[i]]
                    poly = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                else:
                    continue
                lines.append((text,
                              int(poly[:, 0].min()), int(poly[:, 1].min()),
                              int(poly[:, 0].max()), int(poly[:, 1].max()),
                              i, poly))

            # Group lines into visual rows (as on the photo), top -> bottom
            rows = self._group_rows(lines)

            regions = []
            for row_idx, row in enumerate(rows):
                for text, x_min, y_min, x_max, y_max, i, poly in row:
                    w_items = text_word[i] if text_word is not None and i < len(text_word) else None
                    w_boxes = word_regs[i] if word_regs is not None and i < len(word_regs) else None

                    polys = line_char_regions(img_arr, text, poly, w_items, w_boxes)
                    for ch, p in zip(text, polys):
                        if p is None or not is_wanted_char(ch):
                            continue
                        xs = [q[0] for q in p]
                        ys = [q[1] for q in p]
                        box = (max(0, int(min(xs))), max(0, int(min(ys))),
                               min(img_w, int(max(xs)) + 1), min(img_h, int(max(ys)) + 1))
                        if box[2] <= box[0] or box[3] <= box[1]:
                            continue
                        regions.append(CharRegion(ch, p, row_idx, img_pil.crop(box)))

            self.finished.emit(regions)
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
#  IMAGE WIDGET WITH HOVER-HIGHLIGHT OF IDENTICAL CHARACTERS
# ─────────────────────────────────────────────

class HoverImageLabel(QLabel):
    """
    Shows an image scaled to fit. Once character regions are set, hovering a
    character highlights every region with the same character (exact ink outline,
    no grid). `hovered(str)` is emitted with the character under the cursor
    ("" = none) so a sibling widget can mirror it through `set_highlight`.
    """
    hovered = pyqtSignal(str)

    _COLOR_ALL   = QColor(255, 214, 0)     # all identical characters
    _COLOR_HOVER = QColor(255, 109, 0)     # the one under the cursor

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setMouseTracking(True)
        self._pix = None
        self._scaled = None
        self._scaled_size = None
        self._regions = []
        self._polys = []         # QPolygonF per region (image coords)
        self._by_char = {}       # char -> [region indexes]
        self._hl_char = ""
        self._hover_idx = -1

    # ---- content ----

    def set_image(self, qimg: QImage):
        self._pix = QPixmap.fromImage(qimg)
        self._scaled = None
        self._reset_regions()
        self.setText("")
        self.update()

    def clear_image(self):
        self._pix = None
        self._scaled = None
        self._reset_regions()
        self.update()

    def _reset_regions(self):
        self._regions, self._polys, self._by_char = [], [], {}
        self._hl_char, self._hover_idx = "", -1
        self.setToolTip("")

    def set_regions(self, regions):
        self._reset_regions()
        self._regions = list(regions)
        for i, r in enumerate(self._regions):
            self._polys.append(QPolygonF([QPointF(x, y) for x, y in r.poly]))
            self._by_char.setdefault(r.ch, []).append(i)
        self.update()

    def set_highlight(self, ch: str):
        """Highlight all regions of `ch` ("" = clear). Does not emit `hovered`."""
        ch = ch or ""
        if ch != self._hl_char or self._hover_idx != -1:
            self._hl_char, self._hover_idx = ch, -1
            self.update()

    # ---- geometry ----

    def _geometry(self):
        """(x offset, y offset, width, height) of the drawn image inside the widget."""
        area = self.rect().adjusted(6, 6, -6, -6)
        pw, ph = self._pix.width(), self._pix.height()
        s = min(area.width() / pw, area.height() / ph)
        w, h = max(1, int(pw * s)), max(1, int(ph * s))
        return area.x() + (area.width() - w) // 2, area.y() + (area.height() - h) // 2, w, h

    def _hit(self, pos):
        if self._pix is None or not self._regions:
            return -1
        ox, oy, w, h = self._geometry()
        sx, sy = w / self._pix.width(), h / self._pix.height()
        px, py = (pos.x() - ox) / sx, (pos.y() - oy) / sy
        tol = 4.0 / sx                                  # ~4 screen px of slack for tiny glyphs
        pt = QPointF(px, py)
        best, best_score = -1, float("inf")
        for i, r in enumerate(self._regions):
            x0, y0, x1, y1 = r.bbox
            if not (x0 - tol <= px <= x1 + tol and y0 - tol <= py <= y1 + tol):
                continue
            inside = self._polys[i].containsPoint(pt, Qt.FillRule.OddEvenFill)
            d = (px - (x0 + x1) / 2) ** 2 + (py - (y0 + y1) / 2) ** 2
            score = d if inside else d + 1e12            # prefer a real hit over a near miss
            if score < best_score:
                best, best_score = i, score
        return best

    # ---- events ----

    def mouseMoveEvent(self, ev):
        idx = self._hit(ev.position())
        if idx != self._hover_idx:
            self._hover_idx = idx
            ch = self._regions[idx].ch if idx >= 0 else ""
            self._hl_char = ch
            self.setToolTip(f"{ch}  ×{len(self._by_char[ch])}" if ch else "")
            self.hovered.emit(ch)
            self.update()
        super().mouseMoveEvent(ev)

    def leaveEvent(self, ev):
        if self._hover_idx != -1 or self._hl_char:
            self._hover_idx, self._hl_char = -1, ""
            self.setToolTip("")
            self.hovered.emit("")
            self.update()
        super().leaveEvent(ev)

    def paintEvent(self, ev):
        super().paintEvent(ev)              # frame / placeholder text
        if self._pix is None:
            return
        ox, oy, w, h = self._geometry()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self._scaled is None or self._scaled_size != (w, h):
            self._scaled = self._pix.scaled(
                w, h, Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            self._scaled_size = (w, h)
        p.drawPixmap(ox, oy, self._scaled)

        if self._hl_char:
            p.translate(ox, oy)
            p.scale(w / self._pix.width(), h / self._pix.height())
            for i in self._by_char.get(self._hl_char, ()):
                hov   = (i == self._hover_idx)
                color = self._COLOR_HOVER if hov else self._COLOR_ALL
                fill  = QColor(color)
                fill.setAlpha(130 if hov else 90)
                pen = QPen(color, 2)
                pen.setCosmetic(True)           # constant 2 px regardless of zoom
                p.setPen(pen)
                p.setBrush(fill)
                p.drawPolygon(self._polys[i])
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
        self._workers = []          # background OCR/segmentation threads still running
        self._text_token = 0        # guards against stale results when a new image is loaded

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

    def _keep_worker(self, worker):
        """Hold a reference to a running QThread (several can run at once)."""
        self._workers = [w for w in self._workers if w.isRunning()]
        self._workers.append(worker)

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

        self._text_img_lbl = HoverImageLabel("Загрузите изображение текста")
        self._text_img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._text_img_lbl.setMinimumHeight(180)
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

        try:
            arr = load_image_rgb(path)
        except Exception:
            self._text_status.setText("❌ Не удалось открыть изображение")
            return

        self._text_img_lbl.set_image(rgb_to_qimage(arr))
        self._text_status.setText("PaddleOCR сегментирует символы")
        self._text_status.setStyleSheet("color: #ffd740; font-size: 13px;")

        # Clear old buttons
        self._clear_chars()

        self._text_token += 1
        worker = OCRWorker(self._ocr_reader, arr)
        worker.finished.connect(
            lambda regions, t=self._text_token: self._on_text_ocr_done(regions, t))
        worker.error.connect(lambda e: self._text_status.setText(f"❌ {e}"))
        self._keep_worker(worker)
        worker.start()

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

    def _on_text_ocr_done(self, characters, token=None):
        """characters: list of CharRegion"""
        if token is not None and token != self._text_token:
            return          # a newer image was loaded meanwhile

        self._text_img_lbl.set_regions(characters)      # enables hover-highlighting

        if not characters:
            self._text_status.setText("Текст не найден")
            return

        # Rows top -> bottom, characters left -> right inside a row
        characters.sort(key=lambda c: (c.row, c.xc))

        # Original row indices may have gaps (rows without CJK chars) — compact them
        row_map = {r: i for i, r in enumerate(sorted({c.row for c in characters}))}

        next_col = {}
        max_col  = 0
        for reg in characters:
            ch, xc, yc, crop, row = reg.ch, reg.xc, reg.yc, reg.crop, reg.row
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

        n_buttons = sum(1 for c in characters if not is_punct(c.ch))
        self._text_status.setText(
            f"Найдено символов: {n_buttons} (строк: {len(row_map)}) — "
            f"наведите курсор на символ на изображении"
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
        self._hw_seg_lbls = []
        self._hw_tokens   = [0, 0]

        # Left: two image slots + controls
        left_c = self._card()
        left_l = QVBoxLayout()

        slots_l = QHBoxLayout()
        for idx in range(2):
            col = QVBoxLayout()

            title = QLabel(f"Изображение {idx + 1}")
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.setStyleSheet("font-weight: bold; padding: 0;")

            preview = HoverImageLabel(self._HW_PLACEHOLDER)
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setMinimumSize(250, 200)
            preview.setSizePolicy(QSizePolicy.Policy.Expanding,
                                  QSizePolicy.Policy.Expanding)
            preview.setStyleSheet(
                "border: 2px dashed #3d5afe; border-radius: 12px; "
                "color: #888; padding: 4px;"
            )

            name = QLabel("")
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name.setStyleSheet("color: #aaa; font-size: 12px; padding: 0;")

            seg = QLabel("")
            seg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            seg.setStyleSheet("color: #888; font-size: 12px; padding: 0;")

            btn = QPushButton(f"Выбрать изображение {idx + 1}")
            btn.clicked.connect(lambda _, i=idx: self._hw_pick_image(i))

            col.addWidget(title)
            col.addWidget(preview, 1)
            col.addWidget(name)
            col.addWidget(seg)
            col.addWidget(btn)
            slots_l.addLayout(col, 1)

            self._hw_previews.append(preview)
            self._hw_names.append(name)
            self._hw_seg_lbls.append(seg)

        # Hovering a character on one image highlights it on both images
        self._hw_previews[0].hovered.connect(self._hw_previews[1].set_highlight)
        self._hw_previews[1].hovered.connect(self._hw_previews[0].set_highlight)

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

        left_l.addLayout(slots_l, 1)
        left_l.addWidget(clr_btn)
        left_l.addWidget(cmp_btn)
        left_l.addWidget(self._hw_status)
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

        try:
            arr = load_image_rgb(path)
        except Exception:
            self._hw_status.setText("❌ Не удалось открыть изображение")
            self._hw_status.setStyleSheet("color: #ff5252; font-size: 13px;")
            return

        other = self._hw_paths[1 - idx]
        if other and os.path.abspath(other) == os.path.abspath(path):
            self._hw_status.setText("Выберите два разных изображения")
            self._hw_status.setStyleSheet("color: #ffd740; font-size: 13px;")
            return

        self._hw_paths[idx] = path
        self._hw_previews[idx].set_image(rgb_to_qimage(arr))
        self._hw_start_segmentation(idx, arr)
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

    def _hw_clear(self):
        self._hw_paths = [None, None]
        for preview, name, seg in zip(self._hw_previews, self._hw_names, self._hw_seg_lbls):
            preview.clear_image()
            preview.setText(self._HW_PLACEHOLDER)
            name.setText("")
            name.setToolTip("")
            seg.setText("")
        for i in range(2):
            self._hw_tokens[i] += 1         # drop results of any running segmentation
        self._hw_reset_result()
        self._hw_status.setText("")

    def _hw_start_segmentation(self, idx: int, arr):
        """OCR + per-character segmentation of one slot (for hover-highlighting)."""
        self._hw_tokens[idx] += 1
        token = self._hw_tokens[idx]
        self._hw_seg_lbls[idx].setText("Сегментация символов…")

        worker = OCRWorker(self._ocr_reader, arr)
        worker.finished.connect(
            lambda regions, i=idx, t=token: self._on_hw_segmented(i, t, regions))
        worker.error.connect(
            lambda e, i=idx, t=token: self._on_hw_seg_error(i, t, e))
        self._keep_worker(worker)
        worker.start()

    def _on_hw_segmented(self, idx: int, token: int, regions):
        if token != self._hw_tokens[idx]:
            return
        self._hw_previews[idx].set_regions(regions)
        if regions:
            self._hw_seg_lbls[idx].setText(
                f"Символов: {len(regions)} — наведите курсор на символ")
        else:
            self._hw_seg_lbls[idx].setText("Символы не найдены")

    def _on_hw_seg_error(self, idx: int, token: int, msg: str):
        if token == self._hw_tokens[idx]:
            self._hw_seg_lbls[idx].setText(msg)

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