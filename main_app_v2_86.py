"""
Chinese Character Recognition App
==================================
Models used:
  - PaddleOCR 3.7 / PP-OCRv6 (ch) — detection + recognition for printed & handwritten Chinese
  - pypinyin                      — pinyin / tone lookup (offline)
  - PaddlePaddle ResNet-50 writer embedding (writer_net.py, trained with train_writer_embedding.py)
                                  — deep feature extraction for handwriting comparison (256-d)

Install dependencies:
    pip install "paddlepaddle>=3.7" "paddleocr>=3.7" pypinyin pillow numpy opencv-python PyQt6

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
import html
import traceback
import threading
import tempfile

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
    QListWidgetItem, QToolTip, QTextBrowser, QMessageBox, QCheckBox,
)
from PyQt6.QtGui import (QPixmap, QFont, QImage, QColor, QPainter, QPolygonF, QPen,
                         QTextCursor, QTextDocument, QTextLayout)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, pyqtSlot, QObject, QMutex, QPoint, QPointF, QRect, QSize, QEvent, QUrl, QTimer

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
BTN_FONT_RATIO = 0.80   # font size (px) as a fraction of the button size; ~0.8 = glyph almost fills the button
PUNCT_W  = 18          # width of a punctuation sign between buttons (at BTN_SIZE)

# Dynamic button sizing: if the recognised text has this many rows or fewer,
# the buttons are scaled to exactly fill the area below the image (and follow
# window resizing). With more rows the fixed BTN_SIZE + scrolling is used.
BTN_DYN_MAX_ROWS = 10
BTN_DYN_MIN      = 18   # never shrink buttons below this (px) – scroll instead
BTN_DYN_MAX      = 120  # never grow buttons above this (px)

# One font stack for the whole UI (buttons, info panel, tooltips, ...).
# Latin / Cyrillic come from the first family that has them; Chinese glyphs always
# come from the first CJK family that is installed, so a character looks identical
# everywhere. Edit this list to change the look of the entire app.
UI_FONT_FAMILIES = ["Segoe UI", "Microsoft YaHei", "PingFang SC",
                    "Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Micro Hei"]


def ui_font(point_size=None) -> QFont:
    f = QFont(UI_FONT_FAMILIES[0])
    f.setFamilies(UI_FONT_FAMILIES)
    if point_size:
        f.setPointSize(point_size)
    return f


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

def is_cjk(ch: str) -> bool:
    """True for CJK unified and compatibility ideographs across Unicode blocks."""
    name = unicodedata.name(ch, "")
    return ("CJK UNIFIED IDEOGRAPH" in name
            or "CJK COMPATIBILITY IDEOGRAPH" in name)


def is_punct(ch: str) -> bool:
    """Punctuation (ASCII and CJK / fullwidth): . , ! ? 。 ， 、 「」 …"""
    return unicodedata.category(ch).startswith('P') or ch in "～"


def is_wanted_char(ch: str) -> bool:
    """Keep every OCR character except whitespace and non-display control/unassigned code points.

    This deliberately does NOT restrict output to Chinese, digits, or punctuation:
    Latin, Cyrillic, Japanese, Korean, emoji, mathematical symbols, etc. are retained.
    """
    if not ch or ch.isspace():
        return False
    category = unicodedata.category(ch)
    return category not in ("Cc", "Cs", "Cn")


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
    name = unicodedata.name(ch, "")
    if name.startswith("CJK UNIFIED IDEOGRAPH"):
        return "(definition will be added later)"
    return name or "(unknown)"


_OCR_LOCK = threading.Lock()   # the Paddle predictor is not thread-safe

# ── Top-N alternatives for every recognised character ──────────────────────────
# PaddleOCR keeps only the best character per position and throws the rest of the
# probabilities away. install_topk_hook() wraps the CTC decoder of the recognition
# model so that, while _TOPK_CAPTURE["buf"] is a list, every decoded text line is
# stored there together with the N best candidates of each of its characters.
TOPK = 5
_TOPK_CAPTURE = {"buf": None}


def _line_topk(decoder, probs):
    """
    probs: [T, C] class probabilities of one text line (T time steps).
    Returns one entry per decoded character: [(char, probability), ...] (best first),
    taken at the time step where that character was most confident.
    """
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] == 0:
        return []
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-2):      # logits -> softmax
        e = np.exp(probs - probs.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
    idx   = probs.argmax(axis=1)
    chars = decoder.character
    out, t, T = [], 0, len(idx)
    while t < T:
        s0 = t
        while t + 1 < T and idx[t + 1] == idx[s0]:      # a run of the same class (CTC)
            t += 1
        e0 = t
        t += 1
        if idx[s0] == 0:                                # CTC blank
            continue
        tm = s0 + int(probs[s0:e0 + 1, idx[s0]].argmax())
        alts = []
        for k in np.argsort(-probs[tm]):
            if k == 0 or k >= len(chars) or chars[k] == " ":
                continue
            alts.append((chars[k], float(probs[tm, k])))
            if len(alts) == TOPK:
                break
        out.append(alts)
    return out


def install_topk_hook() -> bool:
    """Wrap PaddleX's CTCLabelDecode once. Returns False if that is not possible
    (then the app simply works without alternatives)."""
    try:
        from paddlex.inference.models.text_recognition.processors import CTCLabelDecode
    except Exception:
        _write_log("[top-k] CTCLabelDecode not found, alternatives disabled\n"
                   + traceback.format_exc())
        return False
    if getattr(CTCLabelDecode, "_topk_patched", False):
        return True
    orig = CTCLabelDecode.__call__

    def wrapped(self, pred, *args, **kwargs):
        out = orig(self, pred, *args, **kwargs)
        buf = _TOPK_CAPTURE["buf"]
        if buf is not None:
            try:
                preds = np.asarray(pred[0])
                for b, t in enumerate(out[0]):
                    txt = t[0] if isinstance(t, tuple) else t
                    per = _line_topk(self, preds[b])
                    buf.append((txt, per if len(per) == len(txt) else None))
            except Exception:
                _write_log("[top-k] capture failed\n" + traceback.format_exc())
        return out

    CTCLabelDecode.__call__ = wrapped
    CTCLabelDecode._topk_patched = True
    return True


def _align_topk(rec_texts, captured):
    """
    Match the final rec_texts to the captured lines BY TEXT.
    (PaddleX sorts the cropped lines by aspect ratio before recognising them, so the
    capture order differs from the order of rec_texts, and lines under the score
    threshold are dropped. Identical texts are handed out in capture order.)
    -> list parallel to rec_texts: per-char top-N, or None.
    """
    pool = {}
    for txt, per in captured:
        pool.setdefault(txt, []).append(per)
    out = []
    for t in rec_texts:
        q = pool.get(t)
        out.append(q.pop(0) if q else None)
    return out


def unicode_label(ch: str) -> str:
    """Return a Unicode code point label for one character."""
    return " ".join(f"U+{ord(c):04X}" for c in ch)


def format_alts(alts) -> str:
    """Text block for the info panels: top-N candidates, Unicode and probabilities."""
    if not alts:
        return ""
    rows = [
        f"  {i}.  {c} ({unicode_label(c)})    {p * 100:.1f}%"
        for i, (c, p) in enumerate(alts[:5], 1)
    ]
    return "Варианты распознавания:\n" + "\n".join(rows)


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
    __slots__ = ("ch", "poly", "row", "bbox", "xc", "yc", "crop", "alts")

    def __init__(self, ch, poly, row=0, crop=None, alts=None):
        self.alts = alts                      # [(char, prob), ...] top-N candidates or None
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
    """Returns (label image, kept components, ids of tiny components).
    Tiny components (a dot or a hair-line stroke) are not used for the assignment itself,
    but may be re-attached to a character box that turned out too small."""
    H = bw.shape[0]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    min_area = max(4, int(0.0016 * H * H))
    comps, small = [], []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if a < min_area:
            small.append(i)
            continue
        # slivers of the neighbouring lines, cut off by the edge of the line box
        if (y == 0 or y + h >= H) and h < 0.3 * H:
            continue
        comps.append({"id": i, "x0": x, "y0": y, "x1": x + w, "y1": y + h})
    return lab, comps, small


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


# ── Проверка размера рамки символа ─────────────────────────────────────────
# После назначения компонентов символам размер каждой рамки сравнивается с типичным
# размером иероглифа в этой строке. Рамка, которая слишком большая (в неё попал
# соседний символ) или слишком маленькая (только часть иероглифа), исправляется:
#   A. граничные куски ink переходят к соседу, если от этого размеры становятся лучше;
#   B. слишком широкая рамка режется по "долине" между символами, лишнее отдаётся соседям;
#   C. слишком маленькая рамка добирает мелкие штрихи/точки рядом, не залезая на соседей.

_HI_W   = 1.45   # рамка шире HI_W * (типичная ширина) -> в неё попало больше одного символа
_LO_W   = 0.50   # рамка уже LO_W * (типичная ширина)  -> это обломок символа
_LO_H   = 0.40   # рамка ниже LO_H * (типичная высота) (и не широкая) -> обломок символа


def _gbox(group):
    """Union box of a list of pieces (None if empty)."""
    if not group:
        return None
    return [min(p["x0"] for p in group), min(p["y0"] for p in group),
            max(p["x1"] for p in group), max(p["y1"] for p in group)]


def _union_box(a, b):
    if a is None:
        return list(b)
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _mask_bbox(mask: np.ndarray, x_off: int):
    """Tight box of the True pixels of `mask` (x shifted by x_off), None if (almost) empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return None
    return [x_off + int(xs.min()), int(ys.min()), x_off + int(xs.max()) + 1, int(ys.max()) + 1]


def _char_limits(boxes, text, cw, H):
    """Typical glyph size on this line: (width, height), from the median of CJK boxes."""
    ws = [b[2] - b[0] for b, ch in zip(boxes, text) if b is not None and is_cjk(ch)]
    hs = [b[3] - b[1] for b, ch in zip(boxes, text) if b is not None and is_cjk(ch)]
    ref_w = float(np.median(ws)) if ws else 0.9 * cw
    ref_h = float(np.median(hs)) if hs else 0.9 * H
    return min(max(ref_w, 0.6 * cw), 1.0 * cw), min(max(ref_h, 0.3 * H), float(H))


def _box_penalty(ch, box, anchor, ref_w, ref_h, cw):
    """0 = box looks like one character; grows with how wrong the size / position is."""
    if not is_cjk(ch):
        return 0.0                              # digits / punctuation: not validated
    if box is None:
        return 1.5                              # a CJK char without any ink
    w, h = box[2] - box[0], box[3] - box[1]
    p = 0.0
    if w > _HI_W * ref_w:
        p += w / (_HI_W * ref_w) - 1.0
    if w < _LO_W * ref_w:
        p += _LO_W * ref_w / max(w, 1) - 1.0
    if h < _LO_H * ref_h and w < 0.8 * ref_w:
        p += 0.5 * (_LO_H * ref_h / max(h, 1) - 1.0)
    off = abs((box[0] + box[2]) / 2.0 - anchor) / cw
    return p + 0.5 * max(0.0, off - 0.4)


def _move_boundary_pieces(groups, text, anchors, ref_w, ref_h, cw):
    """A: move the first / last ink piece between two neighbouring CJK chars while that helps."""
    n = len(groups)

    def pen(i, g):
        return _box_penalty(text[i], _gbox(g), anchors[i], ref_w, ref_h, cw)

    for _ in range(4 * n + 4):
        best, best_gain = None, 1e-6
        for i in range(n - 1):
            j = i + 1
            if not (is_cjk(text[i]) and is_cjk(text[j])):
                continue
            gi, gj = groups[i], groups[j]
            base = pen(i, gi) + pen(j, gj)
            if gi:                                         # last piece of i  -> j
                ni, nj = gi[:-1], [gi[-1]] + gj
                gain = base - pen(i, ni) - pen(j, nj)
                if gain > best_gain:
                    best, best_gain = (i, j, ni, nj), gain
            if gj:                                         # first piece of j -> i
                ni, nj = gi + [gj[0]], gj[1:]
                gain = base - pen(i, ni) - pen(j, nj)
                if gain > best_gain:
                    best, best_gain = (i, j, ni, nj), gain
        if best is None:
            break
        i, j, groups[i], groups[j] = best


def _cut_oversized(boxes, ids, text, anchors, ref_w, lab, cw):
    """B: a CJK box that is too wide (touching glyphs) is cut at the ink valleys around its anchor;
    what is cut off goes to the neighbouring characters (or is dropped)."""
    n = len(boxes)
    hi = _HI_W * ref_w

    def give(j, leftover, src):
        if not (0 <= j < n) or leftover is None:
            return
        lw, lh = leftover[2] - leftover[0], leftover[3] - leftover[1]
        if boxes[j] is None:
            if lw >= 0.15 * ref_w or lh >= 0.15 * ref_w:
                boxes[j], ids[j] = leftover, set(ids[src])
        elif is_cjk(text[j]):
            u = _union_box(boxes[j], leftover)
            if u[2] - u[0] <= hi:                          # otherwise it is somebody else's ink
                boxes[j], ids[j] = u, ids[j] | ids[src]

    for _ in range(3):
        changed = False
        for i in range(n):
            b = boxes[i]
            if b is None or not is_cjk(text[i]):
                continue
            # too wide, or (a bit wide and) it covers the centre of a neighbouring CJK char
            covers = ((i + 1 < n and is_cjk(text[i + 1]) and b[2] > anchors[i + 1] + 0.05 * cw) or
                      (i > 0 and is_cjk(text[i - 1]) and b[0] < anchors[i - 1] - 0.05 * cw))
            if not (b[2] - b[0] > hi or (b[2] - b[0] > 1.1 * ref_w and covers)):
                continue
            X0, X1 = b[0], b[2]
            sub = np.isin(lab[:, X0:X1], list(ids[i]))
            prof = np.convolve(sub.sum(axis=0).astype(float), np.ones(3) / 3.0, mode="same")
            pmax = max(float(prof.max()), 1.0)

            L = min(max(anchors[i] - ref_w / 2.0, X0), X1 - ref_w)     # wanted window of ONE char
            R = L + ref_w

            def valley(t):
                lo = int(max(t - 0.3 * ref_w, X0 + 1)) - X0
                hi_ = int(min(t + 0.3 * ref_w, X1 - 1)) - X0
                if hi_ <= lo:
                    return int(t) - X0
                xs = np.arange(lo, hi_ + 1)
                return int(xs[np.argmin(prof[xs] / pmax + 0.25 * np.abs(xs + X0 - t) / ref_w)])

            cl = valley(L) if L > X0 + 0.15 * ref_w else 0
            cr = valley(R) if R < X1 - 0.15 * ref_w else sub.shape[1]
            if cr - cl < 4:
                continue
            core  = _mask_bbox(sub[:, cl:cr], X0 + cl)
            left  = _mask_bbox(sub[:, :cl], X0) if cl > 0 else None
            right = _mask_bbox(sub[:, cr:], X0 + cr) if cr < sub.shape[1] else None
            if core is None:
                continue
            src_ids = set(ids[i])
            boxes[i] = core
            ids[i] = src_ids
            ids_src = ids[i]
            give(i - 1, left, i)
            give(i + 1, right, i)
            changed = True
        if not changed:
            break


def _grow_small(boxes, ids, text, ref_w, lab, bw, small_ids, W, H):
    """C: a too small CJK box re-attaches the tiny strokes / dots next to it (never entering a neighbour)."""
    n = len(boxes)
    reclaim = np.zeros(int(lab.max()) + 1, dtype=bool)
    reclaim[list(small_ids)] = True
    ink = bw > 0
    m = int(round(0.3 * ref_w))
    for i in range(n):
        b = boxes[i]
        if b is None or not is_cjk(text[i]):
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        if w >= _LO_W * ref_w:
            continue
        x0, x1 = max(0, b[0] - m), min(W, b[2] + m)
        y0, y1 = max(0, b[1] - m), min(H, b[3] + m)
        if i > 0 and boxes[i - 1] is not None:
            x0 = max(x0, min(boxes[i - 1][2], b[0]))
        if i + 1 < n and boxes[i + 1] is not None:
            x1 = min(x1, max(boxes[i + 1][0], b[2]))
        part = ink[y0:y1, x0:x1] & (reclaim[lab[y0:y1, x0:x1]] | np.isin(lab[y0:y1, x0:x1], list(ids[i])))
        ys, xs = np.nonzero(part)
        if len(xs) == 0:
            continue
        new = _union_box(b, [x0 + int(xs.min()), y0 + int(ys.min()),
                             x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1])
        if new[2] - new[0] <= 1.0 * ref_w:
            boxes[i] = new


def _validate_boxes(groups, text, anchors, cw, lab, bw, small_ids, W, H):
    """Check every character box against the typical glyph size of the line and repair it."""
    n = len(text)
    boxes = [_gbox(g) for g in groups]
    if sum(1 for b, ch in zip(boxes, text) if b is not None and is_cjk(ch)) == 0:
        return boxes
    ref_w, ref_h = _char_limits(boxes, text, cw, H)

    _move_boundary_pieces(groups, text, anchors, ref_w, ref_h, cw)
    boxes = [_gbox(g) for g in groups]
    ids = [{p["id"] for p in g} for g in groups]

    _cut_oversized(boxes, ids, text, anchors, ref_w, lab, cw)
    _grow_small(boxes, ids, text, ref_w, lab, bw, small_ids, W, H)
    return boxes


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

    bw = _binarize(strip)
    lab, comps, small_ids = _line_components(bw)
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

    groups = [[] for _ in range(n)]
    for c, i in zip(pieces, assign):
        groups[i].append(c)

    # Проверка размера рамок: слишком большие / слишком маленькие исправляются
    boxes = _validate_boxes(groups, text, anchors, cw, lab, bw, small_ids, W, H)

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
    """Loads PaddleOCR and the Paddle writer-embedding model in a background thread."""
    progress = pyqtSignal(str)
    finished = pyqtSignal(object, object)   # ocr_reader, feature_extractor
    error = pyqtSignal(str)

    def run(self):
        try:
            self.progress.emit("Загрузка PaddleOCR (PP-OCRv6)")
            import logging
            logging.getLogger("ppocr").setLevel(logging.ERROR)
            from paddleocr import PaddleOCR
            install_topk_hook()          # top-5 alternatives per character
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

            self.progress.emit("Загрузка Paddle-модели почерка")
            import json
            import paddle
            from writer_net import WriterNet
            here = os.path.dirname(os.path.abspath(__file__))
            w_path = os.path.join(here, "writer_embed.pdparams")
            j_path = os.path.join(here, "writer_embed.json")
            if os.path.exists(w_path):
                net = WriterNet(pretrained=False)
                net.set_state_dict(paddle.load(w_path))
                calib = json.load(open(j_path)) if os.path.exists(j_path) else {}
            else:
                # No trained weights yet: ImageNet-pretrained backbone (rough fallback)
                print("[!] writer_embed.pdparams not found – using untrained fallback", file=sys.stderr)
                net = WriterNet(pretrained=True)
                calib = {}
            net.eval()
            mu = None
            mu_file = (calib.get("image") or {}).get("mu")
            if mu_file and os.path.exists(os.path.join(here, mu_file)):
                mu = np.load(os.path.join(here, mu_file))
            calib["_mu"] = mu

            self.progress.emit("Модели готовы")
            self.finished.emit(reader, (net, calib))

        except Exception as e:
            err = traceback.format_exc()
            short = _report_error("Загрузка моделей", err)
            self.error.emit(short)


def _segment_geometry(item):
    """
    Centre-line geometry of one detected text segment.
    item = (text, x_min, y_min, x_max, y_max, idx, poly).
    Returns (x_left, y_left, x_right, y_right, thickness): the centre line of the
    (possibly tilted) quad from its left edge to its right edge, and the text height.
    """
    x0, y0, x1, y1 = item[1], item[2], item[3], item[4]
    try:
        q = np.asarray(item[6], dtype=np.float32).reshape(-1, 2)
        if len(q) != 4:
            raise ValueError
        tl, tr, br, bl = _order_quad(q)
        left, right = (tl + bl) / 2.0, (tr + br) / 2.0
        t = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
        if right[0] - left[0] < 1 or t < 1:
            raise ValueError
        return float(left[0]), float(left[1]), float(right[0]), float(right[1]), float(t)
    except Exception:
        yc = (y0 + y1) / 2.0
        return float(x0), yc, float(x1), yc, float(max(y1 - y0, 1))


def group_text_rows(lines):
    """
    Groups detected text segments into visual rows (top -> bottom, each row left -> right).

    Segments belong to the same row only if
      1. they do NOT overlap horizontally (two segments above each other are two lines), and
      2. the centre line of the left one, extended to the right one (tilt included),
         passes through the right one (vertical offset < half of the text height).
    Using the centre line instead of the bounding box matters for tilted / wavy handwriting:
    the bounding box of a slanted segment is much taller than the text, which used to glue
    neighbouring lines together.
    """
    if not lines:
        return []

    # Vertical text (columns): keep the old bounding-box grouping
    vert = sum(1 for l in lines if (l[4] - l[2]) >= 1.5 * max(l[3] - l[1], 1))
    if vert * 2 > len(lines):
        return _group_rows_bbox(lines)

    geo = sorted(((l,) + _segment_geometry(l) for l in lines), key=lambda g: g[1])
    rows = []                                   # each row: list of geo tuples, left -> right
    for g in geo:
        _, xl, yl, xr, yr, t = g
        best, best_d = None, float("inf")
        for r in rows:
            last = max(r, key=lambda e: e[3])   # the segment reaching furthest to the right
            _, lxl, lyl, lxr, lyr, lt = last
            tmin, tavg = min(t, lt), (t + lt) / 2.0
            if xl < lxr - 0.5 * tmin:           # overlaps horizontally -> a different line
                continue
            slope = (lyr - lyl) / max(lxr - lxl, 1.0)
            slope = max(-0.06, min(0.06, slope))            # do not trust short segments
            d = abs(yl - (lyr + slope * (xl - lxr)))
            if d < 0.5 * tavg and d < best_d:
                best, best_d = r, d
        if best is None:
            rows.append([g])
        else:
            best.append(g)

    rows.sort(key=lambda r: sum((e[2] + e[4]) / 2.0 for e in r) / len(r))
    return [[e[0] for e in sorted(r, key=lambda e: e[1])] for r in rows]


def _group_rows_bbox(lines):
    """Old grouping by the vertical centre of the bounding boxes (used for vertical text)."""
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
        self._captured = []         # (text, per-char top-N) of every recognised line

    @staticmethod
    def _group_rows(lines):
        """lines: list of (text, x_min, y_min, x_max, y_max, idx, poly) -> rows, see group_text_rows."""
        return group_text_rows(lines)

    def _predict(self, bgr):
        """predict() with character-level positions; falls back to the plain call."""
        with _OCR_LOCK:
            try:
                _TOPK_CAPTURE["buf"] = []
                try:
                    res = self.reader.predict(bgr, return_word_box=True)
                except TypeError:                   # PaddleOCR without return_word_box
                    _TOPK_CAPTURE["buf"] = []
                    res = self.reader.predict(bgr)
                except Exception:                   # e.g. word-box post-processing failed
                    _write_log("[return_word_box] fallback to plain predict\n"
                               + traceback.format_exc())
                    _TOPK_CAPTURE["buf"] = []
                    res = self.reader.predict(bgr)
                self._captured = list(_TOPK_CAPTURE["buf"])
                return res
            finally:
                _TOPK_CAPTURE["buf"] = None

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

            alts_by_line = _align_topk(rec_texts, self._captured)

            # Group lines into visual rows (as on the photo), top -> bottom
            rows = self._group_rows(lines)

            regions = []
            for row_idx, row in enumerate(rows):
                for text, x_min, y_min, x_max, y_max, i, poly in row:
                    w_items = text_word[i] if text_word is not None and i < len(text_word) else None
                    w_boxes = word_regs[i] if word_regs is not None and i < len(word_regs) else None

                    polys = line_char_regions(img_arr, text, poly, w_items, w_boxes)
                    line_alts = alts_by_line[i] if i < len(alts_by_line) else None
                    if line_alts is not None and len(line_alts) != len(text):
                        line_alts = None
                    for k, (ch, p) in enumerate(zip(text, polys)):
                        if p is None or not is_wanted_char(ch):
                            continue
                        xs = [q[0] for q in p]
                        ys = [q[1] for q in p]
                        box = (max(0, int(min(xs))), max(0, int(min(ys))),
                               min(img_w, int(max(xs)) + 1), min(img_h, int(max(ys)) + 1))
                        if box[2] <= box[0] or box[3] <= box[1]:
                            continue
                        regions.append(CharRegion(
                            ch, p, row_idx, img_pil.crop(box),
                            line_alts[k] if line_alts else None))

            self.finished.emit(regions)
        except Exception as e:
            tb = traceback.format_exc()
            short = _report_error("OCR текста", tb)
            self.error.emit(short)


class SingleOCRWorker(QThread):
    """Runs PaddleOCR on a single-character image."""
    finished = pyqtSignal(str, float, list)   # (detected_text, confidence, per-char top-N)
    multiple = pyqtSignal()             # the image holds more than one character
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
                _TOPK_CAPTURE["buf"] = []
                try:
                    results = self.reader.predict(self.image_path)
                    captured = list(_TOPK_CAPTURE["buf"])
                finally:
                    _TOPK_CAPTURE["buf"] = None
            if not results:
                self.finished.emit("", 0.0, [])
                return

            res = results[0]
            rec_texts  = res.get("rec_texts", []) if hasattr(res, "get") else res["rec_texts"]
            rec_scores = res.get("rec_scores", []) if hasattr(res, "get") else res["rec_scores"]

            if not rec_texts:
                self.finished.emit("", 0.0, [])
                return

            # Failsafe: this mode is for ONE character. Count every retained,
            # non-whitespace OCR character (including punctuation and non-CJK scripts).
            n_symbols = sum(1 for t in rec_texts for ch in t if is_wanted_char(ch))
            if n_symbols > 1:
                self.multiple.emit()
                return

            # Берём строку с наибольшей уверенностью
            best_idx = max(range(len(rec_texts)), key=lambda i: rec_scores[i])
            orig_text = rec_texts[best_idx]
            raw_text = orig_text.strip()
            conf     = float(rec_scores[best_idx])

            text = "".join(ch for ch in raw_text if is_wanted_char(ch))
            if not text:
                self.finished.emit("", 0.0, [])
            else:
                # top-N candidates of the characters that are kept in `text`
                line_alts = _align_topk(rec_texts, captured)[best_idx]
                kept = []
                if line_alts is not None and len(line_alts) == len(orig_text):
                    kept = [line_alts[k] for k, ch in enumerate(orig_text)
                            if is_wanted_char(ch)]
                self.finished.emit(text, conf, kept)
        except Exception as e:
            tb = traceback.format_exc()
            short = _report_error("OCR символа", tb)
            self.error.emit(short)


def imread_gray(path: str):
    """cv2.imread cannot open paths with non-ASCII characters (Cyrillic, Chinese...) on
    Windows. Read the bytes with numpy and decode them with OpenCV instead."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


HW_PROB_SOFTENING = 1.0    # Use the fitted calibration curve without flattening it toward 50%.


class HandwritingWorker(QThread):
    """
    Computes pairwise handwriting similarity using Paddle writer-embedding features.
    Also adds stroke-level features from OpenCV for higher accuracy.
    """
    finished = pyqtSignal(float, str) 
    error = pyqtSignal(str)

    MIN_CHARS = 3     # fewer found characters -> fall back to the whole photo

    def __init__(self, feature_extractor, image_paths, regions=None, parent=None):
        super().__init__(parent)
        self.model, self.calib = feature_extractor
        self.image_paths = image_paths
        self.regions = regions or [[], []]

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
        img = imread_gray(path)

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

    def _char_crops(self, idx: int):
        """Cleaned crops (dark ink on white, tight box) of every character found in photo `idx`."""
        from writer_net import clean_char
        crops = []
        for r in (self.regions[idx] if idx < len(self.regions) else []):
            if r.crop is None or is_punct(r.ch):
                continue
            c = clean_char(np.array(r.crop.convert("L")))
            if c is not None:
                crops.append(c)
        return crops

    def _whole_image_features(self, path: str) -> np.ndarray:
        from writer_net import embed_images
        gray = imread_gray(path)
        if gray is None:
            raise ValueError(f"OpenCV не смог прочитать изображение: {path}")
        return embed_images(self.model, [gray])[0]

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    @staticmethod
    def _pixel_identical(path_a: str, path_b: str) -> bool:
        """True when two files decode to exactly the same grayscale pixels."""
        a = imread_gray(path_a)
        b = imread_gray(path_b)
        return (a is not None and b is not None and
                a.shape == b.shape and np.array_equal(a, b))

    def run(self):
        try:
            paths = self.image_paths
            n = len(paths)

            # An exact pixel-for-pixel duplicate is conclusive evidence that the
            # two supplied samples are the same image. Do this before embedding /
            # calibration: a statistical writer model must not downgrade an exact
            # duplicate because its sigmoid calibration is conservative.
            if n == 2 and self._pixel_identical(paths[0], paths[1]):
                detail = (
                    "Изображения: пиксель-в-пиксель идентичны\\n"
                    "Глубокие признаки (Paddle ResNet-18): 1.000\\n"
                    "Признаки штриха (OpenCV):            1.000\\n"
                    "Итоговая схожесть:                  1.000\\n"
                    "Вероятность одного автора:           100.0%\\n"
                    "Примечание: совпадение изображения не является независимой "
                    "проверкой авторства."
                )
                print("[Сравнение почерка]\\n" + detail, file=sys.stderr)
                self.finished.emit(1.0, detail)
                return

            # Extract features for each image. The network was trained on single characters,
            # so the preferred way is: embed every character of the photo and average them.
            from writer_net import image_embedding
            crops = [self._char_crops(i) for i in range(n)]
            n_chars = [len(c) for c in crops]
            img_cal = (self.calib.get("image") or {}).get("by_k")
            use_chars = all(k >= self.MIN_CHARS for k in n_chars) and bool(img_cal)
            if use_chars:
                mu = self.calib.get("_mu")
                deep_feats = [image_embedding(self.model, c, mu) for c in crops]
            else:                       # no characters found / calibration not run yet
                deep_feats = [self._whole_image_features(p) for p in paths]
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
            if use_chars:
                # calibration measured on photos with a similar number of characters
                keys = sorted(int(k) for k in img_cal)
                kk = min(keys, key=lambda x: abs(math.log(x / max(min(n_chars), 1))))
                cal = img_cal[str(kk)]
            else:
                cal = self.calib
            if "slope" in cal and "center" in cal:
                combined = deep_mean
                # Probability curve fitted by calibrate_writer_embedding.py. Real photos are
                # noisier than the clean CASIA scans it was measured on, so the curve is
                # flattened by HW_PROB_SOFTENING (1.0 = trust the measurement completely).
                z = float(np.clip(
                    cal["slope"] * HW_PROB_SOFTENING * (deep_mean - cal["center"]),
                    -60.0, 60.0))
                probability = 1.0 / (1.0 + math.exp(-z))
            elif "thr" in cal:
                combined = deep_mean
                # slope from the measured same-writer / different-writer gap: a narrow gap
                # needs a steeper curve
                gap = cal.get("mean_same", 0.8) - cal.get("mean_diff", 0.4)
                slope = 4.0 / max(gap, 0.03)
                z = float(np.clip(0.3*slope * (deep_mean - cal["thr"]), -60.0, 60.0))
                probability = 1.0 / (1.0 + math.exp(-z))
            else:
                z = float(np.clip(12.0 * (combined - 0.78), -60.0, 60.0))
                probability = 1.0 / (1.0 + math.exp(-z))
            probability = max(0.0, min(1.0, probability))

            detail = (
                f"Глубокие признаки (Paddle ResNet-18): {deep_mean:.3f}\n"
                f"Признаки штриха (OpenCV):            {stroke_mean:.3f}\n"
                f"Итоговая схожесть:                  {combined:.3f}\n"
                f"Символов найдено: {n_chars} ({'по символам' if use_chars else 'целое фото'})\n"
                f"Вероятность одного автора:           {probability * 100:.1f}%"
            )
            print("[Сравнение почерка]\n" + detail, file=sys.stderr)   # details go to the terminal only
            self.finished.emit(probability, detail)

        except Exception as e:
            tb = traceback.format_exc()
            short = _report_error("Сравнение почерка", tb)
            self.error.emit(short)


# ─────────────────────────────────────────────
#  IMAGE WIDGET WITH HOVER-HIGHLIGHT OF IDENTICAL CHARACTERS
# ─────────────────────────────────────────────

class MagnifierView(QLabel):
    """Отдельная панель увеличения участка изображения под курсором."""

    def __init__(self, placeholder="Наведите курсор на изображение", parent=None):
        super().__init__(placeholder, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Фиксированный квадрат: геометрия не зависит от наличия изображения,
        # размеров соседних элементов или состояния лупы.
        self.setFixedSize(240, 240)
        self.setStyleSheet(
            "border: 1px solid #55557a; border-radius: 10px; "
            "background: #1d1d2b; color: #888; padding: 4px;"
        )
        self._source = None
        self._center = None
        self._current_crop = None
        self._zoom = 3.0
        self._base_diameter = 120
        self._min_zoom = 1.0
        self._max_zoom = 12.0
        self._zoom_locked = False
        self.setMouseTracking(True)
        self.setToolTip("Колесо мыши: увеличить / уменьшить")

    def sizeHint(self):
        return QSize(240, 240)

    def minimumSizeHint(self):
        return QSize(240, 240)

    def set_zoom_locked(self, locked):
        self._zoom_locked = bool(locked)

    def change_zoom(self, delta):
        """Меняет масштаб по дельте колеса, независимо от места прокрутки."""
        if self._zoom_locked or not delta:
            return
        steps = delta / 120.0
        self._zoom = max(
            self._min_zoom,
            min(self._max_zoom, self._zoom * (1.2 ** steps))
        )
        if self._source is not None and self._center is not None:
            self.set_view(self._source, self._center)
        self.setToolTip(
            f"Масштаб лупы: {self._zoom:.1f}× | Колесо над фото: изменить"
        )

    def wheelEvent(self, event):
        # Поддерживаем прокрутку и непосредственно над полем лупы.
        self.change_zoom(event.angleDelta().y())
        event.accept()

    def set_view(self, pixmap, point):
        self._source = pixmap
        self._center = point
        if pixmap is None or point is None:
            self._current_crop = None
            self.clear()
            self.setText("Наведите курсор на изображение")
            return
        x = int(round(point.x()))
        y = int(round(point.y()))
        diameter = max(10, int(round(self._base_diameter * 3.0 / self._zoom)))
        half = diameter // 2
        # Всегда формируем квадрат фиксированного размера. У краёв исходника
        # недостающая часть заполняется фоном, а не обрезает квадрат до прямоугольника.
        left, top = x - half, y - half
        crop = QPixmap(diameter, diameter)
        crop.fill(QColor("#1d1d2b"))
        painter = QPainter(crop)
        source_rect = QRect(left, top, diameter, diameter).intersected(pixmap.rect())
        if not source_rect.isEmpty():
            target_rect = QRect(source_rect.x() - left, source_rect.y() - top,
                                source_rect.width(), source_rect.height())
            painter.drawPixmap(target_rect, pixmap, source_rect)
        painter.end()
        self._current_crop = crop
        side = max(1, min(self.width(), self.height()) - 12)
        scaled = crop.scaled(QSize(side, side), Qt.AspectRatioMode.IgnoreAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(scaled)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._source is not None and self._center is not None:
            self.set_view(self._source, self._center)


class FitImageLabel(QLabel):
    """QLabel that always fits the complete image into its visible area."""
    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._original_pixmap = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(220)

    def set_image(self, pixmap):
        self._original_pixmap = QPixmap(pixmap) if pixmap is not None else None
        self._fit_image()

    def clear_image(self, text=""):
        self._original_pixmap = None
        self.clear()
        if text:
            self.setText(text)

    def _fit_image(self):
        pm = self._original_pixmap
        if pm is None or pm.isNull():
            return
        area = self.contentsRect().adjusted(6, 6, -6, -6)
        if area.width() <= 0 or area.height() <= 0:
            return
        fitted = pm.scaled(
            area.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        super().setPixmap(fitted)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_image()


class HoverImageLabel(QLabel):
    """
    Shows an image scaled to fit. Once character regions are set, hovering a
    character highlights every region with the same character (exact ink outline,
    no grid). Punctuation marks are never highlighted. `hovered(str)` is emitted with the character under the cursor
    ("" = none) so a sibling widget can mirror it through `set_highlight`.
    """
    hovered = pyqtSignal(str)
    region_clicked = pyqtSignal(object)    # CharRegion under the cursor, on left click
    region_hovered = pyqtSignal(object)    # CharRegion under the cursor (None = none)
    image_hovered = pyqtSignal(object)     # QPointF in original image coordinates; None on leave
    wheel_scrolled = pyqtSignal(int)       # delta колеса мыши над исходным изображением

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
        # Знаки препинания не подсвечиваются и не реагируют на курсор
        self._regions = [r for r in regions if not is_punct(r.ch)]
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
        # OCR quadrilaterals can be tighter than the visible ink (especially for
        # thin/handwritten strokes). Use a generous screen-space hit margin and
        # prefer points inside the polygon, but still accept points inside its bbox.
        tol = 14.0 / sx
        pt = QPointF(px, py)
        best, best_score = -1, float("inf")
        for i, r in enumerate(self._regions):
            x0, y0, x1, y1 = r.bbox
            if not (x0 - tol <= px <= x1 + tol and y0 - tol <= py <= y1 + tol):
                continue
            inside = self._polys[i].containsPoint(pt, Qt.FillRule.OddEvenFill)
            dx = max(x0 - px, 0.0, px - x1)
            dy = max(y0 - py, 0.0, py - y1)
            # A real polygon hit always wins; otherwise choose the closest bbox.
            score = (0 if inside else 1e6) + dx * dx + dy * dy
            if score < best_score:
                best, best_score = i, score
        return best

    # ---- events ----

    def _image_point(self, pos):
        """Convert widget coordinates to original-image coordinates."""
        if self._pix is None:
            return None
        ox, oy, w, h = self._geometry()
        if w <= 0 or h <= 0 or not (ox <= pos.x() <= ox + w and oy <= pos.y() <= oy + h):
            return None
        return QPointF((pos.x() - ox) * self._pix.width() / w,
                       (pos.y() - oy) * self._pix.height() / h)

    def mouseMoveEvent(self, ev):
        self.image_hovered.emit(self._image_point(ev.position()))
        idx = self._hit(ev.position())
        if idx != self._hover_idx:
            self._hover_idx = idx
            ch = self._regions[idx].ch if idx >= 0 else ""
            self._hl_char = ch
            self.setToolTip(f"{ch}  ×{len(self._by_char[ch])}" if ch else "")
            self.setCursor(Qt.CursorShape.PointingHandCursor if idx >= 0
                           else Qt.CursorShape.ArrowCursor)
            self.hovered.emit(ch)
            self.region_hovered.emit(self._regions[idx] if idx >= 0 else None)
            self.update()
        super().mouseMoveEvent(ev)

    def wheelEvent(self, ev):
        # Масштаб лупы управляется колесом прямо над исходным фото/символом.
        self.wheel_scrolled.emit(ev.angleDelta().y())
        ev.accept()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.LeftButton:
            idx = self._hit(ev.position())
            if idx >= 0:
                self.region_clicked.emit(self._regions[idx])
        super().mousePressEvent(ev)

    def leaveEvent(self, ev):
        if self._hover_idx != -1 or self._hl_char:
            self._hover_idx, self._hl_char = -1, ""
            self.setToolTip("")
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.hovered.emit("")
            self.region_hovered.emit(None)
            self.update()
        self.image_hovered.emit(None)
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
    back_requested = pyqtSignal()      # «На главный экран» pressed

    def __init__(self):
        super().__init__()
        self._screen_geometry_guard = False
        self.setWindowTitle("Chinese Character Recognition")
        self.setMinimumSize(900, 600)
        self.setStyleSheet(self.global_style())

        # ML models (filled after ModelLoader finishes)
        self._ocr_reader        = None
        self._feature_extractor = None

        # Active workers (keep refs to avoid GC)
        self._active_worker = None
        self._workers = []          # background OCR/segmentation threads still running
        self._text_token = 0        # guards against stale results when a new image is loaded

        root = QVBoxLayout()

        # ── Back to the title screen ──
        back_btn = QPushButton("←  На главный экран")
        back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        back_btn.setStyleSheet(
            "QPushButton { background: #2c2c3e; border: 1px solid #3d5afe;"
            " padding: 6px 16px; font-size: 14px; }"
            "QPushButton:hover { background: #3a3a55; }")
        back_btn.clicked.connect(self.back_requested.emit)
        fullscreen_btn = QPushButton("⤢  Выйти из полноэкранного режима")
        fullscreen_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        fullscreen_btn.setStyleSheet(
            "QPushButton { background: #2c2c3e; border: 1px solid #3d5afe;"
            " padding: 6px 16px; font-size: 14px; }"
            "QPushButton:hover { background: #3a3a55; }")
        fullscreen_btn.clicked.connect(self._toggle_fullscreen)
        self._fullscreen_btn = fullscreen_btn
        back_row = QHBoxLayout()
        back_row.addWidget(back_btn)
        back_row.addWidget(fullscreen_btn)
        back_row.addStretch(1)
        root.addLayout(back_row)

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
        self.tabs.addTab(self._build_hw_tab("hw"), "Сравнение почерка(wip)")
        self.tabs.addTab(self._build_hw_tab("author"), "Анализ авторства")
        root.addWidget(self.tabs)

        self.setLayout(root)

        # Start model loading
        self._loader = ModelLoader()
        self._loader.progress.connect(self._on_load_progress)
        self._loader.finished.connect(self._on_models_ready)
        self._loader.error.connect(self._on_load_error)
        self._loader.start()

    def _screen_for_window(self):
        """Return the screen currently containing the largest/central part of the window."""
        frame = self.frameGeometry()
        screen = QApplication.screenAt(frame.center())
        if screen is not None:
            return screen
        handle = self.windowHandle()
        if handle is not None and handle.screen() is not None:
            return handle.screen()
        return QApplication.primaryScreen()

    def _keep_window_inside_screen(self):
        """
        Keep a normal (windowed) app fully inside the current screen's usable area.
        Maximized/fullscreen windows are left to the window manager so their native
        screen-edge behavior is preserved.
        """
        if self._screen_geometry_guard or not self.isVisible():
            return
        if self.isFullScreen() or self.isMaximized() or self.isMinimized():
            return

        screen = self._screen_for_window()
        if screen is None:
            return

        area = screen.availableGeometry()
        frame = self.frameGeometry()
        if area.isEmpty() or frame.isEmpty():
            return

        self._screen_geometry_guard = True
        try:
            # If the window is larger than the usable screen area, shrink it first.
            frame_extra_w = max(0, frame.width() - self.width())
            frame_extra_h = max(0, frame.height() - self.height())
            target_client_w = max(1, area.width() - frame_extra_w)
            target_client_h = max(1, area.height() - frame_extra_h)
            if frame.width() > area.width() or frame.height() > area.height():
                # Temporarily lower the minimum size so small displays can contain
                # the whole window instead of hiding the title bar off-screen.
                self.setMinimumSize(1, 1)
                self.resize(min(self.width(), target_client_w),
                            min(self.height(), target_client_h))
                self.setMinimumSize(min(900, target_client_w),
                                    min(600, target_client_h))
                frame = self.frameGeometry()

            # Keep all four edges inside the available screen rectangle.
            min_x = area.left()
            min_y = area.top()
            max_x = area.right() - frame.width() + 1
            max_y = area.bottom() - frame.height() + 1
            new_x = min(max(frame.left(), min_x), max_x)
            new_y = min(max(frame.top(), min_y), max_y)

            dx = new_x - frame.left()
            dy = new_y - frame.top()
            if dx or dy:
                self.move(self.pos() + QPoint(dx, dy))
        finally:
            self._screen_geometry_guard = False

    def showEvent(self, event):
        super().showEvent(event)
        # Run after the window manager has assigned the native frame and screen.
        QTimer.singleShot(0, self._keep_window_inside_screen)

    def moveEvent(self, event):
        super().moveEvent(event)
        self._keep_window_inside_screen()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._keep_window_inside_screen()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            QTimer.singleShot(0, self._keep_window_inside_screen)

    # ──────────────────────────────────────────
    # STYLE
    # ──────────────────────────────────────────

    def _toggle_fullscreen(self):
        """Переключает полноэкранный и обычный режим окна."""
        if self.isFullScreen():
            self.showNormal()
            self._fullscreen_btn.setText("⤢  На весь экран")
        else:
            self.showFullScreen()
            self._fullscreen_btn.setText("⤢  Выйти из полноэкранного режима")

    @staticmethod
    def global_style():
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
        QPushButton[hl="all"]   { background-color: #ffd600; color: #1e1e2f; }
        QPushButton[hl="hover"] { background-color: #ff6d00; color: white; }
        QTextEdit, QListWidget {
            background-color: #252536;
            border: 1px solid #3a3a55;
            border-radius: 10px;
            padding: 6px;
        }
        QScrollArea { border: none; background: transparent; }
        QToolTip {
            background-color: #1e1e2f;
            color: #e0e0e0;
            font-size: 15px;
        }

        /* ── Scroll bars: wide, high-contrast track and handle ── */
        QScrollBar:vertical {
            background: #3a3a58;
            width: 18px;
            margin: 0;
            border-left: 1px solid #55557a;
        }
        QScrollBar:horizontal {
            background: #3a3a58;
            height: 18px;
            margin: 0;
            border-top: 1px solid #55557a;
        }
        QScrollBar::handle:vertical {
            background: #9fa8ff;
            min-height: 48px;
            border-radius: 6px;
            margin: 2px 2px;
        }
        QScrollBar::handle:horizontal {
            background: #9fa8ff;
            min-width: 48px;
            border-radius: 6px;
            margin: 2px 2px;
        }
        QScrollBar::handle:vertical:hover,
        QScrollBar::handle:horizontal:hover   { background: #c5cbff; }
        QScrollBar::handle:vertical:pressed,
        QScrollBar::handle:horizontal:pressed { background: #ffffff; }
        QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; background: none; border: none; }
        QScrollBar::add-page, QScrollBar::sub-page { background: none; }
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

        self._single_img_lbl = FitImageLabel("Загрузите изображение символа")
        self._single_img_lbl.setStyleSheet(
            "border: 2px dashed #3d5afe; border-radius: 12px; color: #888;"
        )

        self._single_status = QLabel("")
        self._single_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._single_status.setWordWrap(True)
        self._single_status.setStyleSheet("color: #ffd740; font-size: 13px;")

        self._single_char_big = QLabel("")
        self._single_char_big.setFont(ui_font(100))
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
        self._single_img_lbl.set_image(px)
        self._single_char_big.setText("")
        self._single_char_info.setText("")
        self._single_status.setText("Распознавание")

        worker = SingleOCRWorker(self._ocr_reader, path)
        worker.finished.connect(self._on_single_ocr_done)
        worker.multiple.connect(self._on_single_multiple)
        worker.error.connect(lambda e: self._single_status.setText(f"❌ {e}"))
        self._active_worker = worker
        worker.start()

    def _on_single_multiple(self):
        self._single_char_big.setText("")
        self._single_char_info.setText("")
        self._single_status.setText("Пожалуйста, загрузите изображение одного символа")
        self._single_status.setStyleSheet("color: #ffd740; font-size: 13px;")

    def _on_single_ocr_done(self, text: str, conf: float, alts=None):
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
        meanings = [f"  {ch} ({unicode_label(ch)})  →  {char_meaning(ch)}" for ch in text]
        meaning_block = "\n".join(meanings)

        # top-N candidates of the main symbol (first non-punctuation character)
        main_alts = None
        for ch, a in zip(text, alts or []):
            if not is_punct(ch):
                main_alts = a
                break
        alts_block = format_alts(main_alts)

        info_text = (
            f"Распознанный текст: {''.join(f'{c} ({unicode_label(c)})' for c in text)}\n"
            f"Пиньинь:  {py_str}\n"
            f"Уверенность модели: {conf * 100:.1f}%\n\n"
            f"Значения:\n{meaning_block}"
            + (f"\n\n{alts_block}" if alts_block else "")
        )
        main_char = next((ch for ch in text if is_cjk(ch)), text[0])
        self._single_info_text = info_text
        self._single_info_char = main_char
        self._single_char_info.setHtml(
            "<pre style='white-space:pre-wrap; font-family:inherit;'>"
            + html.escape(info_text)
            + "</pre>"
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

        self._text_magnifier_enabled = False
        self._text_magnifier_toggle = QCheckBox("Режим лупы")
        self._text_magnifier_toggle.toggled.connect(self._toggle_text_magnifier)

        self._text_img_lbl = HoverImageLabel("Загрузите изображение текста")
        self._char_buttons = {}          # id(CharRegion) -> QPushButton below the image
        self._buttons_by_char = {}       # char -> [QPushButton, ...]
        self._hl_btns = {}               # QPushButton -> "all" | "hover" (currently highlighted)
        self._text_img_lbl.region_clicked.connect(self._on_region_clicked)
        self._text_img_lbl.region_hovered.connect(self._on_region_hovered)
        self._text_img_lbl.image_hovered.connect(self._on_text_image_hovered)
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
        self._chars_area.installEventFilter(self)     # real-time button resizing

        # State for dynamic button sizing
        self._char_widgets = []      # [(widget, is_punct)]
        self._row_stats    = {}      # row -> [n_items, width_in_button_units]
        self._dyn_mode     = False
        self._cur_btn_size = None

        left_l.addWidget(btn)
        left_l.addWidget(self._text_magnifier_toggle)
        left_l.addWidget(self._text_img_lbl, 3)
        left_l.addWidget(self._text_status)
        left_l.addWidget(self._chars_area, 2)

        # Info panel
        info_card = self._card()
        info_l    = QVBoxLayout()

        self._sel_char_lbl = QLabel("—")
        self._sel_char_lbl.setFont(ui_font(72))
        self._sel_char_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._sel_char_lbl.setMinimumHeight(0)

        self._char_info_te = QTextEdit()
        self._char_info_te.setReadOnly(True)
        self._char_info_te.setPlaceholderText("Нажмите на символ, чтобы увидеть информацию")

        self._text_magnifier = MagnifierView()
        self._text_magnifier.hide()
        self._text_magnifier_pinned = False
        self._text_hover_point = None
        self._text_img_lbl.wheel_scrolled.connect(
            lambda delta: self._text_magnifier.change_zoom(delta)
            if not self._text_magnifier_pinned else None
        )
        mag_row = QHBoxLayout()
        mag_row.addStretch(1)
        mag_row.addWidget(self._text_magnifier, 1)
        mag_row.addStretch(1)
        mag_controls = QHBoxLayout()
        self._text_mag_clear_btn = QPushButton("Очистить")
        self._text_mag_clear_btn.clicked.connect(self._clear_text_magnifier_pin)
        self._text_mag_analyze_btn = QPushButton("Анализ")
        self._text_mag_analyze_btn.clicked.connect(lambda: self._analyze_magnifier(self._text_magnifier))
        mag_controls.addStretch(1)
        mag_controls.addWidget(self._text_mag_clear_btn)
        mag_controls.addWidget(self._text_mag_analyze_btn)
        mag_controls.addStretch(1)
        self._text_mag_clear_btn.hide()
        self._text_mag_analyze_btn.hide()

        # Thumbnail of the cropped character
        self._crop_lbl = QLabel()
        self._crop_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._crop_lbl.setFixedHeight(0)

        info_l.addLayout(mag_row, 2)
        info_l.addLayout(mag_controls)
        info_l.addWidget(self._crop_lbl)
        #info_l.addWidget(self._sel_char_lbl)
        info_l.addWidget(self._char_info_te)
        info_card.setLayout(info_l)

        outer.addLayout(left_l, 2)
        outer.addWidget(info_card, 1)
        tab.setLayout(outer)
        return tab

    def _toggle_text_magnifier(self, enabled):
        self._text_magnifier_enabled = bool(enabled)
        self._text_magnifier.setVisible(self._text_magnifier_enabled)
        if not enabled:
            self._text_magnifier_pinned = False
            self._text_magnifier.set_zoom_locked(False)
            self._text_magnifier.set_view(None, None)
            self._text_mag_clear_btn.hide()
            self._text_mag_analyze_btn.hide()

    def _on_text_image_hovered(self, point):
        self._text_hover_point = point
        if self._text_magnifier_enabled and not self._text_magnifier_pinned:
            self._text_magnifier.set_view(self._text_img_lbl._pix, point)

    def _clear_text_magnifier_pin(self):
        self._text_magnifier_pinned = False
        self._text_magnifier.set_zoom_locked(False)
        self._text_mag_clear_btn.hide()
        self._text_mag_analyze_btn.hide()
        if self._text_magnifier_enabled and self._text_hover_point is not None:
            self._text_magnifier.set_view(self._text_img_lbl._pix, self._text_hover_point)
        else:
            self._text_magnifier.set_view(None, None)

    def _pin_text_magnifier(self, region):
        if not self._text_magnifier_enabled or self._text_magnifier_pinned:
            return
        self._text_magnifier_pinned = True
        self._text_magnifier.set_zoom_locked(True)
        self._text_magnifier.set_view(self._text_img_lbl._pix, QPointF(region.xc, region.yc))
        self._text_mag_clear_btn.show()
        self._text_mag_analyze_btn.show()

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

        self._clear_text_magnifier_pin()
        self._text_hover_point = None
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

    # ── Dynamic sizing of the character buttons ──

    def _register_char_widget(self, w, is_punct: bool, row: int):
        self._char_widgets.append((w, is_punct))
        st = self._row_stats.setdefault(row, [0, 0.0])
        st[0] += 1
        st[1] += (PUNCT_W / BTN_SIZE) if is_punct else 1.0

    def _calc_btn_size(self) -> int:
        """Button size (px) so that all rows fit into the area below the image."""
        if not self._dyn_mode or not self._row_stats:
            return BTN_SIZE
        vp  = self._chars_area.maximumViewportSize()    # size without scroll bars
        lay = self._chars_layout
        m   = lay.contentsMargins()
        sp  = max(lay.spacing(), 0)
        rows = len(self._row_stats)
        # +1 gap: the trailing stretch row / column also gets a spacing
        avail_h = vp.height() - m.top() - m.bottom() - sp * rows - 2
        size = avail_h / rows
        for n_items, units in self._row_stats.values():
            avail_w = vp.width() - m.left() - m.right() - sp * n_items - 2
            size = min(size, avail_w / units)
        return int(max(BTN_DYN_MIN, min(BTN_DYN_MAX, size)))

    def _get_message_glyph_font(self):
        """Return the exact QFont face used to paint the selected glyph in the info text."""
        base_font = self._char_info_te.font()
        ch = getattr(self, "_char_info_char", "")
        if not ch:
            return base_font

        # Use the QTextDocument's own shaped glyph run.  In particular, keep
        # the QFont produced by QRawFont.toFont(): rebuilding a QFont from only
        # the family name can silently select a different CJK face/style.
        try:
            doc = self._char_info_te.document()
            doc.documentLayout().documentSize()  # ensure layout has been done
            block = doc.begin()
            block_text = block.text()
            pos = block_text.find(ch)
            if pos >= 0 and block.layout() is not None:
                runs = block.layout().glyphRuns(pos, len(ch))
                for run in runs:
                    raw_font = run.rawFont()
                    if raw_font.isValid() and raw_font.supportsCharacter(ord(ch)):
                        return raw_font.toFont()
                # Some Qt backends report supportsCharacter inconsistently;
                # the run for this exact text range is still the best source.
                if runs and runs[0].rawFont().isValid():
                    return runs[0].rawFont().toFont()
        except Exception:
            pass

        # Fallback: shape the same character with the text widget's font.
        try:
            layout = QTextLayout(ch, base_font)
            layout.beginLayout()
            line = layout.createLine()
            line.setLineWidth(10000)
            layout.endLayout()
            runs = layout.glyphRuns()
            for run in runs:
                raw_font = run.rawFont()
                if raw_font.isValid() and raw_font.supportsCharacter(ord(ch)):
                    return raw_font.toFont()
            if runs and runs[0].rawFont().isValid():
                return runs[0].rawFont().toFont()
        except Exception:
            pass
        return base_font

    def _apply_char_sizes(self):
        if not self._char_widgets:
            return

        # Update the family on every call: a newly selected character can use
        # a different Qt fallback font even when the button size has not changed.
        font = self._get_message_glyph_font()
        for w, _is_punct in self._char_widgets:
            w.setFont(font)

        size = self._calc_btn_size()
        self._cur_btn_size = size
        # NB: the global stylesheet sets `QWidget { font-size: 15px }`, which overrides
        # setFont() sizes – so the size has to be set via the widget's own stylesheet.
        fpx = max(8, round(size * BTN_FONT_RATIO))
        punct_w = max(6, round(size * PUNCT_W / BTN_SIZE))
        # QSS has higher priority than QWidget.setFont(); set the family here too
        # so the button is painted with the same concrete fallback as the info text.
        font_family = font.family().replace("\\", "\\\\").replace("'", "\\'")
        font_weight = int(font.weight())
        font_italic = "italic" if font.italic() else "normal"
        font_css = f"font-family: '{font_family}'; " if font_family else ""
        font_css += f"font-weight: {font_weight}; font-style: {font_italic}; "
        for w, is_punct in self._char_widgets:
            if is_punct:
                w.setFixedSize(punct_w, size)
                w.setStyleSheet(
                    "QLabel { background: transparent; color: #e0e0e0; padding: 0; "
                    f"{font_css}font-size: {fpx}px; }}")
            else:
                w.setFixedSize(size, size)
                w.setStyleSheet(f"QPushButton {{ padding: 0; {font_css}font-size: {fpx}px; }}")

    def eventFilter(self, obj, ev):
        if obj is self._chars_area and ev.type() == QEvent.Type.Resize and self._dyn_mode:
            self._apply_char_sizes()
        return super().eventFilter(obj, ev)

    def _on_region_clicked(self, region):
        """Clicking a recognised glyph shows the same details as its button."""
        if self._text_magnifier_enabled:
            self._pin_text_magnifier(region)
            return

        btn = self._char_buttons.get(id(region))
        if btn is not None:
            self._chars_area.ensureWidgetVisible(btn)

        # Always route through the button's own callback when available, so
        # image clicks and button clicks have exactly the same behaviour.
        try:
            if btn is not None:
                btn.click()
            elif region.crop is not None:
                self._show_char_info(region.ch, region.crop, region.alts)
            else:
                self._text_status.setText(
                    f"Для символа «{region.ch}» не удалось получить фрагмент изображения"
                )
        except Exception as exc:
            self._text_status.setText(f"Не удалось показать информацию о символе: {exc}")

    def _center_button(self, btn):
        """Snap both scroll bars so that `btn` sits in the middle of the buttons field."""
        area = self._chars_area
        vp = area.viewport()
        hbar, vbar = area.horizontalScrollBar(), area.verticalScrollBar()
        cx = btn.x() + btn.width() // 2        # btn lives in self._chars_widget
        cy = btn.y() + btn.height() // 2
        hbar.setValue(cx - vp.width() // 2)    # QScrollBar clamps to its range
        vbar.setValue(cy - vp.height() // 2)

    def _on_region_hovered(self, region):
        """Hover on a character in the image = highlight its button and the buttons of the same char."""
        new = {}
        if region is not None:
            for b in self._buttons_by_char.get(region.ch, ()):
                new[b] = "all"
            hb = self._char_buttons.get(id(region))
            if hb is not None:
                new[hb] = "hover"
                if not self._dyn_mode:          # >10 rows: scroll bars are in use
                    self._center_button(hb)
        old = self._hl_btns
        for b in set(old) | set(new):
            if old.get(b, "") != new.get(b, ""):
                b.setProperty("hl", new.get(b, ""))
                b.style().unpolish(b)
                b.style().polish(b)
                b.update()
        self._hl_btns = new

    def _clear_chars(self):
        self._char_widgets = []
        self._row_stats = {}
        self._dyn_mode = False
        self._cur_btn_size = None
        self._char_buttons = {}
        self._buttons_by_char = {}
        self._hl_btns = {}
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
                lbl.setFont(ui_font(BTN_FONT))
                lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                lbl.setStyleSheet(
                    "background: transparent; color: #e0e0e0; padding: 0;"
                )
                self._chars_layout.addWidget(lbl, r, col)
                self._register_char_widget(lbl, True, r)
            else:
                btn = QPushButton(ch)
                btn.setFixedSize(BTN_SIZE, BTN_SIZE)
                btn.setFont(ui_font(BTN_FONT))
                btn.setStyleSheet("padding: 0;")
                btn.clicked.connect(
                    lambda _, c=ch, cr=crop, a=reg.alts: self._show_char_info(c, cr, a)
                )
                self._chars_layout.addWidget(btn, r, col)
                self._register_char_widget(btn, False, r)
                self._char_buttons[id(reg)] = btn
                self._buttons_by_char.setdefault(ch, []).append(btn)

        # Stretch after the last row / column keeps the buttons packed top-left
        self._chars_layout.setColumnStretch(max_col + 1, 1)
        self._chars_layout.setRowStretch(len(row_map), 1)

        # ≤ BTN_DYN_MAX_ROWS rows -> buttons fill the free space; otherwise fixed size
        self._dyn_mode = len(row_map) <= BTN_DYN_MAX_ROWS
        self._cur_btn_size = None
        self._apply_char_sizes()

        n_buttons = sum(1 for c in characters if not is_punct(c.ch))
        self._text_status.setText(
            f"Найдено символов: {n_buttons} (строк: {len(row_map)}) — "
            f"наведите курсор на символ на изображении"
        )
        self._text_status.setStyleSheet("color: #69f0ae; font-size: 13px;")

    def _show_char_info(self, ch: str, crop: Image.Image, alts=None):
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

        alts_block = format_alts(alts)
        info_text = (
            f"Символ:   {ch} ({unicode_label(ch)})\n"
            f"Пиньинь:  {py_str}\n"
            f"Значение: {meaning}"
            + (f"\n\n{alts_block}" if alts_block else "")
        )
        self._char_info_text = info_text
        self._char_info_char = ch
        # Keep the original, proven text rendering: QTextDocument inherits the
        # application's shared UI font stack. Do not force a separate font on
        # this text; the buttons read the concrete glyph face from this layout.
        self._char_info_te.setHtml(
            "<pre style='white-space:pre-wrap; font-family:inherit;'>"
            + html.escape(info_text)
            + "</pre>"
        )

        # Apply the same concrete glyph font used by the information text to
        # all character buttons.
        self._cur_btn_size = None
        self._apply_char_sizes()

    # ──────────────────────────────────────────
    # TAB 3 — HANDWRITING COMPARISON
    # ──────────────────────────────────────────

    _HW_PLACEHOLDER = "Изображение не выбрано"

    def _build_hw_tab(self, key="hw"):
        """Build an independent handwriting-comparison workspace (key=hw/author)."""
        tab = QWidget()
        outer = QHBoxLayout()
        def a(name): return f"_{key}_{name}"

        setattr(self, a("paths"), [None, None])
        setattr(self, a("previews"), [])
        setattr(self, a("names"), [])
        setattr(self, a("seg_lbls"), [])
        setattr(self, a("tokens"), [0, 0])
        setattr(self, a("regions"), [[], []])
        setattr(self, a("seg_done"), [False, False])
        setattr(self, a("magnifier_enabled"), False)
        setattr(self, a("pinned"), [False, False])
        setattr(self, a("hover_points"), [None, None])
        setattr(self, a("hover_index"), None)

        toggle = QCheckBox("Режим лупы")
        toggle.toggled.connect(lambda enabled, k=key: self._toggle_hw_magnifier(enabled, k))
        setattr(self, a("magnifier_toggle"), toggle)

        left_c = self._card()
        left_l = QVBoxLayout()
        slots_l = QHBoxLayout()
        previews, names, seg_lbls = [], [], []
        for idx in range(2):
            col = QVBoxLayout()
            title = QLabel(f"Изображение {idx + 1}")
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            title.setStyleSheet("font-weight: bold; padding: 0;")
            preview = HoverImageLabel(self._HW_PLACEHOLDER)
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setMinimumSize(250, 200)
            preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            preview.setStyleSheet("border: 2px dashed #3d5afe; border-radius: 12px; color: #888; padding: 4px;")
            name = QLabel("")
            name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            name.setStyleSheet("color: #aaa; font-size: 12px; padding: 0;")
            seg = QLabel("")
            seg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            seg.setStyleSheet("color: #888; font-size: 12px; padding: 0;")
            btn = QPushButton(f"Выбрать изображение {idx + 1}")
            btn.clicked.connect(lambda _, i=idx, k=key: self._hw_pick_image(i, k))
            col.addWidget(title)
            col.addWidget(preview, 1)
            col.addWidget(name)
            col.addWidget(seg)
            col.addWidget(btn)
            slots_l.addLayout(col, 1)
            previews.append(preview)
            names.append(name)
            seg_lbls.append(seg)

        setattr(self, a("previews"), previews)
        setattr(self, a("names"), names)
        setattr(self, a("seg_lbls"), seg_lbls)
        for i, preview in enumerate(previews):
            preview.image_hovered.connect(lambda point, idx=i, k=key: self._on_hw_image_hovered(idx, point, k))
            preview.region_clicked.connect(lambda region, idx=i, k=key: self._on_hw_region_clicked(idx, region, k))
        previews[0].hovered.connect(previews[1].set_highlight)
        previews[1].hovered.connect(previews[0].set_highlight)

        clr_btn = QPushButton("Очистить")
        clr_btn.clicked.connect(lambda _, k=key: self._hw_clear(k))
        clr_btn.setStyleSheet("QPushButton { background: #c62828; } QPushButton:hover { background: #e53935; }")
        cmp_btn = QPushButton("Сравнить почерк")
        cmp_btn.clicked.connect(lambda _, k=key: self._hw_compare(k))
        status = QLabel("")
        status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        status.setWordWrap(True)
        status.setStyleSheet("color: #ffd740; font-size: 13px;")
        setattr(self, a("status"), status)
        left_l.addLayout(slots_l, 1)
        left_l.addWidget(toggle)
        left_l.addWidget(clr_btn)
        left_l.addWidget(cmp_btn)
        left_l.addWidget(status)
        left_c.setLayout(left_l)

        right_c = self._card()
        right_l = QVBoxLayout()
        mag_row = QHBoxLayout()
        mags, clear_btns, analyze_btns = [], [], []
        for idx in range(2):
            col = QVBoxLayout()
            mag = MagnifierView()
            mag.hide()
            for preview in previews:
                preview.wheel_scrolled.connect(
                    lambda delta, i=idx, k=key: (
                        getattr(self, f"_{k}_magnifiers")[i].change_zoom(delta)
                        if not getattr(self, f"_{k}_pinned")[i] else None
                    )
                )
            clear_btn = QPushButton("Очистить")
            clear_btn.clicked.connect(lambda _, i=idx, k=key: self._clear_hw_magnifier(i, k))
            analyze_btn = QPushButton("Анализ")
            analyze_btn.clicked.connect(lambda _, i=idx, k=key: self._analyze_hw_magnifier(i, k))
            clear_btn.hide()
            analyze_btn.hide()
            col.addWidget(mag, 1)
            col.addWidget(clear_btn)
            col.addWidget(analyze_btn)
            mag_row.addLayout(col, 1)
            mags.append(mag)
            clear_btns.append(clear_btn)
            analyze_btns.append(analyze_btn)
        setattr(self, a("magnifiers"), mags)
        setattr(self, a("mag_clear_btns"), clear_btns)
        setattr(self, a("mag_analyze_btns"), analyze_btns)
        center_row = QHBoxLayout()
        center_row.addStretch(1)
        center_row.addLayout(mag_row, 5)
        center_row.addStretch(1)

        prob = QProgressBar()
        prob.setRange(0, 100)
        prob.setValue(0)
        prob.setFixedHeight(26)
        prob.setFormat("%v%")
        setattr(self, a("prob_bar"), prob)
        caption = QLabel("Вероятность одного автора*")
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footnote = QLabel("* Машинное сравнение почерка носит справочный характер и не является экспертным заключением.")
        footnote.setWordWrap(True)
        footnote.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footnote.setStyleSheet("color: #aaaaaa; font-size: 12px;")
        right_l.addLayout(center_row, 2)
        right_l.addStretch(1)
        right_l.addWidget(caption)
        right_l.addSpacing(6)
        right_l.addWidget(prob)
        right_l.addStretch(1)
        right_l.addWidget(footnote)
        right_c.setLayout(right_l)
        outer.addWidget(left_c, 3)
        outer.addWidget(right_c, 2)
        tab.setLayout(outer)
        return tab

    def _toggle_hw_magnifier(self, enabled, key="hw"):
        setattr(self, f"_{key}_magnifier_enabled", bool(enabled))
        for i, mag in enumerate(getattr(self, f"_{key}_magnifiers")):
            mag.setVisible(bool(enabled))
            if not enabled:
                self._clear_hw_magnifier(i, key)

    def _on_hw_image_hovered(self, idx, point, key="hw"):
        points = getattr(self, f"_{key}_hover_points")
        points[idx] = point
        setattr(self, f"_{key}_hover_index", idx if point is not None else None)
        if getattr(self, f"_{key}_magnifier_enabled"):
            pinned = getattr(self, f"_{key}_pinned")
            free = next((i for i, value in enumerate(pinned) if not value), None)
            if free is not None:
                getattr(self, f"_{key}_magnifiers")[free].set_view(
                    getattr(self, f"_{key}_previews")[idx]._pix, point)

    def _on_hw_region_clicked(self, image_idx, region, key="hw"):
        if not getattr(self, f"_{key}_magnifier_enabled"):
            return
        pinned = getattr(self, f"_{key}_pinned")
        slot = next((i for i, value in enumerate(pinned) if not value), None)
        if slot is None:
            return
        pinned[slot] = True
        mag = getattr(self, f"_{key}_magnifiers")[slot]
        mag.set_zoom_locked(True)
        mag.set_view(getattr(self, f"_{key}_previews")[image_idx]._pix, QPointF(region.xc, region.yc))
        getattr(self, f"_{key}_mag_clear_btns")[slot].show()
        getattr(self, f"_{key}_mag_analyze_btns")[slot].show()

    def _clear_hw_magnifier(self, slot, key="hw"):
        pinned = getattr(self, f"_{key}_pinned")
        pinned[slot] = False
        getattr(self, f"_{key}_magnifiers")[slot].set_zoom_locked(False)
        getattr(self, f"_{key}_mag_clear_btns")[slot].hide()
        getattr(self, f"_{key}_mag_analyze_btns")[slot].hide()
        mag = getattr(self, f"_{key}_magnifiers")[slot]
        idx = getattr(self, f"_{key}_hover_index")
        points = getattr(self, f"_{key}_hover_points")
        previews = getattr(self, f"_{key}_previews")
        if idx is not None and points[idx] is not None and previews[idx]._pix is not None:
            mag.set_view(previews[idx]._pix, points[idx])
        else:
            mag.set_view(None, None)

    def _hw_reset_result(self, key="hw"):
        getattr(self, f"_{key}_prob_bar").setValue(0)

    def _hw_pick_image(self, idx: int, key="hw"):
        paths = getattr(self, f"_{key}_paths")
        path, _ = QFileDialog.getOpenFileName(self, f"Выберите изображение {idx + 1}", "", "Изображения (*.png *.jpg *.jpeg *.bmp *.webp)")
        if not path:
            return
        try:
            arr = load_image_rgb(path)
        except Exception:
            getattr(self, f"_{key}_status").setText("❌ Не удалось открыть изображение")
            return
        other = paths[1 - idx]
        if other and os.path.abspath(other) == os.path.abspath(path):
            getattr(self, f"_{key}_status").setText("Выберите два разных изображения")
            return
        paths[idx] = path
        self._clear_hw_magnifier(0, key)
        self._clear_hw_magnifier(1, key)
        getattr(self, f"_{key}_previews")[idx].set_image(rgb_to_qimage(arr))
        self._hw_start_segmentation(idx, arr, key)
        name_lbl = getattr(self, f"_{key}_names")[idx]
        name_lbl.setText(name_lbl.fontMetrics().elidedText(os.path.basename(path), Qt.TextElideMode.ElideMiddle, 300))
        name_lbl.setToolTip(path)
        self._hw_reset_result(key)
        status = getattr(self, f"_{key}_status")
        status.setStyleSheet("color: #ffd740; font-size: 13px;")
        status.setText("Оба изображения выбраны — можно сравнивать" if all(paths) else "Выберите второе изображение")

    def _hw_clear(self, key="hw"):
        setattr(self, f"_{key}_paths", [None, None])
        for preview, name, seg in zip(getattr(self, f"_{key}_previews"), getattr(self, f"_{key}_names"), getattr(self, f"_{key}_seg_lbls")):
            preview.clear_image()
            preview.setText(self._HW_PLACEHOLDER)
            name.setText("")
            name.setToolTip("")
            seg.setText("")
        for i in range(2):
            self._clear_hw_magnifier(i, key)
            getattr(self, f"_{key}_tokens")[i] += 1
            getattr(self, f"_{key}_regions")[i] = []
            getattr(self, f"_{key}_seg_done")[i] = False
        setattr(self, f"_{key}_hover_points", [None, None])
        setattr(self, f"_{key}_hover_index", None)
        self._hw_reset_result(key)
        getattr(self, f"_{key}_status").setText("")

    def _hw_start_segmentation(self, idx: int, arr, key="hw"):
        tokens = getattr(self, f"_{key}_tokens")
        tokens[idx] += 1
        token = tokens[idx]
        getattr(self, f"_{key}_regions")[idx] = []
        getattr(self, f"_{key}_seg_done")[idx] = False
        getattr(self, f"_{key}_seg_lbls")[idx].setText("Сегментация символов…")
        worker = OCRWorker(self._ocr_reader, arr)
        worker.finished.connect(lambda regions, i=idx, t=token, k=key: self._on_hw_segmented(i, t, regions, k))
        worker.error.connect(lambda e, i=idx, t=token, k=key: self._on_hw_seg_error(i, t, e, k))
        self._keep_worker(worker)
        worker.start()

    def _on_hw_segmented(self, idx: int, token: int, regions, key="hw"):
        if token != getattr(self, f"_{key}_tokens")[idx]:
            return
        getattr(self, f"_{key}_previews")[idx].set_regions(regions)
        getattr(self, f"_{key}_regions")[idx] = list(regions)
        getattr(self, f"_{key}_seg_done")[idx] = True
        n = sum(1 for r in regions if not is_punct(r.ch))
        getattr(self, f"_{key}_seg_lbls")[idx].setText(
            f"Символов: {n} — наведите курсор на символ" if n else "Символы не найдены")

    def _on_hw_seg_error(self, idx, token, msg, key="hw"):
        if token == getattr(self, f"_{key}_tokens")[idx]:
            getattr(self, f"_{key}_seg_done")[idx] = True
            getattr(self, f"_{key}_seg_lbls")[idx].setText(msg)

    def _hw_compare(self, key="hw"):
        paths = getattr(self, f"_{key}_paths")
        status = getattr(self, f"_{key}_status")
        if not all(paths):
            status.setText("Нужно выбрать ровно 2 изображения")
            return
        if not all(getattr(self, f"_{key}_seg_done")):
            status.setText("Дождитесь окончания сегментации символов")
            return
        status.setStyleSheet("color: #ffd740; font-size: 13px;")
        status.setText("Анализ почерка")
        worker = HandwritingWorker(self._feature_extractor, list(paths),
                                   [list(r) for r in getattr(self, f"_{key}_regions")])
        worker.finished.connect(lambda prob, detail, k=key: self._on_hw_done(prob, detail, k))
        worker.error.connect(lambda e, k=key: getattr(self, f"_{k}_status").setText(f"❌ {e}"))
        self._active_worker = worker
        worker.start()

    def _on_hw_done(self, prob: float, detail: str, key="hw"):
        getattr(self, f"_{key}_prob_bar").setValue(int(round(prob * 100)))
        status = getattr(self, f"_{key}_status")
        status.setText("Анализ завершён")
        status.setStyleSheet("color: #69f0ae; font-size: 13px;")

    def _analyze_hw_magnifier(self, slot, key="hw"):
        self._analyze_magnifier(getattr(self, f"_{key}_magnifiers")[slot])

    def _analyze_magnifier(self, magnifier):
        crop = getattr(magnifier, "_current_crop", None)
        if crop is None or crop.isNull():
            return
        # _current_crop is the exact square source image rendered in the pinned
        # magnifier (including edge padding), so OCR receives precisely that view.
        fd, path = tempfile.mkstemp(prefix="single_char_crop_", suffix=".png")
        os.close(fd)
        if not crop.save(path, "PNG"):
            return
        self._single_temp_path = path
        self._single_img_lbl.set_image(crop)
        self._single_char_big.setText("")
        self._single_char_info.setText("")
        self._single_status.setText("Распознавание закреплённого фрагмента…")
        self.tabs.setCurrentIndex(0)
        worker = SingleOCRWorker(self._ocr_reader, path)
        worker.finished.connect(self._on_single_ocr_done)
        worker.multiple.connect(self._on_single_multiple)
        worker.error.connect(lambda e: self._single_status.setText(f"❌ {e}"))
        self._active_worker = worker
        worker.start()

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
#  TITLE SCREEN  &  USER GUIDE
# ─────────────────────────────────────────────

APP_TITLE    = "Название приложения"                       # ← placeholder, change here
APP_SUBTITLE = "Распознавание китайских иероглифов"        # ← placeholder, change here

# The guide is loaded from this file (next to the .exe/script, or bundled inside it).
GUIDE_DOCX_NAME = "manual.docx"


class GuideWindow(QWidget):
    """User-guide window: rich text + images, can load a .docx (needs `pip install mammoth`)."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Руководство к использованию")
        self.resize(920, 720)
        self.setStyleSheet(MainWindow.global_style())

        self._tmp = tempfile.mkdtemp(prefix="guide_imgs_")   # images extracted from the docx
        self._img_n = 0
        self._img_orig  = {}                                  # image url -> original QImage
        self._img_base  = {}                                  # resized-image url -> original url

        top = QHBoxLayout()
        self._file_lbl = QLabel(f"Руководство к использованию: {GUIDE_DOCX_NAME}")
        self._file_lbl.setStyleSheet("color: #e0e0e0; font-size: 15px; padding: 4px 2px;")
        top.addWidget(self._file_lbl, 1)

        self._view = QTextBrowser()
        self._view.setOpenExternalLinks(True)
        # Always-on vertical bar keeps the viewport width stable (needed for image fitting)
        self._view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._view.document().setDefaultStyleSheet(
            "body { color: #e0e0e0; font-size: 15px; }"
            "h1, h2, h3 { color: #ffffff; }"
            "a { color: #8c9eff; }"
            "table { border-collapse: collapse; }"
            "td, th { border: 1px solid #55557a; padding: 4px 8px; }"
        )

        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.setInterval(80)
        self._fit_timer.timeout.connect(self._fit_images)

        lay = QVBoxLayout()
        lay.addLayout(top)
        lay.addWidget(self._view, 1)
        self.setLayout(lay)

        for cand in self._guide_candidates():
            if os.path.isfile(cand) and self._load_docx(cand, quiet=True):
                break
        else:
            self._show_placeholder()

    @staticmethod
    def _guide_candidates():
        """Where guide.docx is looked for: next to the .exe / script first (so it can be
        edited without rebuilding), then inside the PyInstaller bundle."""
        dirs = []
        if getattr(sys, "frozen", False):
            dirs.append(os.path.dirname(sys.executable))
            if getattr(sys, "_MEIPASS", None):
                dirs.append(sys._MEIPASS)
        dirs.append(os.path.dirname(os.path.abspath(__file__)))
        return [os.path.join(d, GUIDE_DOCX_NAME) for d in dirs]

    # ── content ──

    def _show_placeholder(self):
        # Sample picture, just to show that images work in this window
        img_path = os.path.join(self._tmp, "placeholder.png")
        pm = QPixmap(640, 200)
        pm.fill(QColor("#2c2c3e"))
        pt = QPainter(pm)
        pt.setPen(QColor("#9fa8ff"))
        pt.setFont(ui_font(20))
        pt.drawText(pm.rect(), Qt.AlignmentFlag.AlignCenter, "Место для изображения")
        pt.end()
        pm.save(img_path, "PNG")

        self._set_html(
            "<h1>Руководство к использованию</h1>"
            "<p>Здесь будет текст руководства. Это временный текст-заглушка.</p>"
            "<h2>Раздел 1</h2>"
            "<p>Описание первого шага. Текст можно <b>выделять</b>, "
            "<i>форматировать</i> и вставлять изображения.</p>"
            f"<p><img src=\"{QUrl.fromLocalFile(img_path).toString()}\"></p>"
            "<h2>Раздел 2</h2>"
            "<ul><li>Пункт один</li><li>Пункт два</li><li>Пункт три</li></ul>"
            f"<p>Чтобы подставить настоящее руководство, положите файл <b>{GUIDE_DOCX_NAME}</b> "
            "рядом с программой.</p>"
        )

    def _set_html(self, html: str):
        self._img_orig = {}
        self._img_base = {}
        self._view.setHtml(html)
        self._view.verticalScrollBar().setValue(0)
        self._fit_images()

    def _load_docx(self, path: str, quiet: bool = False) -> bool:
        try:
            import mammoth
        except ImportError:
            if not quiet:
                QMessageBox.warning(
                    self, "Не хватает библиотеки",
                    "Для загрузки .docx нужна библиотека mammoth:\n\npip install mammoth")
            return False

        def handle_image(image):
            self._img_n += 1
            ext = (image.content_type.split("/")[-1] or "png").replace("jpeg", "jpg")
            fn = os.path.join(self._tmp, f"img{self._img_n}.{ext}")
            with image.open() as src, open(fn, "wb") as dst:
                dst.write(src.read())
            if QImage(fn).isNull():                 # e.g. EMF/WMF – Qt cannot draw those
                return {"alt": image.alt_text or "[изображение не поддерживается]"}
            return {"src": QUrl.fromLocalFile(fn).toString(), "alt": image.alt_text or ""}

        try:
            with open(path, "rb") as f:
                res = mammoth.convert_to_html(
                    f, convert_image=mammoth.images.img_element(handle_image))
        except Exception as e:
            if not quiet:
                QMessageBox.warning(self, "Ошибка", f"Не удалось открыть файл:\n{e}")
            return False

        self._set_html(res.value)
        return True

    # ── fit images to the window width ──

    def _fit_images(self):
        doc = self._view.document()
        avail = int(self._view.viewport().width() - 2 * doc.documentMargin() - 6)
        if avail < 50:
            return
        block = doc.begin()
        while block.isValid():
            it = block.begin()
            while not it.atEnd():
                frag = it.fragment()
                if frag.isValid() and frag.charFormat().isImageFormat():
                    fmt = frag.charFormat().toImageFormat()
                    name = self._img_base.get(fmt.name(), fmt.name())      # original url
                    if name not in self._img_orig:
                        self._img_orig[name] = QImage(QUrl(name).toLocalFile() or name)
                    orig = self._img_orig[name]
                    if not orig.isNull():
                        dpr = self.devicePixelRatioF()
                        w = min(orig.width() / dpr, avail)          # logical px
                        w = int(w)
                        h = round(w * orig.height() / orig.width())
                        new_name = f"{name}?fit={w}x{int(dpr * 100)}"
                        if fmt.name() != new_name:
                            # Qt scales images with a cheap non-smooth filter, which looks
                            # "compressed" – so pre-scale with a smooth filter ourselves,
                            # at real device pixels.
                            pw = round(w * dpr)
                            ph = round(pw * orig.height() / orig.width())
                            if pw < orig.width():
                                img = orig.scaled(
                                    pw, ph, Qt.AspectRatioMode.IgnoreAspectRatio,
                                    Qt.TransformationMode.SmoothTransformation)
                            else:
                                img = orig.copy()
                            img.setDevicePixelRatio(dpr)
                            doc.addResource(QTextDocument.ResourceType.ImageResource,
                                            QUrl(new_name), img)
                            self._img_base[new_name] = name
                            fmt.setName(new_name)
                            fmt.setWidth(w)
                            fmt.setHeight(h)
                            cur = QTextCursor(doc)
                            cur.setPosition(frag.position())
                            cur.setPosition(frag.position() + frag.length(),
                                            QTextCursor.MoveMode.KeepAnchor)
                            cur.setCharFormat(fmt)
                it += 1
            block = block.next()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._fit_timer.start()


class TitleScreen(QWidget):
    """First screen: title + «Начать» / «Руководство к использованию»."""
    start_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(760, 520)
        self.setStyleSheet(MainWindow.global_style())
        self._guide = None

        title = QLabel(APP_TITLE)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(True)
        title.setStyleSheet("font-size: 46px; font-weight: bold; color: #ffffff;")

        sub = QLabel(APP_SUBTITLE)
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet("font-size: 18px; color: #9fa8ff;")

        start_btn = QPushButton("Начать")
        start_btn.setFixedSize(340, 58)
        start_btn.setStyleSheet(
            "QPushButton { font-size: 20px; font-weight: bold; padding: 0; }")
        start_btn.clicked.connect(self.start_requested.emit)

        guide_lbl = QLabel(f"Руководство к использованию: {GUIDE_DOCX_NAME}")
        guide_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        guide_lbl.setWordWrap(True)
        guide_lbl.setStyleSheet("font-size: 16px; color: #aaaaaa;")

        lay = QVBoxLayout()
        lay.addStretch(3)
        lay.addWidget(title)
        lay.addSpacing(8)
        lay.addWidget(sub)
        lay.addStretch(2)
        lay.addWidget(start_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        lay.addSpacing(14)
        lay.addWidget(guide_lbl)
        lay.addStretch(3)
        lay.setContentsMargins(40, 20, 40, 20)
        self.setLayout(lay)

    def _open_guide(self):
        if self._guide is None:
            self._guide = GuideWindow(self)
        self._guide.show()
        self._guide.raise_()
        self._guide.activateWindow()

    def close_guide(self):
        if self._guide is not None:
            self._guide.close()


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(ui_font())
    QToolTip.setFont(ui_font())          # tooltips keep their own font otherwise
    window = MainWindow()            # created now so the models load while the title is shown
    title  = TitleScreen()

    def _start():
        title.close_guide()
        title.hide()
        window.showFullScreen()

    def _back():
        window.hide()
        title.show()

    title.start_requested.connect(_start)
    window.back_requested.connect(_back)
    title.show()
    sys.exit(app.exec())