"""
Shared by the training script and the app: model definition + preprocessing
for the PaddlePaddle handwriting-style (writer) embedding network.
"""
import numpy as np
import cv2
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.vision.models import resnet50

IMG = 112         # higher resolution preserves stroke detail
EMB = 512         # larger writer-style embedding


def preprocess(gray: np.ndarray) -> np.ndarray:
    """uint8 grayscale (dark ink on light paper) -> float32 [3, IMG, IMG], normalised."""
    h, w = gray.shape
    s = max(h, w)
    pad = np.full((s, s), 255, np.uint8)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = gray
    pad = cv2.resize(pad, (IMG, IMG), interpolation=cv2.INTER_AREA)
    x = (255 - pad).astype(np.float32) / 255.0          # ink = high values
    x = (x - 0.1) / 0.25
    return np.repeat(x[None], 3, axis=0)


class WriterNet(nn.Layer):
    """ResNet-50 backbone -> 512-d L2-normalised writer-style embedding."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        # num_classes=0 removes the classifier; ResNet-50 pooled feature width is 2048.
        self.backbone = resnet50(pretrained=pretrained, num_classes=0)
        self.embed = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, EMB),
            nn.BatchNorm1D(EMB),
            nn.ReLU(),
            nn.Dropout(p=0.15),
            nn.Linear(EMB, EMB),
            nn.BatchNorm1D(EMB),
        )

    def forward(self, x):
        return F.normalize(self.embed(self.backbone(x)), axis=1)


@paddle.no_grad()
def embed_images(model: WriterNet, grays) -> np.ndarray:
    """List of uint8 grayscale images -> [N, EMB] numpy array."""
    # Paddle's static/dynamic mode is per-thread. The app calls this from a QThread, where
    # (after PaddleOCR has been initialised) the mode can be static -> "must be Value" error.
    paddle.disable_static()
    model.eval()
    x = paddle.to_tensor(np.stack([preprocess(g) for g in grays]))
    return model(x).numpy()


# ───────────────────────────────────────────────────────────────
#  Image-level embedding: many characters of ONE photo -> one vector
# ───────────────────────────────────────────────────────────────

def clean_char(gray: np.ndarray):
    """
    Make a character crop from a PHOTO look like a CASIA sample: white background,
    ink only, tight bounding box. Returns None if the crop has no usable ink.
    """
    if gray is None or gray.ndim != 2 or min(gray.shape) < 8:
        return None
    g = gray.astype(np.uint8)
    thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = g <= thr          # OpenCV's Otsu returns the highest value of the dark class
    if ink.sum() < 15 or ink.mean() > 0.6:      # empty, or mostly "ink" -> dirty/inverted crop
        return None
    ys, xs = np.where(ink)
    y0, y1 = max(0, ys.min() - 2), ys.max() + 3
    x0, x1 = max(0, xs.min() - 2), xs.max() + 3
    out = np.where(ink, g, 255).astype(np.uint8)
    return out[y0:y1, x0:x1]


def pool_embeddings(embs: np.ndarray, mu=None) -> np.ndarray:
    """[N, EMB] character embeddings -> one L2-normalised writer vector for the whole image.
    mu (mean embedding over many writers) is subtracted first, which removes the component
    shared by everybody and makes cosine similarities between images much more discriminative."""
    e = np.asarray(embs, dtype=np.float32)
    if mu is not None:
        e = e - mu
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
    v = e.mean(axis=0)
    return v / (np.linalg.norm(v) + 1e-8)


def image_embedding(model: "WriterNet", crops, mu=None) -> np.ndarray:
    """List of cleaned uint8 character crops (dark ink on white) -> one vector."""
    embs = np.concatenate([embed_images(model, crops[i:i + 128])
                           for i in range(0, len(crops), 128)])
    return pool_embeddings(embs, mu)