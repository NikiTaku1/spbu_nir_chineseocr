"""
warmup_models.py
=================
Run this ONCE, with an internet connection, before building the .exe.

It downloads every model file main_app.py needs — the PP-OCRv6 detection,
recognition, and text-line-orientation models, plus the EfficientNet-B0
ImageNet weights — into a local `models/` folder next to this script.

That `models/` folder then gets bundled straight into the .exe by
build_exe.bat, so the person running the finished .exe never needs Python,
never needs internet, and never needs to download anything.

Usage:
    python warmup_models.py

(Re-run it if you ever add a new language or a different model tier to
main_app.py — it only downloads what main_app.py actually asks for.)
"""

import os

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Must be set before paddleocr / torch are imported anywhere in this process.
os.environ["PADDLE_PDX_CACHE_HOME"] = os.path.join(MODELS_DIR, ".paddlex")
os.environ["TORCH_HOME"]            = os.path.join(MODELS_DIR, ".torch")
os.environ["GLOG_minloglevel"]      = "3"

os.makedirs(os.environ["PADDLE_PDX_CACHE_HOME"], exist_ok=True)
os.makedirs(os.environ["TORCH_HOME"], exist_ok=True)


def warm_up_paddleocr():
    print("→ Downloading PP-OCRv6 models (detection + recognition + text-line orientation)...")
    from paddleocr import PaddleOCR
    from PIL import Image

    # These arguments must match what main_app.py's ModelLoader uses, or the
    # exe will end up trying to download a *different* set of models at
    # runtime with no internet available.
    ocr = PaddleOCR(
        text_detection_model_name="PP-OCRv6_small_det",
        text_recognition_model_name="PP-OCRv6_small_rec",
        use_textline_orientation=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        enable_mkldnn=False,
    )

    # Run one throwaway prediction so every lazily-instantiated submodel
    # actually gets constructed (and therefore downloaded) at least once.
    dummy_path = os.path.join(BASE_DIR, "_warmup_dummy.png")
    Image.new("RGB", (64, 64), color="white").save(dummy_path)
    try:
        list(ocr.predict(dummy_path))
    finally:
        if os.path.exists(dummy_path):
            os.remove(dummy_path)

    print("  ...cached under:", os.environ["PADDLE_PDX_CACHE_HOME"])


def warm_up_efficientnet():
    print("→ Downloading EfficientNet-B0 (ImageNet) weights...")
    import torchvision.models as models

    models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    print("  ...cached under:", os.environ["TORCH_HOME"])


if __name__ == "__main__":
    warm_up_paddleocr()
    warm_up_efficientnet()
    print()
    print("Done. 'models/' now contains everything main_app.py needs offline.")
    print("Next: run build_exe.bat to produce the standalone .exe.")
