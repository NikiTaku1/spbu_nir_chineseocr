"""
Evaluate an ImageNet-pretrained torchvision EfficientNet-B0 as a zero-shot
handwriting-style feature extractor on CASIA-HWDB .gnt test data.

Each .gnt file is treated as one writer, matching train_writer_embedding.py.
No training or fine-tuning is performed. Features come from EfficientNet-B0's
final convolutional feature map followed by global average pooling.

Example (Windows CMD):
    python test_effnetb0.py --data D:\\path\\Gnt1.0Test D:\\path\\HWDB1.1tst_gnt.zip

The first run may download the pretrained torchvision weights.
"""

import argparse
import glob
import json
import os
import random
import struct
import zipfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


def read_gnt(file_obj):
    """Yield uint8 grayscale character images from a .gnt file."""
    while True:
        head = file_obj.read(10)
        if len(head) < 10:
            return
        width, height = struct.unpack("<HH", head[6:10])
        buf = file_obj.read(width * height)
        if len(buf) < width * height:
            return
        if width > 0 and height > 0:
            yield np.frombuffer(buf, np.uint8).reshape(height, width)


def find_gnt_sources(paths):
    """Return (display_name, opener) for every .gnt file in folders or ZIPs."""
    sources = []
    for path in paths:
        if os.path.isdir(path):
            for gnt_path in glob.glob(os.path.join(path, "**", "*.gnt"), recursive=True):
                sources.append((gnt_path, lambda p=gnt_path: open(p, "rb")))
        elif path.lower().endswith(".zip") and os.path.isfile(path):
            archive = zipfile.ZipFile(path)
            for member in archive.namelist():
                if member.lower().endswith(".gnt"):
                    sources.append(
                        (path + ":" + member,
                         lambda zf=archive, name=member: zf.open(name))
                    )
        else:
            print("Skipping (not a folder or .zip):", path)
    return sorted(sources, key=lambda item: item[0])


def load_writers(paths, per_writer, seed=0):
    rng = random.Random(seed)
    sources = find_gnt_sources(paths)
    if not sources:
        raise SystemExit("No .gnt files found. Pass folders or ZIPs containing .gnt files.")

    writers = []
    for index, (name, opener) in enumerate(sources, start=1):
        with opener() as f:
            images = [im for im in read_gnt(f) if min(im.shape) >= 8]
        if len(images) < 20:
            continue
        rng.shuffle(images)
        writers.append(images[:per_writer])
        print(f"\rLoading writers: {index}/{len(sources)}", end="", flush=True)
    print()
    if len(writers) < 2:
        raise SystemExit(f"Need at least 2 usable writers; found {len(writers)}.")
    return writers


class EfficientNetB0Embedder:
    def __init__(self, device, batch_size, pretrained=True):
        self.device = device
        self.batch_size = batch_size

        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.model = efficientnet_b0(weights=weights).to(device).eval()

        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], device=device
        ).view(1, 3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225], device=device
        ).view(1, 3, 1, 1)

    @torch.inference_mode()
    def embed(self, gray_images):
        vectors = []
        for start in range(0, len(gray_images), self.batch_size):
            batch = []
            for gray in gray_images[start:start + self.batch_size]:
                h, w = gray.shape
                side = max(h, w)
                square = np.full((side, side), 255, dtype=np.uint8)
                y0, x0 = (side - h) // 2, (side - w) // 2
                square[y0:y0 + h, x0:x0 + w] = gray
                resized = cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA)
                rgb = np.repeat(resized[:, :, None], 3, axis=2)
                batch.append(rgb)

            x = torch.from_numpy(np.stack(batch)).to(self.device)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = (x - self.mean) / self.std

            # EfficientNet's convolutional backbone + global average pooling.
            features = self.model.features(x)
            features = F.adaptive_avg_pool2d(features, 1).flatten(1)
            features = F.normalize(features, p=2, dim=1)
            vectors.append(features.cpu().numpy())

        return np.concatenate(vectors, axis=0)


def evaluate(embeddings_by_writer, n_pairs=20000, seed=123):
    """Report pair accuracy and the best cosine threshold on this test set."""
    rng = random.Random(seed)
    same, different = [], []

    for _ in range(n_pairs // 2):
        writer_idx = rng.randrange(len(embeddings_by_writer))
        writer_embs = embeddings_by_writer[writer_idx]
        a, b = rng.sample(range(len(writer_embs)), 2)
        same.append(float(np.dot(writer_embs[a], writer_embs[b])))

        w1, w2 = rng.sample(range(len(embeddings_by_writer)), 2)
        e1 = rng.choice(embeddings_by_writer[w1])
        e2 = rng.choice(embeddings_by_writer[w2])
        different.append(float(np.dot(e1, e2)))

    same = np.asarray(same)
    different = np.asarray(different)
    thresholds = np.linspace(-1.0, 1.0, 801)
    scores = [
        (np.mean(same >= threshold) + np.mean(different < threshold)) / 2
        for threshold in thresholds
    ]
    best_index = int(np.argmax(scores))
    threshold = float(thresholds[best_index])

    return {
        "pair_accuracy": float(scores[best_index]),
        "threshold": threshold,
        "mean_same_writer_cosine": float(same.mean()),
        "mean_different_writer_cosine": float(different.mean()),
        "same_writer_pairs": int(len(same)),
        "different_writer_pairs": int(len(different)),
        "threshold_selected_on_test_set": True,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot test of pretrained torchvision EfficientNet-B0 on CASIA .gnt data."
    )
    parser.add_argument("--data", nargs="+", required=True,
                        help="test .gnt folders and/or ZIP files")
    parser.add_argument("--per-writer", type=int, default=300)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--pairs", type=int, default=20000)
    parser.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    parser.add_argument("--output", default="effnetb0_test.json")
    parser.add_argument(
        "--pretrained",
        choices=["yes", "no"],
        default="yes",
        help="Use ImageNet pretrained weights or random initialization"
    )   
    args = parser.parse_args()

    if args.device == "gpu" and not torch.cuda.is_available():
        raise SystemExit("GPU requested, but torch.cuda.is_available() is False.")
    device = "cuda" if args.device == "gpu" or (
        args.device == "auto" and torch.cuda.is_available()
    ) else "cpu"
    print("Device:", device)

    writers = load_writers(args.data, args.per_writer)
    print(f"{len(writers)} test writers")

    use_pretrained = args.pretrained == "yes"
    embedder = EfficientNetB0Embedder(
        device, args.batch, pretrained=use_pretrained
    )
    embeddings = []
    for i, images in enumerate(writers, start=1):
        embeddings.append(embedder.embed(images))
        print(f"\rExtracting features: {i}/{len(writers)}", end="", flush=True)
    print()

    result = evaluate(embeddings, n_pairs=args.pairs)
    result.update({
        "model": "torchvision EfficientNet-B0",
        "weights": (
            "ImageNet-1K pretrained"
            if use_pretrained
            else "Random initialization"
        ),
        "pretrained": use_pretrained,
        "training_or_finetuning": False,
        "device": device,
        "writers": len(writers),
        "samples_per_writer_max": args.per_writer,
    })

    output_path = os.path.abspath(args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\n== EfficientNet-B0 test results ==")
    print(f"Pair accuracy: {result['pair_accuracy']:.3f}")
    print(f"Same-writer mean cosine: {result['mean_same_writer_cosine']:.3f}")
    print(f"Different-writer mean cosine: {result['mean_different_writer_cosine']:.3f}")
    print(f"Best threshold: {result['threshold']:.3f}")
    print("Metrics saved to:", output_path)
    print("\nNOTE: The threshold is optimized on this test set, so pair accuracy is")
    print("an exploratory test-set score, not a fully independent estimate.")


if __name__ == "__main__":
    main()
