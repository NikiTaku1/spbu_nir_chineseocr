"""
Train a writer-style embedding network (PaddlePaddle) on CASIA-HWDB 1.0 / 1.1 (.gnt files).

Why WRITER labels and not character labels:
  every .gnt file in HWDB1.0/1.1 is ONE writer. The app has to answer "same hand or not?",
  so the network is trained to tell writers apart (ArcFace loss). Training it to recognise
  *which character* it is would teach it to ignore the handwriting style.

Usage:
    python train_writer_embedding.py --data D:/CASIA/HWDB1.0train.zip D:/CASIA/HWDB1.1train.zip \
                                     --per-writer 500 --epochs 30 --amp
    (--data takes .zip files and/or folders; no need to unzip)
Output (next to this script):
    writer_embed.pdparams   weights for the app
    writer_embed.json       cosine threshold measured on writers the net never saw
"""
import argparse, glob, json, os, random, struct, zipfile
import numpy as np
import cv2
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from writer_net import WriterNet, preprocess, EMB

HERE = os.path.dirname(os.path.abspath(__file__))


def read_gnt(f):
    """Yield uint8 grayscale bitmaps from an open .gnt file object (one writer)."""
    while True:
        head = f.read(10)
        if len(head) < 10:
            return
        w, h = struct.unpack("<HH", head[6:10])
        buf = f.read(w * h)
        if len(buf) < w * h:
            return
        yield np.frombuffer(buf, np.uint8).reshape(h, w)


def find_gnt_sources(paths):
    """--data may contain folders and/or .zip files; returns [(name, opener)] per .gnt file."""
    src = []
    for p in paths:
        if os.path.isdir(p):
            for g in glob.glob(os.path.join(p, "**", "*.gnt"), recursive=True):
                src.append((g, lambda g=g: open(g, "rb")))
        elif p.lower().endswith(".zip"):
            zf = zipfile.ZipFile(p)
            for n in zf.namelist():
                if n.lower().endswith(".gnt"):
                    src.append((p + ":" + n, lambda zf=zf, n=n: zf.open(n)))
        else:
            print("skipping (not a folder or .zip):", p)
    return sorted(src, key=lambda t: t[0])


def load_writers(paths, per_writer, seed=0):
    rng = random.Random(seed)
    sources = find_gnt_sources(paths)
    if not sources:
        raise SystemExit("No .gnt files found. Pass the .zip files or folders with the .gnt files.")
    writers = []
    for i, (name, opener) in enumerate(sources):
        with opener() as f:
            imgs = [im for im in read_gnt(f) if min(im.shape) >= 8]
        if len(imgs) < 20:
            continue
        rng.shuffle(imgs)
        writers.append(imgs[:per_writer])
        print(f"\rloading writers: {i + 1}/{len(sources)}", end="", flush=True)
    print()
    return writers


def augment(g):
    """Light augmentation – must NOT destroy style (slant, stroke width, proportions)."""
    h, w = g.shape
    ang = random.uniform(-4, 4)
    sc = random.uniform(0.92, 1.08)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[:, 2] += (random.uniform(-0.05, 0.05) * w, random.uniform(-0.05, 0.05) * h)
    return cv2.warpAffine(g, M, (w, h), borderValue=255)


class DS(paddle.io.Dataset):
    def __init__(self, writers, train):
        self.items = [(im, wi) for wi, ims in enumerate(writers) for im in ims]
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        im, wi = self.items[i]
        if self.train:
            im = augment(im)
        return preprocess(im), np.int64(wi)


class ArcMargin(nn.Layer):
    def __init__(self, n_cls, scale=30.0, margin=0.3):
        super().__init__()
        self.n, self.s, self.m = n_cls, scale, margin
        self.W = self.create_parameter([EMB, n_cls], default_initializer=nn.initializer.XavierUniform())

    def forward(self, emb, label):
        cos = paddle.matmul(emb, F.normalize(self.W, axis=0)).clip(-1 + 1e-6, 1 - 1e-6)
        target = paddle.cos(paddle.acos(cos) + self.m)
        oh = F.one_hot(label, self.n)
        return self.s * (oh * target + (1 - oh) * cos)


@paddle.no_grad()
def evaluate(model, writers, n_pairs=20000, per_writer=60):
    """Same-writer vs different-writer cosine on writers NOT used in training."""
    model.eval()
    embs = []
    for ims in writers:
        x = paddle.to_tensor(np.stack([preprocess(im) for im in ims[:per_writer]]))
        embs.append(model(x).numpy())
    same, diff = [], []
    for _ in range(n_pairs // 2):
        w = random.randrange(len(embs))
        a, b = random.sample(range(len(embs[w])), 2)
        same.append(float(embs[w][a] @ embs[w][b]))
        w1, w2 = random.sample(range(len(embs)), 2)
        diff.append(float(random.choice(embs[w1]) @ random.choice(embs[w2])))
    same, diff = np.array(same), np.array(diff)
    best = max(((np.mean(same >= t) + np.mean(diff < t)) / 2, t) for t in np.linspace(-1, 1, 401))
    return dict(acc=float(best[0]), thr=float(best[1]),
                mean_same=float(same.mean()), mean_diff=float(diff.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True,
                    help="training folders and/or .zip files")
    ap.add_argument("--test-data", nargs="+", default=None,
                    help="independent test folders and/or .zip files; never used for training")
    ap.add_argument("--per-writer", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--pretrained", action="store_true",
                help="initialise ResNet-50 from Paddle ImageNet weights (downloads weights if not cached)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    ap.add_argument("--amp", action="store_true", help="mixed precision (faster / less VRAM on RTX cards)")
    ap.add_argument("--holdout", type=float, default=0.1, help="fraction of writers kept for validation")
    a = ap.parse_args()

    has_cuda = paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    if a.device == "gpu" and not has_cuda:
        raise SystemExit("GPU requested but this Paddle build has no CUDA / no GPU found.\n"
                         "You have the CPU-only 'paddlepaddle' installed – install 'paddlepaddle-gpu' "
                         "(see instructions) and check that nvidia-smi works.")
    use_gpu = has_cuda and a.device != "cpu"
    paddle.set_device("gpu:0" if use_gpu else "cpu")
    print("Device:", paddle.device.get_device(),
          "|", paddle.device.cuda.get_device_name(0) if use_gpu else "no CUDA (CPU training will be slow)")
    if a.amp and not use_gpu:
        print("--amp ignored on CPU"); a.amp = False
    writers = load_writers(a.data, a.per_writer)
    random.Random(1).shuffle(writers)
    n_val = max(5, int(len(writers) * a.holdout))
    val_w, train_w = writers[:n_val], writers[n_val:]
    print(f"{len(train_w)} training writers, {len(val_w)} unseen validation writers")

    model, head = WriterNet(pretrained=a.pretrained), ArcMargin(len(train_w), scale=32.0, margin=0.35)
    loader = paddle.io.DataLoader(DS(train_w, True), batch_size=a.batch, shuffle=True,
                                  drop_last=True, num_workers=a.workers)
    sched = paddle.optimizer.lr.CosineAnnealingDecay(a.lr, T_max=a.epochs * len(loader))
    opt = paddle.optimizer.AdamW(sched, parameters=model.parameters() + head.parameters(),
                                 weight_decay=1e-4)

    scaler = paddle.amp.GradScaler(init_loss_scaling=1024) if a.amp else None
    best = -1
    for ep in range(a.epochs):
        model.train()
        for it, (x, y) in enumerate(loader):
            if a.amp:
                with paddle.amp.auto_cast():
                    emb = model(x)
                loss = F.cross_entropy(head(emb.astype("float32"), y), y)   # ArcFace head in fp32
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.clear_grad()
            else:
                loss = F.cross_entropy(head(model(x), y), y)
                loss.backward(); opt.step(); opt.clear_grad()
            sched.step()
            if it % 2000 == 0:
                print(f"ep {ep + 1}/{a.epochs} it {it}/{len(loader)} loss {float(loss):.3f}", flush=True)
        r = evaluate(model, val_w)
        print(f"== epoch {ep + 1}: unseen-writer pair accuracy {r['acc']:.3f} "
              f"(same {r['mean_same']:.2f} / diff {r['mean_diff']:.2f}, thr {r['thr']:.2f})")
        if r["acc"] > best:
            best = r["acc"]
            paddle.save(model.state_dict(), os.path.join(HERE, "writer_embed.pdparams"))
            with open(os.path.join(HERE, "writer_embed.json"), "w") as f:
                json.dump(r, f, indent=2)
    print("done, best accuracy on unseen validation writers:", best)

    # Optional independent evaluation on the explicitly supplied test datasets.
    # Test writers are loaded only after training and are never used for optimisation.
    if a.test_data:
        print("\\nLoading independent test writers...")
        test_w = load_writers(a.test_data, a.per_writer, seed=2)
        if len(test_w) < 2:
            raise SystemExit("Independent test needs at least 2 valid writer .gnt files.")
        best_path = os.path.join(HERE, "writer_embed.pdparams")
        state = paddle.load(best_path)
        model.set_state_dict(state)
        test_result = evaluate(model, test_w)
        print(
            "== independent test: pair accuracy "
            f"{test_result['acc']:.3f} "
            f"(same {test_result['mean_same']:.2f} / "
            f"diff {test_result['mean_diff']:.2f}, "
            f"thr {test_result['thr']:.2f})"
        )
        test_result["num_test_writers"] = len(test_w)
        with open(os.path.join(HERE, "writer_embed_test.json"), "w", encoding="utf-8") as f:
            json.dump(test_result, f, indent=2)
        print("Independent test metrics saved to writer_embed_test.json")


if __name__ == "__main__":
    main()
