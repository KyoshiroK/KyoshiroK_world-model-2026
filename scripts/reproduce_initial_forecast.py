"""Reconstruct the original 0.2-second latent forecast experiment."""
import csv
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path("data/raw/EchoNet-Dynamic")
OUT = Path("results/reproduced_initial")
STEPS = 16


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(384, 64)
        self.position = nn.Parameter(torch.randn(1, STEPS, 64) * 0.02)
        layer = nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, 1)
        self.delta = nn.Linear(64, 384)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x):
        encoded = self.encoder(self.project(x) + self.position)
        return x[:, -1] + self.delta(encoded[:, -1])


def decode(path):
    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            return None
        target = STEPS - 1 + max(1, round(0.2 * fps))
        images = []
        for index in range(target + 1):
            ok, frame = video.read()
            if not ok:
                return None
            if index < STEPS or index == target:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                images.append(cv2.resize(
                    rgb, (224, 224), interpolation=cv2.INTER_CUBIC
                ))
        return np.stack(images)
    finally:
        video.release()


@torch.inference_mode()
def extract(rows, split, encoder, limit=None):
    center = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)
    scale = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
    xs, ys = [], []
    for row in rows:
        if row["Split"].strip().upper() != split:
            continue
        stem = Path(row["FileName"].strip()).stem
        images = decode(ROOT / "Videos" / f"{stem}.avi")
        if images is None:
            continue
        batch = torch.as_tensor(images, dtype=torch.float32, device="cuda")
        batch = batch.permute(0, 3, 1, 2) / 255
        features = encoder((batch - center) / scale).cpu()
        xs.append(features[:-1])
        ys.append(features[-1])
        if len(xs) % 50 == 0:
            print(f"{split}: {len(xs)} videos", flush=True)
        if len(xs) == limit:
            break
    if not xs or (limit is not None and len(xs) != limit):
        raise RuntimeError(f"Insufficient videos in {split}: {len(xs)}")
    return torch.stack(xs), torch.stack(ys)


def train(x, y, vx, vy):
    torch.manual_seed(42)
    x, y, vx, vy = (t.cuda() for t in (x, y, vx, vy))
    model = Predictor().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    mse = nn.MSELoss()
    best = float("inf")
    with (OUT / "learning_curve.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_mse", "val_mse"])
        for epoch in range(1, 21):
            model.train()
            order = torch.randperm(len(x), device=x.device)
            for ids in order.split(4):
                opt.zero_grad()
                mse(model(x[ids]), y[ids]).backward()
                opt.step()
            model.eval()
            with torch.inference_mode():
                train_loss = mse(model(x), y).item()
                val_loss = mse(model(vx), vy).item()
            writer.writerow([epoch, train_loss, val_loss])
            if val_loss < best:
                best = val_loss
                torch.save({
                    "model_state_dict": model.state_dict(), "steps": STEPS,
                    "feature_dim": 384, "epoch": epoch, "val_mse": best,
                }, OUT / "best_transformer.pt")
    saved = torch.load(OUT / "best_transformer.pt", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    return model.eval()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "FileList.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    encoder = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14", trust_repo=True
    ).eval().cuda()
    x, y = extract(rows, "TRAIN", encoder, 200)
    vx, vy = extract(rows, "VAL", encoder, 50)
    torch.manual_seed(42)
    model = train(x, y, vx, vy)
    tx, ty = extract(rows, "TEST", encoder)
    errors = []
    with torch.inference_mode():
        for xx, yy in zip(tx.split(32), ty.split(32)):
            xx, yy = xx.cuda(), yy.cuda()
            errors.extend(torch.stack([
                (xx[:, -1] - yy).square().mean(1),
                (model(xx) - yy).square().mean(1),
            ], dim=1).cpu().tolist())
    a, b = np.asarray(errors).mean(axis=0)
    with (OUT / "test_aggregate.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["n_videos", "persistence_mse", "transformer_mse"])
        writer.writerow([len(errors), a, b])
    print(f"TEST n={len(errors)} | Persistence={a:.6f} | Transformer={b:.6f}")


if __name__ == "__main__":
    main()
