"""Step 4: fine-tune a CNN end to end, with leave-one-point-out folds.

This is the "classic" deep-learning model (like the earlier ResNet regression), but
validated properly: for each of the 15 folds a fresh ImageNet ResNet is fine-tuned
on the tiles of 14 points and predicts the tiles of the held-out point. There is no
early stopping or tuning on the test point; epochs and learning rates are fixed up front.

Only geometric augmentation (flips, 90-degree rotations) is used. Colour jitter would
change exactly the signal we want to learn (water colour), so it is off.

Usage:
    python scripts/04_finetune_cnn.py            # after 03_extract_embeddings.py made tiles.npz
    python scripts/04_finetune_cnn.py --arch resnet50 --epochs 20

Writes outputs/04_finetune/predictions_<arch>.csv (model, target, point_id, y_true, y_pred).
On an NVIDIA GPU (CUDA, mixed precision) ResNet-18 takes well under a minute per fold;
on Apple Silicon (MPS) a few minutes; on CPU expect much longer.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                         # noqa: E402
from wq.labels import load_average_labels                     # noqa: E402
from wq.dl_utils import IMAGENET, pick_device                 # noqa: E402


def make_net(arch: str, n_out: int, pretrained: bool):
    import torch
    import torchvision
    if arch == "resnet18":
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    else:
        net = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    net.fc = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(net.fc.in_features, n_out))
    return net


def to_tensor(tiles, device):
    import torch
    m = torch.tensor(IMAGENET[0]).view(1, 3, 1, 1); s = torch.tensor(IMAGENET[1]).view(1, 3, 1, 1)
    x = torch.from_numpy(tiles).permute(0, 3, 1, 2).float() / 255.0
    return ((x - m) / s).to(device)


def augment(x):
    import torch
    if torch.rand(1) < 0.5: x = x.flip(-1)
    if torch.rand(1) < 0.5: x = x.flip(-2)
    return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(-2, -1))


def train_fold(tiles_tr, y_tr, tiles_te, args, device, seed):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    mu, sd = y_tr.mean(0), y_tr.std(0) + 1e-9                # standardise with TRAIN points only
    yt = torch.tensor((y_tr - mu) / sd, dtype=torch.float32)
    net = make_net(args.arch, y_tr.shape[1], not args.no_pretrained).to(device)
    head = list(net.fc.parameters())
    body = [p for n, p in net.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 10}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = torch.nn.SmoothL1Loss()
    use_amp = device == "cuda" and not args.no_amp             # mixed precision on NVIDIA GPUs
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    n = len(tiles_tr)
    for ep in range(args.epochs):
        net.train()
        perm = np.random.permutation(n)
        for i in range(0, n, args.batch):
            idx = perm[i: i + args.batch]
            x = augment(to_tensor(tiles_tr[idx], device))
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(net(x).float(), yt[idx].to(device))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
    net.eval()
    preds = []
    with torch.inference_mode():
        for i in range(0, len(tiles_te), args.batch):
            x = to_tensor(tiles_te[i: i + args.batch], device)
            # test-time augmentation: average the 4 rotations
            p = sum(net(torch.rot90(x, k, dims=(-2, -1))) for k in range(4)) / 4
            preds.append(p.float().cpu().numpy())
    return np.concatenate(preds) * sd + mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--tiles", type=Path, default=config.OUTPUTS / "03_embeddings" / "tiles.npz")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "04_finetune")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-points", type=int, nargs="*", default=[])
    ap.add_argument("--no-amp", action="store_true", help="turn off mixed precision on CUDA")
    ap.add_argument("--no-pretrained", action="store_true", help="random weights; smoke test only")
    args = ap.parse_args()
    args.data_root = config.find_data_root(args.data_root)
    print(f"Data folder: {args.data_root}")
    args.out.mkdir(parents=True, exist_ok=True)

    d = np.load(args.tiles)
    tiles, groups = d["tiles"], d["point_id"]
    labels = load_average_labels(args.data_root / config.LABELS_AVG).set_index("point_id")
    keep = ~np.isin(groups, args.exclude_points) & np.isin(groups, labels.index)
    tiles, groups = tiles[keep], groups[keep]
    Y = labels.loc[groups, config.TARGETS].to_numpy(float)
    device = pick_device()
    if device == "cuda":
        import torch
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{len(tiles)} tiles, {len(np.unique(groups))} points, device {device}")

    rows, t0 = [], time.time()
    for k, p in enumerate(np.unique(groups), 1):
        tr, te = groups != p, groups == p
        pred = train_fold(tiles[tr], Y[tr], tiles[te], args, device, args.seed + int(p))
        for j, t in enumerate(config.TARGETS):
            rows.append({"model": f"Fine-tuned {args.arch}", "family": "Deep learning",
                         "target": t, "point_id": int(p),
                         "y_true": labels.loc[p, t], "y_pred": float(pred[:, j].mean())})
        print(f"fold {k}: held out W{p}  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(args.out / f"predictions_{args.arch}.csv", index=False)
    print(f"Wrote {args.out / f'predictions_{args.arch}.csv'}")


if __name__ == "__main__":
    main()
