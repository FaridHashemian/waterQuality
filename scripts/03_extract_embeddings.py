"""Step 3: cut RGB tiles around each sample point and embed them with pretrained networks.

Backbones (frozen, no training here):
  resnet50   torchvision ImageNet weights, 2048-d global-average-pooled features
  dinov3     DINOv3 ViT via Hugging Face transformers (default ViT-S/16 LVD-1689M, 384-d CLS
             + 384-d mean patch token = 768-d). The satellite model
             facebook/dinov3-vitl16-pretrain-sat493m is available with --dinov3-id.
  dinov2     fallback if DINOv3 cannot be downloaded (facebook/dinov2-small, not gated)

DINOv3 weights on Hugging Face are gated: open the model page while logged in, accept
the licence, then run `huggingface-cli login` once on this machine.

Usage:
    python scripts/03_extract_embeddings.py
    python scripts/03_extract_embeddings.py --backbones dinov3 --dinov3-id facebook/dinov3-vitl16-pretrain-sat493m

Writes outputs/03_embeddings/ :
    tiles.npz               uint8 tiles + point_id, capture_idx, distance to point
    tiles_preview.png       a grid of tiles per point, to eyeball
    emb_<backbone>.npz      embeddings aligned with tiles.npz rows
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                        # noqa: E402
from wq.features import capture_features                     # noqa: E402
from wq.labels import load_full_labels                       # noqa: E402
from wq.metadata import build_inventory, captures_table      # noqa: E402
from wq.tiles import TILES_PER_CAPTURE, sample_tiles         # noqa: E402
from wq.dl_utils import IMAGENET, SAT493M, pick_device       # noqa: E402



# ------------------------------------------------------------------ tiles
def build_tiles(data_root: Path, out: Path, per_capture: int) -> dict:
    july = data_root / config.JULY_DIR
    inv = build_inventory(july)
    cap = captures_table(inv)
    cap = cap[cap["complete"]]
    lab, _ = load_full_labels(data_root / config.LABELS_FULL)
    pos = lab.set_index("point_id")[["lat", "lon"]]
    meta_by_path = inv.set_index("path").to_dict("index")
    T, P, C, D = [], [], [], []
    for i, (_, c) in enumerate(cap.iterrows(), 1):
        pid = int(c["point_id"])
        kinds = ["G", "R", "RE", "NIR", "RGB"]
        paths = {k: c[k] for k in kinds}
        metas = {k: meta_by_path[c[k]] for k in kinds}
        f, layers = capture_features(paths, metas, *pos.loc[pid], return_layers=True)
        if not f["point_on_water"]:
            print(f"[{i}/{len(cap)}] W{pid} {c['capture_idx']}: point not on water, skipped")
            continue
        tiles, dist = sample_tiles(layers, metas["RGB"], n=per_capture, seed=int(c["capture_idx"]))
        print(f"[{i}/{len(cap)}] W{pid} {c['capture_idx']}: {len(tiles)} tiles")
        T.append(tiles); D.append(dist)
        P += [pid] * len(tiles); C += [int(c["capture_idx"])] * len(tiles)
    data = {"tiles": np.concatenate(T), "point_id": np.array(P), "capture_idx": np.array(C),
            "dist_m": np.concatenate(D)}
    np.savez_compressed(out / "tiles.npz", **data)
    preview(data, out / "tiles_preview.png")
    return data


def preview(data: dict, png: Path, per_point: int = 6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pids = sorted(set(data["point_id"]))
    fig, axes = plt.subplots(len(pids), per_point, figsize=(per_point * 1.3, len(pids) * 1.3), squeeze=False)
    for i, p in enumerate(pids):
        idx = np.where(data["point_id"] == p)[0][:per_point]
        for j in range(per_point):
            ax = axes[i, j]; ax.axis("off")
            if j < len(idx):
                ax.imshow(data["tiles"][idx[j]])
        axes[i, 0].set_title(f"W{p}", fontsize=7, loc="left")
    fig.tight_layout(); fig.savefig(png, dpi=90); plt.close(fig)


# ------------------------------------------------------------------ backbones
def _batches(tiles, mean, std, size, device, bs=32):
    import torch
    import torch.nn.functional as F
    m = torch.tensor(mean).view(1, 3, 1, 1); s = torch.tensor(std).view(1, 3, 1, 1)
    for i in range(0, len(tiles), bs):
        x = torch.from_numpy(tiles[i: i + bs]).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        yield ((x - m) / s).to(device)


def embed_resnet50(tiles, device, pretrained=True):
    import torch
    import torchvision
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = torchvision.models.resnet50(weights=w)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    out = []
    with torch.inference_mode():
        for x in _batches(tiles, *IMAGENET, 224, device):
            out.append(net(x).float().cpu().numpy())
    return np.concatenate(out)


def embed_hf_vit(tiles, model_id, device, pretrained=True):
    """CLS token + mean of patch tokens (register tokens dropped), the usual DINO linear-probe input."""
    import torch
    from transformers import AutoConfig, AutoModel
    if pretrained:
        net = AutoModel.from_pretrained(model_id)
    else:                                                    # offline smoke test only
        net = AutoModel.from_config(AutoConfig.from_pretrained(model_id)) if Path(model_id).exists() \
            else _random_dinov3()
    net.eval().to(device)
    n_reg = int(getattr(net.config, "num_register_tokens", 0) or 0)
    mean_std = SAT493M if "sat493m" in model_id else IMAGENET
    out = []
    with torch.inference_mode():
        for x in _batches(tiles, *mean_std, 224, device):
            h = net(pixel_values=x).last_hidden_state.float()
            cls, patches = h[:, 0], h[:, 1 + n_reg:]
            out.append(torch.cat([cls, patches.mean(1)], dim=1).cpu().numpy())
    return np.concatenate(out)


def _random_dinov3():
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    return DINOv3ViTModel(DINOv3ViTConfig(num_register_tokens=4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None,
                    help="data folder (default: WQ_DATA_ROOT or ../WaterQuality next to the repo)")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "03_embeddings")
    ap.add_argument("--backbones", nargs="+", default=["resnet50", "dinov3"],
                    choices=["resnet50", "dinov3", "dinov2"])
    ap.add_argument("--dinov3-id", default="facebook/dinov3-vits16-pretrain-lvd1689m")
    ap.add_argument("--dinov2-id", default="facebook/dinov2-small")
    ap.add_argument("--tiles-per-capture", type=int, default=TILES_PER_CAPTURE)
    ap.add_argument("--rebuild-tiles", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="random weights; smoke test only")
    args = ap.parse_args()
    args.data_root = config.find_data_root(args.data_root)
    print(f"Data folder: {args.data_root}")
    args.out.mkdir(parents=True, exist_ok=True)

    tiles_file = args.out / "tiles.npz"
    if tiles_file.exists() and not args.rebuild_tiles:
        data = dict(np.load(tiles_file))
        print(f"Loaded {len(data['tiles'])} tiles from {tiles_file}")
    else:
        data = build_tiles(args.data_root, args.out, args.tiles_per_capture)
    print("Tiles per point:", dict(zip(*np.unique(data["point_id"], return_counts=True))))

    device = pick_device()
    pre = not args.no_pretrained
    print(f"Device: {device}")
    for bb in args.backbones:
        name = bb
        try:
            if bb == "resnet50":
                emb = embed_resnet50(data["tiles"], device, pre)
            elif bb == "dinov3":
                emb = embed_hf_vit(data["tiles"], args.dinov3_id, device, pre)
                if "sat493m" in args.dinov3_id:
                    name = "dinov3sat"
            else:
                emb = embed_hf_vit(data["tiles"], args.dinov2_id, device, pre)
        except Exception as e:                               # most likely: gated DINOv3 weights
            print(f"!! {bb} failed: {e}")
            if bb == "dinov3":
                print("   Accept the licence on the Hugging Face model page and run `huggingface-cli login`,"
                      " or use --backbones dinov2 meanwhile.")
            continue
        np.savez_compressed(args.out / f"emb_{name}.npz", emb=emb.astype(np.float32),
                            point_id=data["point_id"], capture_idx=data["capture_idx"])
        print(f"{name}: embeddings {emb.shape} -> {args.out / f'emb_{name}.npz'}")


if __name__ == "__main__":
    main()
