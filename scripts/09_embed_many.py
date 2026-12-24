"""Step 9: describe every tile with many pretrained vision models (frozen, no training).

    python scripts/09_embed_many.py                 all models below
    python scripts/09_embed_many.py --list          show them
    python scripts/09_embed_many.py --models dinov3_l siglip2_so400m
    python scripts/09_embed_many.py --with-7b       also DINOv3 7B, general and satellite
                                                    (~27 GB download each, 16+ GB GPU memory)

Each finished model/version is saved at once and skipped on the next run, so you can stop
and restart. A model that fails to download or does not fit is reported and skipped; run the
script again to retry only the missing ones.

Weights come from Hugging Face. The DINOv3 copies under "timm" keep Meta's DINOv3 licence.
If a download asks for a login, accept the licence on the model's page and run
`hf auth login` once.

Writes outputs/09_embeddings/<version>__<model>.npz and status.csv
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wq import config                                                          # noqa: E402
from wq.dl_utils import pick_device                                            # noqa: E402

# short name -> (timm model, family). input size None = the model's own default
MODELS = {
    "dinov3_s": ("vit_small_patch16_dinov3.lvd1689m", "DINOv3"),
    "dinov3_b": ("vit_base_patch16_dinov3.lvd1689m", "DINOv3"),
    "dinov3_l": ("vit_large_patch16_dinov3.lvd1689m", "DINOv3"),
    "dinov3_hplus": ("vit_huge_plus_patch16_dinov3.lvd1689m", "DINOv3"),
    "dinov3_convnext_l": ("convnext_large.dinov3_lvd1689m", "DINOv3"),
    "dinov3_l_satellite": ("vit_large_patch16_dinov3.sat493m", "Remote sensing"),
    "remoteclip_l": ("RemoteCLIP-ViT-L-14", "Remote sensing"),
    "dinov2_l": ("vit_large_patch14_reg4_dinov2.lvd142m", "DINOv2"),
    "siglip2_l": ("vit_large_patch16_siglip_256.v2_webli", "Image-text"),
    "siglip2_so400m": ("vit_so400m_patch14_siglip_224.v2_webli", "Image-text"),
    "clip_l": ("vit_large_patch14_clip_224.openai", "Image-text"),
    "tipsv2_l": ("vit_large_patch14_reg1_tipsv2.webli", "Image-text"),
    "aimv2_l": ("aimv2_large_patch14_224.apple_pt", "Image-text"),
    "pe_core_l": ("vit_pe_core_large_patch14_336.fb", "Image-text"),
    "pe_spatial_l": ("vit_pe_spatial_large_patch14_448.fb", "Image-text"),
    "eva02_l": ("eva02_large_patch14_224.mim_m38m", "Masked image"),
    "mae_l": ("vit_large_patch16_224.mae", "Masked image"),
    "ijepa_h": ("vit_huge_patch14_gap_224.in22k_ijepa", "Masked image"),
    "convnextv2_l": ("convnextv2_large.fcmae_ft_in22k_in1k", "ImageNet"),
    "swinv2_l": ("swinv2_large_window12_192.ms_in22k", "ImageNet"),
    "effnetv2_l": ("tf_efficientnetv2_l.in21k", "ImageNet"),
    "resnet50": ("resnet50.a1_in1k", "ImageNet"),
    "color_texture": ("", "Hand-made"),
}
BIG = {
    "dinov3_7b": ("vit_7b_patch16_dinov3.lvd1689m", "DINOv3"),
    "dinov3_7b_satellite": ("vit_7b_patch16_dinov3.sat493m", "Remote sensing"),
}
VERSIONS = ("raw", "light", "ms")


def color_texture(tiles: np.ndarray) -> np.ndarray:
    """No network: colour statistics, band ratios, and texture at four scales."""
    out = []
    for t in tiles:
        x = t.astype(np.float32) / 255
        px = x.reshape(-1, 3)
        q = np.percentile(px, [5, 25, 50, 75, 95], axis=0).ravel()
        m = px.mean(0) + 1e-3
        f = [*px.mean(0), *px.std(0), *q, m[0] / m[1], m[2] / m[1], m[0] / m[2], *(m / m.sum())]
        lum = x.mean(-1)
        for s in (1, 2, 4, 8):
            k = lum.shape[0] // s * s
            a = lum[:k, :k].reshape(k // s, s, k // s, s).mean((1, 3))
            gx, gy = np.diff(a, axis=1), np.diff(a, axis=0)
            f += [gx.std(), gy.std(), np.abs(gx).mean(), np.abs(gy).mean()]
        out.append(f)
    f = np.array(out, np.float32)
    return (f - f.mean(0)) / (f.std(0) + 1e-6)


def load_model(timm_name: str, pretrained: bool):
    """Return (forward function giving one vector per image, module, input size, mean, std)."""
    import torch
    if timm_name.startswith("RemoteCLIP"):
        import open_clip
        net = open_clip.create_model("ViT-L-14", pretrained=None)
        if pretrained:
            from huggingface_hub import hf_hub_download
            ck = hf_hub_download("chendelong/RemoteCLIP", f"{timm_name}.pt")
            net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        net = net.visual
        return net, net, 224, (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    import timm
    net = timm.create_model(timm_name, pretrained=pretrained, num_classes=0)
    cfg = timm.data.resolve_model_data_config(net)

    def forward(x):
        h = net.forward_features(x)
        pooled = net.forward_head(h, pre_logits=True)
        if h.ndim == 3:                                  # ViT: add the average patch token
            patches = h[:, getattr(net, "num_prefix_tokens", 0):].mean(1)
            pooled = torch.nn.functional.normalize(pooled.float(), dim=1)
            patches = torch.nn.functional.normalize(patches.float(), dim=1)
            return torch.cat([pooled, patches], 1)
        return pooled
    return forward, net, cfg["input_size"][-1], cfg["mean"], cfg["std"]


def embed(tiles: np.ndarray, forward, size, mean, std, device: str, batch: int = 32) -> np.ndarray:
    """Tiles -> vectors. Halves the batch when the GPU runs out of memory."""
    import torch
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    # half precision saves memory on CUDA; bfloat16 avoids overflow where the GPU has it
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    out, i = [], 0
    while i < len(tiles):
        try:
            x = torch.from_numpy(tiles[i: i + batch]).to(device).permute(0, 3, 1, 2).float() / 255
            x = torch.nn.functional.interpolate(x, size=(size, size), mode="bicubic", align_corners=False,
                                                antialias=True).clamp(0, 1)
            with torch.inference_mode(), torch.autocast(device, dtype=dtype, enabled=device == "cuda"):
                out.append(forward((x - m) / s).float().cpu().numpy())
            i += batch
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch //= 2
            torch.cuda.empty_cache()
            print(f"    GPU memory full, batch size now {batch}")
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=Path, default=config.OUTPUTS / "08_tiles" / "tiles.npz")
    ap.add_argument("--out", type=Path, default=config.OUTPUTS / "09_embeddings")
    ap.add_argument("--models", nargs="+", default=None, choices=[*MODELS, *BIG])
    ap.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=VERSIONS)
    ap.add_argument("--with-7b", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="random weights; smoke test only")
    args = ap.parse_args()
    everything = {**MODELS, **BIG}
    if args.list:
        for k, (name, fam) in everything.items():
            print(f"{k:22s} {fam:15s} {name or '(no network)'}")
        return
    if not args.tiles.exists():
        sys.exit(f"{args.tiles} not found: run scripts/08_tiles32.py first")
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.tiles) as z:
        data = {k: z[k] for k in z.files}
    stamp = {v: hashlib.sha1(data[v].tobytes()).hexdigest() for v in args.versions}
    names = args.models or [*MODELS, *(BIG if args.with_7b else [])]
    device = pick_device()
    print(f"Device: {device}   tiles: {len(data['raw'])}   models: {len(names)}")
    if device == "cpu":
        print("No GPU found: the large models will be very slow.")

    status = []
    for i, key in enumerate(names, 1):
        timm_name, family = everything[key]
        todo = []
        for v in args.versions:
            f = args.out / f"{v}__{key}.npz"
            done = False
            if f.exists():
                with np.load(f) as z:
                    done = str(z["stamp"]) == stamp[v] and bool(z["pretrained"]) != args.no_pretrained
            if not done:
                todo.append(v)
        if not todo:
            print(f"[{i}/{len(names)}] {key}: already done")
            status.append({"model": key, "status": "ok", "note": ""})
            continue
        print(f"[{i}/{len(names)}] {key} ...", flush=True)
        t0, net, forward = time.time(), None, None
        try:
            if timm_name:
                import torch
                forward, net, size, mean, std = load_model(timm_name, not args.no_pretrained)
                net.eval().to(device)
                if key in BIG and device == "cuda":
                    net.half()                           # 7B does not fit in full precision
            for v in todo:
                E = embed(data[v], forward, size, mean, std, device) if timm_name else color_texture(data[v])
                if not np.isfinite(E).all():
                    raise ValueError("the model returned invalid numbers")
                f = args.out / f"{v}__{key}.npz"
                tmp = f.with_suffix(".tmp.npz")
                np.savez(tmp, emb=E.astype(np.float32), point_id=data["point_id"], capture_idx=data["capture_idx"],
                         family=family, stamp=stamp[v], pretrained=not args.no_pretrained)
                tmp.replace(f)
            print(f"    done, {E.shape[1]} numbers per tile, {time.time() - t0:.0f}s")
            status.append({"model": key, "status": "ok", "note": ""})
        except Exception as e:                           # download, licence or memory problem
            note = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
            print(f"    SKIPPED: {note}")
            status.append({"model": key, "status": "skipped", "note": note})
        finally:
            del net, forward
            gc.collect()
            if device == "cuda":
                import torch
                torch.cuda.empty_cache()
    st = pd.DataFrame(status)
    st.to_csv(args.out / "status.csv", index=False)
    bad = st[st["status"] != "ok"]
    print(f"\n{len(st) - len(bad)} of {len(st)} models ready in {args.out}")
    if len(bad):
        print("Skipped (run this script again to retry only these):")
        for _, r in bad.iterrows():
            print(f"  {r['model']}: {r['note']}")
    print("Next: python scripts/10_compare_many.py")


if __name__ == "__main__":
    main()
