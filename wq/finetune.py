"""Fine-tune a pretrained vision transformer on clips, with LoRA.

LoRA keeps the pretrained weights frozen and trains small low-rank additions to every
attention block plus a linear output layer. That adapts the network itself, with far fewer
free numbers than full fine-tuning. Clips are cut on the GPU from a stored patch of
water per photo, with random flips and quarter turns during training.
"""
from __future__ import annotations

import math

import numpy as np

CLIP_INPUT = 224

RECIPE = {"rank": 8, "steps": 150, "clips_per_step": 32, "lr_lora": 5e-4, "lr_head": 1e-3, "weight_decay": 0.01}


def sample_clips(mask: np.ndarray, row: float, col: float, gsd: float, n: int, sizes=(112, 168, 224),
                 radius_m: float = 15.0, min_water: float = 0.95, seed: int = 0) -> np.ndarray:
    """Up to n clips (top row, left column, size), overlapping, with centres near the point."""
    H, W = mask.shape
    S = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    rng = np.random.default_rng(seed)
    m = 40 * n
    size = np.resize(np.asarray(sizes), m)               # the three sizes take turns
    a, r = rng.uniform(0, 2 * np.pi, m), radius_m / gsd * np.sqrt(rng.uniform(size=m))
    top = np.round(row + r * np.sin(a) - size / 2).astype(int)
    left = np.round(col + r * np.cos(a) - size / 2).astype(int)
    ok = (top >= 0) & (left >= 0) & (top + size <= H) & (left + size <= W)
    top, left, size = top[ok], left[ok], size[ok]
    water = (S[top + size, left + size] - S[top, left + size] - S[top + size, left] + S[top, left]) / size ** 2
    keep = np.flatnonzero(water >= min_water)[:n]
    return np.stack([top[keep], left[keep], size[keep]], 1)


def build_model(name: str, n_out: int, pretrained: bool, rank: int, device: str, state=None):
    """Return (module, state). Pass state back in to rebuild without reading the disk again."""
    import timm
    import torch
    from torch import nn

    class LoRA(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.down = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
            self.up = nn.Parameter(torch.zeros(base.out_features, rank))

        def forward(self, x):
            return self.base(x) + (x @ self.down.T) @ self.up.T

    class Regressor(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net
            self.head = nn.Linear(2 * net.num_features, n_out)
            nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

        def forward(self, x):
            h = self.net.forward_features(x)
            patches = h[:, self.net.num_prefix_tokens:].mean(1)
            return self.head(torch.cat([h[:, 0], patches], 1))

    kw = {"img_size": CLIP_INPUT, "num_classes": 0}
    net = timm.create_model(name, pretrained=pretrained and state is None, **kw)
    if state is None:
        state = {k: v.clone() for k, v in net.state_dict().items()}
    else:
        net.load_state_dict(state)
    cfg = timm.data.resolve_model_data_config(net)
    for p in net.parameters():
        p.requires_grad_(False)
    for block in net.blocks:
        block.attn.qkv = LoRA(block.attn.qkv)
    model = Regressor(net).to(device)
    model.mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    model.std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    return model, state


class ClipBank:
    """All photo patches on the device, and a table of clips (photo, top, left, size, point)."""

    def __init__(self, patches: list[np.ndarray], clips: np.ndarray, points: np.ndarray, device: str):
        import torch
        self.patches = [torch.from_numpy(p).to(device).permute(2, 0, 1) for p in patches]
        self.clips, self.points = clips, points

    def batch(self, idx, model, rng=None):
        """Cut and resize clips; rng given = random flips and quarter turns."""
        import torch
        out = []
        for i in idx:
            k, r, c, s = self.clips[i]
            x = self.patches[k][:, r: r + s, c: c + s].float()[None] / 255
            x = torch.nn.functional.interpolate(x, size=(CLIP_INPUT, CLIP_INPUT), mode="bilinear", align_corners=False)
            if rng is not None:
                x = torch.rot90(x, int(rng.integers(4)), (2, 3))
                if rng.integers(2):
                    x = x.flip(3)
            out.append(x)
        return (torch.cat(out) - model.mean) / model.std


def _autocast(device):
    import torch
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device, dtype=dtype, enabled=device == "cuda"), dtype


def train(model, bank: ClipBank, train_idx: np.ndarray, y_clip: np.ndarray, steps: int, seed: int,
          device: str, micro: list[int]):
    """y_clip: standardised labels per clip. micro: [clips per pass], lowered if memory runs out."""
    import torch
    rng = np.random.default_rng(seed)
    lora = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": lora, "lr": RECIPE["lr_lora"]},
                             {"params": model.head.parameters(), "lr": RECIPE["lr_head"]}],
                            weight_decay=RECIPE["weight_decay"])
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * s / steps))))
    ctx, dtype = _autocast(device)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda" and dtype == torch.float16)
    by_point = [train_idx[bank.points[train_idx] == p] for p in np.unique(bank.points[train_idx])]
    Y = torch.tensor(y_clip, dtype=torch.float32, device=device)
    model.train()
    n = RECIPE["clips_per_step"]
    for _ in range(steps):
        order = np.concatenate([rng.permutation(len(by_point)) for _ in range(n // len(by_point) + 1)])[:n]
        idx = np.array([rng.choice(by_point[q]) for q in order])       # every point equally often
        while True:
            try:
                opt.zero_grad(set_to_none=True)
                for part in np.split(idx, range(micro[0], n, micro[0])):
                    with ctx:
                        pred = model(bank.batch(part, model, rng))
                    loss = ((pred.float() - Y[part]) ** 2).sum() / (n * Y.shape[1])
                    scaler.scale(loss).backward()
                break
            except torch.cuda.OutOfMemoryError:
                if micro[0] == 1:
                    raise
                micro[0] //= 2
                torch.cuda.empty_cache()
                print(f"    GPU memory full, now {micro[0]} clips at a time")
        scaler.step(opt); scaler.update(); sched.step()


def predict(model, bank: ClipBank, idx: np.ndarray, device: str, micro: list[int]) -> np.ndarray:
    import torch
    model.eval()
    ctx, _ = _autocast(device)
    out = []
    with torch.inference_mode(), ctx:
        for part in np.split(idx, range(micro[0], len(idx), micro[0])):
            out.append(model(bank.batch(part, model)).float().cpu().numpy())
    return np.concatenate(out)
