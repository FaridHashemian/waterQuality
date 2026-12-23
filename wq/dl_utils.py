"""Small helpers shared by the deep-learning scripts."""
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
SAT493M = ((0.430, 0.411, 0.296), (0.213, 0.156, 0.143))     # DINOv3 satellite models (README)


def pick_device() -> str:
    """CUDA (NVIDIA GPU, e.g. on Windows) first, then Apple Silicon, then CPU."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"                                          # Apple Silicon
    return "cpu"
