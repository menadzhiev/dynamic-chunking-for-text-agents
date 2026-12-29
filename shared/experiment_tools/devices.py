"""Device selection is independent of the training platform."""
def choose_device(selection="auto"):
    import torch

    available = {"cpu": True, "cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available()}
    if selection == "auto":
        return next(name for name in ("cuda", "mps", "cpu") if available[name])
    if selection not in available or not available[selection]:
        raise ValueError(f"Device {selection!r} is unavailable in this Python process.")
    return selection
