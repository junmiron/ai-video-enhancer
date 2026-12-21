"""Pure logic for the model-chooser dialog (no Qt imports — unit-testable).

The dialog shows every model in ``assets/models/manifest.json`` grouped by task,
with its download size, whether it is already cached, and preset "packs" that tick
a sensible default selection (the same models the app presets use).
"""
from __future__ import annotations

TASK_ORDER = ("sr", "fi", "restore", "depth", "face", "audio")
TASK_TITLES = {
    "sr": "Upscale (super-resolution)",
    "fi": "Frame interpolation",
    "restore": "Artifact repair",
    "depth": "Depth maps & 3D",
    "face": "Face restoration",
    "audio": "Audio enhancement (RNNoise)",
}

# name -> (button label, model names).  Ticking a pack adds its models to the
# selection (it does not clear what the user already chose).
MODEL_BUNDLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "anime": (
        "Anime pack",
        ("shufflecugan_x2", "rife_425", "scunet", "deepdeband_f", "limbo_v2"),
    ),
    "live": (
        "Live-action pack",
        ("realesrgan_x4plus", "rife_425", "scunet", "deepdeband_f", "depth_anything_v2_small"),
    ),
    "depth3d": ("Depth & 3D", ("depth_anything_v2_small",)),
    "face": ("Face restoration", ("face_yunet", "codeformer")),
}


def format_size(n: int) -> str:
    """Human download size; 0/unknown -> 'size n/a'."""
    try:
        n = int(n or 0)
    except (TypeError, ValueError):
        return "size n/a"
    if n <= 0:
        return "size n/a"
    gb = n / 2**30
    if gb >= 1.0:
        return f"{gb:.1f} GB"
    mb = n / 2**20
    if mb >= 1.0:
        return f"{mb:.0f} MB"
    return f"{max(1, round(n / 1024))} KB"


def group_models(models: list) -> list[tuple[str, str, list]]:
    """[(task, title, [ModelInfo, ...]), ...] in TASK_ORDER, unknown tasks after."""
    groups: list[tuple[str, str, list]] = []
    for task in TASK_ORDER:
        items = sorted((m for m in models if m.task == task), key=lambda m: m.name)
        if items:
            groups.append((task, TASK_TITLES[task], items))
    for task in sorted({m.task for m in models} - set(TASK_ORDER)):
        items = sorted((m for m in models if m.task == task), key=lambda m: m.name)
        groups.append((task, task.replace("_", " ").title(), items))
    return groups


def bundle_names(key: str, available: set[str]) -> list[str]:
    """Model names of a pack that exist in the manifest (in manifest-safe order)."""
    if key not in MODEL_BUNDLES:
        return []
    return [n for n in MODEL_BUNDLES[key][1] if n in available]


def default_selection(models: list, cached: set[str]) -> list[str]:
    """First-run default: the anime pack models that are not downloaded yet."""
    avail = {m.name for m in models}
    return [n for n in bundle_names("anime", avail) if n not in cached]


def selection_total(models_by_name: dict, names: list[str]) -> tuple[int, int]:
    """(model count, total bytes) of a selection; unknown sizes count as 0."""
    count = 0
    total = 0
    for n in names:
        m = models_by_name.get(n)
        if m is None:
            continue
        count += 1
        total += int(getattr(m, "size_bytes", 0) or 0)
    return count, total
