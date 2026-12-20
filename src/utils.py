from __future__ import annotations

from pathlib import Path

from PIL import ImageFont


def load_cjk_font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load macOS Chinese/UI TrueType font with safe fallback."""
    for candidate in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()
