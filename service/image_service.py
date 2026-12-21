import random
from pathlib import Path

from settings import settings

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def image_dir() -> Path:
    return settings.base_dir / settings.image_dir


def list_images() -> list[Path]:
    """All image files in the configured image directory, sorted by name."""
    directory = image_dir()
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def get_images(number_of_images: int) -> list[str]:
    """Pick up to ``number_of_images`` images and return their public URLs."""
    images = list_images()
    if not images:
        return []
    count = max(0, min(number_of_images, len(images)))
    chosen = random.sample(images, count)
    return [f"{settings.image_url_prefix}/images/{p.name}" for p in chosen]
