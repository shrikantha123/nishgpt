from pathlib import Path

from settings import settings

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
THUMBNAIL_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def audio_dir() -> Path:
    return settings.base_dir / settings.audio_dir


def thumbnail_dir() -> Path:
    return settings.base_dir / settings.thumbnail_dir


def list_audio_files() -> list[Path]:
    """All audio files in the configured audio directory, sorted by name."""
    directory = audio_dir()
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def get_thumbnail_for_audio(audio_path: Path) -> str | None:
    """Find a thumbnail with the same base name as the audio file."""
    directory = thumbnail_dir()
    base_name = audio_path.stem
    for ext in THUMBNAIL_EXTENSIONS:
        thumbnail_path = directory / f"{base_name}{ext}"
        if thumbnail_path.is_file():
            return f"{settings.audio_url_prefix}/thumbnails/{thumbnail_path.name}"
    return None


def get_audios_with_thumbnails() -> list[dict]:
    """Get all audio files with their matching thumbnails."""
    audio_files = list_audio_files()
    results = []
    for audio_path in audio_files:
        audio_url = f"{settings.audio_url_prefix}/audio/{audio_path.name}"
        thumbnail_url = get_thumbnail_for_audio(audio_path)
        results.append({
            "audio_url": audio_url,
            "thumbnail_url": thumbnail_url
        })
    return results
