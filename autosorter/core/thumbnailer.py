"""
Thumbnail generator — creates small preview images for the UI grid.

=== WHAT IS THIS FILE? ===
When we display a grid of 500 photos, we can't load the full-size originals
(each could be 10-20 MB). Instead, we create tiny thumbnails (~15-30 KB each)
and display those. The original is only loaded when the user clicks to view.

=== WHY NOT cv2.imread()? ===
On Windows, cv2.imread("D:\\Photos\\परिवार\\pic.jpg") SILENTLY FAILS if the
path contains non-ASCII characters (Hindi, Chinese, emoji, etc.).
It returns None with no error message. This is a known OpenCV bug.

THE FIX: Read the file as raw bytes using np.fromfile() (which handles Unicode
paths correctly), then decode the bytes into an image using cv2.imdecode().
This two-step approach works for ALL filenames on ALL Windows systems.

=== WHY 256×256? ===
- Small enough to be fast: ~15 KB per thumbnail, loads in <1ms
- Large enough to recognize faces and content at a glance
- Standard size used by Windows Explorer, macOS Finder, etc.
"""

import hashlib
import io
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

log = logging.getLogger(__name__)

# Register HEIF opener so PIL Image.open() automatically supports .heic / .heif
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

try:
    import rawpy
except ImportError:
    rawpy = None  # type: ignore[assignment]


# Maximum dimension for thumbnails (pixels).
# The thumbnail will fit inside a 256×256 box while keeping aspect ratio.
THUMB_MAX = 256

# JPEG quality for thumbnails (0-100). 85 is a good balance between
# quality and file size. Below 70, you start seeing visible artifacts.
THUMB_QUALITY = 85

# Largest file we will read into RAM and decode (bytes).
#
# Why 512 MiB: the biggest legitimate files this app supports are uncompressed Camera RAW
# (e.g. a 102 MP Fujifilm .RAF is ~200 MB, a 61 MP Sony .ARW ~125 MB, lossless .DNG up to
# ~200 MB) -- all well under the cap, so no supported RAW is rejected. Very large
# uncompressed 16-bit TIFF scans can exceed it; those are skipped (logged, retried at
# most 3 times by the pipeline) rather than risking an out-of-memory crash on the 4 GB
# machines this app targets. Pillow's own decompression-bomb limit separately protects
# against small files that expand to enormous pixel counts.
_MAX_IMAGE_FILE_BYTES = 512 * 1024 * 1024

# File extensions recognized as Camera RAW
_RAW_EXTENSIONS = frozenset({
    ".cr2", ".cr3",
    ".nef", ".nrw",
    ".arw", ".srf", ".sr2",
    ".dng",
    ".raf",
    ".orf",
    ".rw2",
    ".pef",
})


def _decode_raw_image(raw_bytes: bytes) -> Optional[np.ndarray]:
    """
    Decode a camera RAW image (.CR2, .NEF, .ARW, .DNG, etc.).

    LOW-END PC OPTIMIZATION:
    Instead of doing slow Bayer demosaicing on a 30-60 MB sensor dump
    (which takes 2-4 seconds and spikes RAM), we extract the embedded
    full-resolution / preview JPEG stored inside the RAW file by the camera.
    This extraction takes ~5 ms and uses virtually zero extra RAM.
    """
    if rawpy is None:
        return None

    try:
        with rawpy.imread(io.BytesIO(raw_bytes)) as raw:
            # Fast path A: Extract embedded JPEG/Bitmap preview (instant: ~5 ms)
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    thumb_bytes = np.frombuffer(thumb.data, dtype=np.uint8)
                    img = cv2.imdecode(thumb_bytes, cv2.IMREAD_COLOR)
                    if img is not None:
                        return img
                elif thumb.format == rawpy.ThumbFormat.BITMAP:
                    return cv2.cvtColor(thumb.data, cv2.COLOR_RGB2BGR)
            except Exception:
                log.warning("RAW thumbnail extraction failed; falling back to postprocess", exc_info=True)
                pass  # Fallback to postprocessing if no thumbnail exists

            # Fallback path B: Fast half-size demosaic if no embedded preview
            rgb = raw.postprocess(
                half_size=True,
                use_camera_wb=True,
                no_auto_bright=True,
                output_color=rawpy.ColorSpace.sRGB,
            )
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        log.warning("Failed to decode RAW image bytes", exc_info=True)
        return None


def _read_image_safe(
    file_path: str,
    max_decode_dim: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    Read an image file in a way that handles Unicode Windows paths,
    standard formats, HEIC/HEIF, and Camera RAW formats.

    CRITICAL: All images are loaded through PIL with ImageOps.exif_transpose()
    to physically rotate pixels based on the camera's EXIF orientation tag.
    Without this, iPhone portrait photos appear sideways in memory and
    face detection fails completely (YuNet expects upright faces).

    Optional max_decode_dim reduces memory by draft-decoding large images
    directly at lower resolution (e.g. 4000px cap).

    Decoding pipeline:
      1. Path.read_bytes() reads the file once from disk (handles Unicode paths)
      2. RAW path: rawpy embedded preview extraction for .CR2, .NEF, .ARW, .DNG, etc.
      3. PIL path: Image.open() + exif_transpose() for JPEG, PNG, HEIC, etc.
      4. Fallback: cv2.imdecode() for edge cases PIL can't handle

    Args:
        file_path: Full path to the image file.
        max_decode_dim: Optional maximum dimension. If the image exceeds
                       this, it will be decoded at reduced resolution.

    Returns:
        A NumPy array of shape (height, width, 3) in BGR color order,
        or None if the file couldn't be decoded (corrupt, unsupported format).
    """
    try:
        # Step 1: Read raw bytes from disk (Unicode path safe), exactly once.
        # Refuse absurdly large files up front instead of loading them into RAM.
        file_size = os.path.getsize(file_path)
        if file_size == 0:
            return None
        if file_size > _MAX_IMAGE_FILE_BYTES:
            log.warning(
                "Skipping %s: %d bytes exceeds the %d byte image size limit",
                file_path, file_size, _MAX_IMAGE_FILE_BYTES,
            )
            return None
        raw_bytes = Path(file_path).read_bytes()
        if len(raw_bytes) == 0:
            return None

        # Check extension
        _, ext = os.path.splitext(file_path)
        ext_lower = ext.lower()

        # Step 2: Camera RAW files (.CR2, .NEF, .ARW, .DNG, etc.)
        # These have their own decoding path and don't use EXIF orientation
        if ext_lower in _RAW_EXTENSIONS:
            raw_img = _decode_raw_image(raw_bytes)
            if raw_img is not None:
                if max_decode_dim:
                    h, w = raw_img.shape[:2]
                    if max(h, w) > max_decode_dim:
                        scale = max_decode_dim / max(h, w)
                        raw_img = cv2.resize(
                            raw_img,
                            (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                return raw_img

        # Step 3: PIL path with EXIF auto-rotation (handles JPEG, PNG, HEIC, etc.)
        # This is the PRIMARY path — exif_transpose() physically rotates the
        # pixel data so iPhone portraits are upright for face detection.
        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                if max_decode_dim and (pil_img.width > max_decode_dim or pil_img.height > max_decode_dim):
                    try:
                        pil_img.draft("RGB", (max_decode_dim, max_decode_dim))
                    except Exception:
                        log.warning("PIL draft resize failed; falling back to full decode", exc_info=True)
                        pass
                pil_img = ImageOps.exif_transpose(pil_img)
                if max_decode_dim:
                    w, h = pil_img.size
                    if max(w, h) > max_decode_dim:
                        scale = max_decode_dim / max(w, h)
                        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                        pil_img = pil_img.resize(new_size, Image.Resampling.BILINEAR)
                if pil_img.mode != "RGB":
                    pil_img = pil_img.convert("RGB")
                rgb_array = np.asarray(pil_img)  # np.array would hold one more full-size copy
                return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        except Image.DecompressionBombError:
            # Pillow judged this a decompression bomb (a small file that expands to an
            # enormous pixel count). Do NOT fall back to cv2.imdecode, which would happily
            # try to allocate it and exhaust RAM.
            log.warning("Rejecting %s: image exceeds Pillow's decompression-bomb limit", file_path)
            return None
        except Exception:
            log.warning("PIL image decode failed for %s", file_path, exc_info=True)
            pass

        # Step 4: Fallback — cv2.imdecode for edge cases PIL can't handle
        # NOTE: This path does NOT apply EXIF rotation, but it's a rare fallback
        img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is not None and max_decode_dim:
            h, w = img.shape[:2]
            if max(h, w) > max_decode_dim:
                scale = max_decode_dim / max(h, w)
                img = cv2.resize(
                    img,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
        return img

    except (OSError, ValueError):
        # File doesn't exist, permission denied, or invalid data
        return None


def _upright_size(image_path: str) -> Optional[Tuple[int, int]]:
    """
    (width, height) of a photo as it is displayed, read from its header without decoding it.

    None if only decoding can tell: Camera RAW files (we use their embedded preview) and files
    that Pillow cannot open.
    """
    if os.path.splitext(image_path)[1].lower() in _RAW_EXTENSIONS:
        return None
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            sideways = img.getexif().get(0x0112) in (5, 6, 7, 8)  # EXIF orientation
    except Exception:
        return None
    return (height, width) if sideways else (width, height)


def generate_thumbnail(
    image_path: str,
    thumbs_dir: Path,
    image_id: int,
) -> Optional[Tuple[str, int, int]]:
    """
    Create a thumbnail for a single image.

    Args:
        image_path: Full path to the original image file.
        thumbs_dir: Directory where thumbnails are saved.
        image_id:   Database row ID (used to name the thumbnail file).

    Returns:
        A tuple of (thumb_path, original_width, original_height) on success,
        or None if the image couldn't be read.

    HOW THE RESIZE WORKS:
    Original: 4000×3000 (landscape photo)
    Max: 256
    Scale = 256 / 4000 = 0.064
    New size = 4000 × 0.064 = 256, 3000 × 0.064 = 192
    Result: 256×192 thumbnail (fits in 256×256 box, aspect ratio preserved)

    Original: 1080×1920 (portrait phone photo)
    Scale = 256 / 1920 = 0.133
    New size = 1080 × 0.133 = 144, 1920 × 0.133 = 256
    Result: 144×256 thumbnail
    """
    # A JPEG can be decoded at a fraction of its size, which is several times faster. That is
    # enough for a thumbnail, as long as the header tells us the original dimensions.
    size = _upright_size(image_path)
    img = _read_image_safe(image_path, max_decode_dim=2 * THUMB_MAX if size else None)
    if img is None:
        return None

    orig_w, orig_h = size or (img.shape[1], img.shape[0])
    # shape is (height, width, channels) — note height comes FIRST!
    # This is because images are stored as 2D arrays of rows (height) × columns (width).

    height, width = img.shape[:2]
    if height == 0 or width == 0:
        return None  # Degenerate image

    # Calculate scale factor to fit within THUMB_MAX × THUMB_MAX
    scale = THUMB_MAX / max(height, width)

    if scale < 1.0:
        # Image is bigger than 256px → shrink it
        # Clamp to >= 1 px: an extreme panorama (e.g. 10000x20) would otherwise round a
        # side down to 0 and make cv2.resize raise.
        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))
        # cv2.INTER_AREA is the best interpolation method for shrinking.
        # It averages pixels together (anti-aliasing), avoiding jagged edges.
        # Other methods (INTER_LINEAR, INTER_NEAREST) look worse when downscaling.
        thumb = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        # Image is already small enough → use as-is
        thumb = img

    # Create thumbs directory if it doesn't exist
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # Name the thumbnail by its database ID: "00001.jpg", "00002.jpg", etc.
    # Zero-padded to 6 digits so they sort correctly in file explorers.
    thumb_filename = f"{image_id:06d}.jpg"
    thumb_path = thumbs_dir / thumb_filename

    # Save as JPEG with our chosen quality
    # cv2.imencode returns (success_bool, encoded_bytes)
    success, encoded = cv2.imencode(
        ".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, THUMB_QUALITY]
    )

    if not success:
        return None

    # Write bytes to disk (handles Unicode paths, unlike cv2.imwrite)
    encoded.tofile(str(thumb_path))

    return str(thumb_path), orig_w, orig_h


def is_same_picture(old: np.ndarray, new: np.ndarray) -> bool:
    """
    True if two thumbnails show the same picture, so that faces found in one fit the other.

    Compares the pattern of light and dark, which survives re-saving, brightness changes and
    black-and-white filters, but not rotating, cropping or replacing the photo.
    """
    new = cv2.resize(new, (old.shape[1], old.shape[0]), interpolation=cv2.INTER_AREA)
    old, new = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (old, new))
    # For images of equal size this is a single number: 1.0 = same pattern, 0 = unrelated
    return float(cv2.matchTemplate(new, old, cv2.TM_CCOEFF_NORMED)[0, 0]) > 0.9


def read_taken_at(image_path: str, mtime: float) -> Optional[str]:
    """
    When the photo was taken, as sortable text ("2024-05-01 13:22:05").

    Uses the date the camera wrote into the file. Photos without one (screenshots, images sent
    through messengers, some RAW formats) get their file date, mtime. Returns None if the file
    can't be opened right now, so that the caller can try again later.
    """
    try:
        with open(image_path, "rb") as f:
            try:
                with Image.open(f) as img:  # reads the header only, does not decode the photo
                    exif = img.getexif().get_ifd(0x8769)
            except Exception:  # damaged metadata raises almost anything
                log.debug("No readable metadata in %s", image_path, exc_info=True)
                exif = {}
    except OSError:
        return None

    for tag in (36867, 36868):  # DateTimeOriginal, DateTimeDigitized
        try:
            taken = datetime.strptime(str(exif.get(tag))[:19], "%Y:%m:%d %H:%M:%S")
        except ValueError:  # absent, blank, or "0000:00:00 00:00:00" from an unset camera clock
            continue
        return taken.isoformat(" ")
    try:
        return datetime.fromtimestamp(int(mtime)).isoformat(" ")
    except (OSError, OverflowError, ValueError):
        return None


def compute_sha256(file_path: str) -> Optional[str]:
    """
    Compute the SHA-256 hash of a file.

    WHY WE HASH FILES:
    If the user moves "beach.jpg" from D:\\Photos to D:\\Backup\\Photos,
    the PATH changes but the FILE CONTENT is identical. The SHA-256 hash
    of the content stays the same, so we can detect: "this is the same file,
    just in a new location" — and reattach all its face data instead of
    re-processing.

    WHAT IS SHA-256?
    It's a mathematical function that turns any amount of data into a fixed
    64-character string. Like a fingerprint for files:
    - Same content → always the same hash
    - Even 1 bit different → completely different hash
    - Practically impossible for two different files to have the same hash

    We read the file in 64 KB chunks to avoid loading huge files entirely
    into memory.
    """
    try:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:  # "rb" = read binary
            while True:
                chunk = f.read(65536)  # 64 KB at a time
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()  # Returns a 64-character hex string
    except OSError:
        return None
