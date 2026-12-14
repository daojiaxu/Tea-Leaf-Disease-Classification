"""Read-only image checks for the dataset audit."""
import hashlib
import io
import warnings

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".tiff",
                    ".tif", ".gif", ".heic", ".heif", ".avif", ".ppm", ".pgm"}
POSITIONS = np.arange(32) + 0.5
BASIS = np.cos(np.pi / 32 * np.arange(8)[:, None] * POSITIONS)
BASIS[0] /= np.sqrt(2)


def fingerprint(image):
    """64-bit DCT pHash, with EXIF orientation normalized and DC excluded."""
    gray = ImageOps.exif_transpose(image).convert("L")
    pixels = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS))
    low = (BASIS @ pixels @ BASIS.T).ravel()
    bits = low > np.median(low[1:])
    bits[0] = False
    return np.packbits(bits).tobytes().hex()


def inspect_image(path):
    result = dict(bytes="", sha256="", phash="", format="", width="", height="",
                  mode="", error="", anomalies="")
    # I/O errors abort the audit rather than treating an inaccessible file as corrupt.
    contents = path.read_bytes()
    result.update(bytes=len(contents), sha256=hashlib.sha256(contents).hexdigest())
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Image.open(io.BytesIO(contents)) as image:
                result.update(format=image.format, width=image.width,
                              height=image.height, mode=image.mode)
                image.verify()
            with Image.open(io.BytesIO(contents)) as image:
                for frame in range(getattr(image, "n_frames", 1)):
                    image.seek(frame)
                    image.load()
                image.seek(0)
                result["phash"] = fingerprint(image)
            anomalies = [str(item.message) for item in caught]
        if min(result["width"], result["height"]) < 32:
            anomalies.append("side_under_32px")
        if max(result["width"], result["height"]) > 4 * min(result["width"], result["height"]):
            anomalies.append("aspect_ratio_over_4")
        expected = Image.registered_extensions().get(path.suffix.lower())
        if expected and expected != result["format"]:
            anomalies.append("extension_format_mismatch")
        result["anomalies"] = " | ".join(anomalies)
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def phash_neighbors(hashes, distance):
    """Yield each unordered pair at or below the Hamming threshold once."""
    if not 0 <= distance <= 8:
        raise ValueError("phash_distance must be between 0 and 8")
    bands = distance + 1
    indices = [{} for _ in range(bands)]
    for value in sorted(set(hashes)):
        candidates = set()
        for band, index in enumerate(indices):
            start, end = band * 64 // bands, (band + 1) * 64 // bands
            key = (value >> start) & ((1 << (end - start)) - 1)
            bucket = index.setdefault(key, [])
            candidates.update(bucket)
            bucket.append(value)
        for other in sorted(candidates):
            delta = (value ^ other).bit_count()
            if delta <= distance:
                yield other, value, delta
