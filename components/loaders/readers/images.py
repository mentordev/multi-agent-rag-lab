"""Image readers (Phase 2): describe | ocr | skip via image_mode."""

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".tiff"}


def _read_image_ocr_file(filepath: str) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as e:
        raise RuntimeError(
            "OCR requires pytesseract and Pillow (pip install pytesseract pillow)"
        ) from e
    try:
        # Image.open reads the first frame for animated GIFs.
        with Image.open(filepath) as img:
            return pytesseract.image_to_string(img)
    except pytesseract.TesseractNotFoundError as e:
        raise RuntimeError(
            "Tesseract OCR binary not found. Install: "
            "Windows: UB Mannheim build from GitHub (add to PATH); "
            "Linux: apt install tesseract-ocr; "
            "macOS: brew install tesseract"
        ) from e


def read_image_file(filepath: str, image_mode: str = "skip", describe_fn=None) -> str:
    if image_mode == "skip":
        return ""
    if image_mode == "describe":
        if describe_fn is None:
            raise RuntimeError("image_mode: describe requires a vision-capable LLM")
        return describe_fn(str(filepath)) or ""
    if image_mode == "ocr":
        return _read_image_ocr_file(filepath)
    raise ValueError(f"Unknown image_mode: {image_mode}")
