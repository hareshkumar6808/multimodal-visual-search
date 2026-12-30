"""Bounded local attachment validation and extraction. Uploaded code is data, never executed."""

import warnings
import zipfile
from io import BytesIO
from pathlib import PurePath

from docx import Document
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TEXT = 160_000
MAX_PIXELS = 24_000_000
MAX_ATTACHMENTS = 6
TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".py",
    ".java",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".sql",
    ".html",
    ".css",
    ".json",
    ".xml",
    ".yaml",
    ".yml",
    ".rs",
    ".c",
    ".cpp",
    ".h",
    ".sh",
    ".go",
    ".rb",
    ".kt",
}
IMAGE_EXTENSIONS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP", ".gif": "GIF"}


def inspect_attachment(filename: str, mime: str, data: bytes) -> tuple[str, str, str, str]:
    """Return safe name, canonical MIME, extracted text, extraction status."""
    name = PurePath(filename.replace("\\", "/")).name.strip()
    if not name or name in {".", ".."} or len(name) > 200 or any(ord(c) < 32 for c in name):
        raise ValueError("Invalid filename")
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError("File must be between 1 byte and 20 MiB")
    extension = PurePath(name).suffix.lower()
    mime = mime.split(";")[0].lower()
    if extension in IMAGE_EXTENSIONS:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(data)) as image:
                    detected = image.format
                    if (
                        detected != IMAGE_EXTENSIONS[extension]
                        or image.width * image.height > MAX_PIXELS
                    ):
                        raise ValueError("Image format mismatch or image exceeds 24 megapixels")
                    image.verify()
                with Image.open(BytesIO(data)) as image:
                    image.seek(0)
                    image.load()
        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            raise ValueError("Malformed image") from exc
        canonical = Image.MIME[detected]
        if mime not in {canonical, "application/octet-stream", ""}:
            raise ValueError("Image MIME does not match its signature")
        return name, canonical, "", "image_ready"
    if extension == ".pdf":
        if mime not in {"application/pdf", "application/octet-stream", ""} or not data.startswith(
            b"%PDF-"
        ):
            raise ValueError("Invalid PDF MIME or signature")
        try:
            reader = PdfReader(BytesIO(data), strict=True)
            if reader.is_encrypted or len(reader.pages) > 200:
                raise ValueError("Encrypted PDFs and PDFs over 200 pages are not supported")
            parts = []
            count = 0
            for page in reader.pages:
                # Avoid expanding particularly large compressed page streams.
                contents = page.get_contents()
                if contents is not None and len(contents.get_data()) > 8 * 1024 * 1024:
                    raise ValueError("PDF page exceeds extraction limit")
                part = page.extract_text() or ""
                parts.append(part)
                count += len(part)
                if count >= MAX_TEXT:
                    break
            text = "\n".join(parts)
        except Exception as exc:
            raise ValueError("Invalid or unsupported PDF") from exc
        canonical = "application/pdf"
    elif extension == ".docx":
        canonical = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        if mime not in {canonical, "application/zip", "application/octet-stream", ""}:
            raise ValueError("DOCX MIME mismatch")
        try:
            with zipfile.ZipFile(BytesIO(data)) as archive:
                entries = archive.infolist()
                if len(entries) > 1000 or sum(e.file_size for e in entries) > 50 * 1024 * 1024:
                    raise ValueError("DOCX decompression limit exceeded")
                if not {"[Content_Types].xml", "word/document.xml"} <= set(archive.namelist()):
                    raise ValueError("Not a DOCX document")
            document = Document(BytesIO(data))
            lines = [p.text for p in document.paragraphs]
            lines += [
                " | ".join(cell.text for cell in row.cells)
                for table in document.tables
                for row in table.rows
            ]
            text = "\n".join(lines)
        except Exception as exc:
            raise ValueError("Invalid or unsupported DOCX") from exc
    elif extension in TEXT_EXTENSIONS:
        if mime and not (
            mime.startswith("text/")
            or mime
            in {
                "application/octet-stream",
                "application/json",
                "application/xml",
                "application/javascript",
                "application/x-sh",
                "application/x-python-code",
                "application/sql",
                "application/x-yaml",
                "application/csv",
                "application/vnd.ms-excel",
            }
        ):
            raise ValueError("Text file MIME mismatch")
        try:
            text = data.decode("utf-8-sig", errors="strict")
        except UnicodeError as exc:
            raise ValueError("Only UTF-8 text files are supported") from exc
        if any(ord(c) < 32 and c not in "\n\r\t\f" for c in text):
            raise ValueError("Binary content is not a text file")
        canonical = "text/csv" if extension == ".csv" else "text/plain"
    else:
        raise ValueError("Unsupported attachment type")
    status = "truncated" if len(text) > MAX_TEXT else "indexed" if text.strip() else "no_text"
    return name, canonical, text[:MAX_TEXT], status
