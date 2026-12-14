"""Bounded PDF extraction, optional OCR, and page-aware text chunking."""
from __future__ import annotations
import hashlib
import io
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from pypdf import PdfReader

MAX_BYTES = 10 * 1024 * 1024
MAX_PAGES = 30
MAX_TEXT = 150_000
MAX_OCR_PAGES = 12
MAX_PIXELS = 8_000_000

@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    page: int
    digest: str = ''
    ocr: bool = False

    def label(self) -> str:
        suffix = f' [{self.digest[:8]}]' if self.digest else ''
        return f'{self.source}{suffix}, page {self.page}'


def read_pdf(file: str | Path | BinaryIO | bytes) -> bytes:
    if isinstance(file, bytes):
        data = file
    elif isinstance(file, (str, Path)):
        with open(file, 'rb') as f:
            data = f.read(MAX_BYTES + 1)
    else:
        file.seek(0)
        data = file.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES or not data.startswith(b'%PDF-'):
        raise ValueError('Choose a valid PDF of at most 10 MB.')
    return data


def clean(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def _ocr(data: bytes, page_index: int) -> str:
    import math
    import pypdfium2 as pdfium
    import pytesseract
    from PIL import Image
    if os.getenv('TESSERACT_CMD'):
        pytesseract.pytesseract.tesseract_cmd = os.environ['TESSERACT_CMD']
    doc = pdfium.PdfDocument(data)
    try:
        page = doc[page_index]
        try:
            w, h = page.get_size()
            if not all(math.isfinite(x) and x > 0 for x in (w,h)):
                raise ValueError('Invalid PDF page dimensions.')
            scale = min(2.5, math.sqrt(MAX_PIXELS / (w*h)))
            if scale < 0.5:
                raise ValueError('Page too large for OCR.')
            bmp = page.render(scale=scale)
            try:
                image = bmp.to_pil().convert('RGB')
                if image.width * image.height > MAX_PIXELS + 10000:
                    raise ValueError('OCR image exceeds limit.')
                return clean(pytesseract.image_to_string(image, lang='eng', timeout=25))
            finally:
                bmp.close()
        finally:
            page.close()
    finally:
        doc.close()


def extract_pages(file, enable_ocr=False) -> list[tuple[str, bool]]:
    data = read_pdf(file)
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            raise ValueError('Encrypted PDFs are not supported.')
        if len(reader.pages) > MAX_PAGES:
            raise ValueError('Maximum 30 pages per PDF.')
        pages = []
        total = ocr_count = 0
        for idx, page in enumerate(reader.pages):
            text = clean(page.extract_text() or '')
            used_ocr = False
            if len(text) < 20 and enable_ocr:
                ocr_count += 1
                if ocr_count > MAX_OCR_PAGES:
                    raise ValueError('Maximum 12 OCR pages per PDF.')
                text = _ocr(data, idx)
                used_ocr = True
            total += len(text)
            if total > MAX_TEXT:
                raise ValueError('Extracted document text exceeds 150,000 characters.')
            pages.append((text, used_ocr))
        return pages
    except ValueError:
        raise
    except Exception:
        raise ValueError('PDF extraction failed. For scans, install Tesseract and enable OCR.') from None


def split_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    if not 200 <= chunk_size <= 1500 or not 0 <= overlap < chunk_size // 2:
        raise ValueError('Chunk size must be 200–1500 and overlap less than half.')
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            cut = text.rfind(' ', start + chunk_size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def load_pdf(file, source: str, chunk_size: int = 1000, overlap: int = 200, enable_ocr=False) -> list[Chunk]:
    data = read_pdf(file)
    digest = hashlib.sha256(data).hexdigest()
    name = re.sub(r'[^a-zA-Z0-9._ -]', '_', source.replace('\\','/').split('/')[-1])[:100] or 'document.pdf'
    chunks = [Chunk(piece, name, idx, digest, scanned)
              for idx, (text, scanned) in enumerate(extract_pages(data, enable_ocr), 1)
              for piece in split_text(text, chunk_size, overlap)]
    if not chunks:
        raise ValueError('No readable text. Enable OCR for scanned PDFs.')
    return chunks
