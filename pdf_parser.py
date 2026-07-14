import re
import fitz  # PyMuPDF


class LeaseChunk:
    def __init__(self, text: str, page: int, section_title: str = ""):
        self.text = text
        self.page = page
        self.section_title = section_title

    def to_dict(self):
        return {"text": self.text, "page": self.page, "section_title": self.section_title}


# Common lease section heading patterns (numbered articles/sections)
SECTION_HEADING_RE = re.compile(
    r"^\s*(ARTICLE|SECTION|Article|Section)\s+[\dIVXLC]+[\.\:]?\s*(.*)$"
)


def is_scanned_page(page: "fitz.Page") -> bool:
    """Heuristic: a page with ~no extractable text is probably a scanned image."""
    text = page.get_text().strip()
    return len(text) < 20


def extract_chunks(pdf_path: str) -> list[LeaseChunk]:
    """
    Returns a list of LeaseChunk objects, one per detected section (or per page
    if no section headings are found), each carrying its page number.
    """
    doc = fitz.open(pdf_path)
    chunks: list[LeaseChunk] = []
    current_section = "Preamble"
    buffer = []
    buffer_page = 1

    scanned_pages = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_num = page_index + 1

        if is_scanned_page(page):
            scanned_pages.append(page_num)
           

        text = page.get_text()
        lines = text.split("\n")

        for line in lines:
            match = SECTION_HEADING_RE.match(line.strip())
            if match:
                # flush current buffer as a chunk before starting a new section
                if buffer:
                    chunks.append(LeaseChunk("\n".join(buffer), buffer_page, current_section))
                    buffer = []
                current_section = line.strip()
                buffer_page = page_num
            else:
                if not buffer:
                    buffer_page = page_num
                buffer.append(line)

    if buffer:
        chunks.append(LeaseChunk("\n".join(buffer), buffer_page, current_section))

    doc.close()

    # Merge tiny/empty chunks into neighbors to avoid noise
    cleaned = [c for c in chunks if len(c.text.strip()) > 10]

    if scanned_pages:
        cleaned.append(
            LeaseChunk(
                text=f"[NOTE: pages {scanned_pages} appear to be scanned images and were "
                     f"not text-extracted. Plug in OCR in pdf_parser.py to support these.]",
                page=scanned_pages[0],
                section_title="OCR Needed",
            )
        )

    return cleaned


def full_text_with_pages(pdf_path: str) -> str:
    """Convenience: full document text with inline page markers, useful for
    quick single-pass extraction on shorter leases."""
    doc = fitz.open(pdf_path)
    parts = []
    for i in range(len(doc)):
        parts.append(f"\n--- PAGE {i + 1} ---\n{doc[i].get_text()}")
    doc.close()
    return "".join(parts)
