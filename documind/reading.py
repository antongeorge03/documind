"""Files to text to chunks."""

import io

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

MAX_PAGES = 1000
# Splits at paragraphs if it can, then sentences, then words. The overlap keeps a fact that
# sits on a boundary whole in at least one chunk.
_split = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150, separators=["\n\n", "\n", ". ", " ", ""])


class Unreadable(Exception):
    """The message is shown to the user."""


def read(name: str, data: bytes) -> list[tuple[int, str]]:
    """Returns (page, text) chunks. Text files count as one page."""
    if name.lower().endswith(".pdf"):
        try:
            pdf = PdfReader(io.BytesIO(data))
            if len(pdf.pages) > MAX_PAGES:
                raise Unreadable(f"PDFs can have at most {MAX_PAGES} pages")
            pages = [p.extract_text() or "" for p in pdf.pages]
        except Unreadable:
            raise
        except Exception as e:  # pypdf raises many kinds of error on damaged files
            raise Unreadable("this PDF is damaged or protected by a password") from e
    elif name.lower().endswith((".txt", ".md")):
        try:
            pages = [data.decode("utf-8-sig")]
        except UnicodeDecodeError as e:
            raise Unreadable("text files must be saved as UTF-8") from e
    else:
        raise Unreadable("only .pdf, .txt and .md files are supported")
    chunks = [(n, c) for n, text in enumerate(pages, 1)
              for c in _split.split_text(text.replace("\x00", "")) if c.strip()]
    if not chunks:
        raise Unreadable("no text found; scanned pages need text recognition first")
    return chunks
