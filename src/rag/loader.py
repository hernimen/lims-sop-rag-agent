import logging
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from core.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _normalize_title_from_path(path: Path) -> str:
    return path.stem.replace("_", " ").replace("-", " ").strip().lower()


def _infer_source_category(source_dir: Path, source_file: Path) -> str:
    source_dir_name = source_dir.name.lower()
    source_name = source_file.name.lower()

    if "sop" in source_dir_name or "sop" in source_name:
        return "sop"
    if "equipment" in source_dir_name or "manual" in source_name:
        return "equipment_manual"
    return "other"


# Bullets and list numbers start a new block: "•", "-", "1.", "2)", "a)".
_MARKER = r"(?:[\u2022\u25cf\u25aa\u25e6*-]|\(?\d{1,2}[.)]|\(?[a-z][.)])"
_LIST_START = re.compile(rf"^{_MARKER}(?:\s|$)")
_MARKER_ONLY = re.compile(rf"^{_MARKER}$")
# "4. Title" or "4.2 Title"; a bare "89 Text" is a footnote or page number.
_NUMBERED_HEADING = re.compile(r"^\d{1,2}(?:\.\d+)+\.?\s+[A-Z][^.!?]*$|^\d{1,2}\.\s+[A-Z][^.!?]*$")
# A wrapped sentence, not a heading, ends in "... caused by" / "... of the".
_TRAILING_FUNCTION_WORDS = {
    "a",
    "an",
    "and",
    "by",
    "for",
    "in",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}
_TOC_LINE = re.compile(r"\.{4,}\s*\d+\s*$")
# A numeric range broken over lines by the PDF ("5\n-\n10" -> "5-10").
_SPLIT_RANGE = re.compile(r"(\d)[ \t]*((?:\n[ \t]*)*)([-\u2013])[ \t]*((?:\n[ \t]*)*)(\d)")
_MIDWORD_BREAK = re.compile(r"(?<=[a-z])\n(?=[a-z])")
_SOFT_BREAK = re.compile(r"[a-z] \n[a-z]")


def has_midword_breaks(pages: list[str]) -> bool:
    """True when a file breaks lines inside words ("c\noarse"), not between them.

    Some PDFs wrap with "word \nword" and rarely use a bare newline between two
    letters; others put bare newlines mid-word. Decide per file, so joining
    never glues two real words together in the first kind.
    """
    text = "\n".join(pages)
    midword = len(_MIDWORD_BREAK.findall(text))
    return midword >= 20 and midword * 4 >= len(_SOFT_BREAK.findall(text))


def _line_key(line: str) -> str:
    return re.sub(r"[\d\s]+", " ", line).strip().lower()


def find_repeated_lines(pages: list[str], min_share: float = 0.3) -> set[str]:
    """Running headers and footers: lines (ignoring page numbers) on many pages."""
    if len(pages) < 5:
        return set()
    counts: dict[str, int] = {}
    for page in pages:
        for key in {_line_key(line) for line in page.splitlines()}:
            if len(key) >= 4:
                counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count >= min_share * len(pages)}


def is_heading(line: str) -> bool:
    """Short ALL-CAPS or numbered lines ("HAEMOCYTOMETER", "4.2 Large Spills")."""
    if not 3 <= len(line) <= 70 or line[-1] in ".,;:":
        return False
    letters = [char for char in line if char.isalpha()]
    if len(letters) < 3:
        return False
    if _NUMBERED_HEADING.match(line):
        words = line.split()
        return len(words) <= 6 and words[-1].lower() not in _TRAILING_FUNCTION_WORDS
    if any(char.isdigit() for char in line):  # document codes, page headers
        return False
    return line.upper() == line and len(letters) >= 5  # not table cells like "BSL"


def is_toc_page(text: str) -> bool:
    """Tables of contents match every query term and answer none."""
    return sum(1 for line in text.splitlines() if _TOC_LINE.search(line)) >= 5


def clean_page_text(
    text: str, join_midword: bool = False, drop_lines: set[str] | None = None
) -> str:
    """Undo PDF line wrapping: one line per paragraph, list item or heading."""
    text = text.replace("\r", "").replace("\xa0", " ")
    if drop_lines:
        text = "\n".join(line for line in text.split("\n") if _line_key(line) not in drop_lines)
    text = _SPLIT_RANGE.sub(
        lambda m: (
            m.group(1) + m.group(3) + m.group(5) if "\n" in m.group(2) + m.group(4) else m.group(0)
        ),
        text,
    )
    if join_midword:
        text = _MIDWORD_BREAK.sub("", text)

    blocks: list[str] = []
    for raw_line in text.split("\n"):
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        if blocks and _MARKER_ONLY.match(blocks[-1]):
            blocks[-1] += " " + line
        elif not blocks or _LIST_START.match(line) or is_heading(line) or is_heading(blocks[-1]):
            blocks.append(line)
        else:
            blocks[-1] += " " + line
    return "\n".join(blocks)


def split_into_sections(text: str) -> list[tuple[str | None, str]]:
    """Group a page's cleaned blocks under the heading above them.

    Headings are not carried over to the next page: in these PDFs a missed
    heading would label the following pages with the wrong section.
    """
    current_section: str | None = None
    sections: list[tuple[str | None, str]] = []
    body: list[str] = []
    for block in text.split("\n"):
        if is_heading(block):
            if body:
                sections.append((current_section, "\n".join(body)))
            current_section, body = block, []
        else:
            body.append(block)
    if body:
        sections.append((current_section, "\n".join(body)))
    return sections


def enrich_document_metadata(
    doc: Document,
    source_dir: Path,
    source_file: Path,
) -> Document:
    source_name = source_file.name
    stem = source_file.stem
    doc_type = source_dir.name
    title = _normalize_title_from_path(source_file)

    metadata = dict(doc.metadata or {})
    page_start = metadata.get("page") or metadata.get("page_start") or 1
    page_end = metadata.get("page_end") or page_start

    metadata.update(
        {
            "source": str(source_file),
            "source_path": str(source_file),
            "source_name": source_name,
            "source_category": _infer_source_category(source_dir, source_file),
            "document_id": stem,
            "doc_type": doc_type,
            "title": title,
            "page_start": int(page_start),
            "page_end": int(page_end),
        }
    )
    doc.metadata = metadata
    return doc


def _load_pdf_chunks(
    source_dir: Path, source_file: Path, splitter: RecursiveCharacterTextSplitter
) -> list[Document]:
    raw_pages = [page.extract_text() or "" for page in PdfReader(str(source_file)).pages]
    join_midword = has_midword_breaks(raw_pages)
    repeated = find_repeated_lines(raw_pages)
    title = _normalize_title_from_path(source_file)

    chunks: list[Document] = []
    seen: set[str] = set()  # some PDFs repeat whole pages (one SOP copy per PI)
    for page_index, raw_text in enumerate(raw_pages, start=1):
        text = clean_page_text(raw_text, join_midword, repeated)
        if not text or is_toc_page(text):
            continue
        for section_title, body in split_into_sections(text):
            for piece in splitter.split_text(body):
                key = " ".join(piece.lower().split())
                if key in seen:
                    continue
                seen.add(key)
                # The header gives search and reranking the context a short
                # passage lacks ("6 inches clearance" -> which equipment).
                header = f"{title} — {section_title}" if section_title else title
                doc = Document(
                    page_content=f"{header}\n{piece}",
                    metadata={"page": page_index, "section_title": section_title or title},
                )
                chunks.append(enrich_document_metadata(doc, source_dir, source_file))
    return chunks


def load_and_split_docs(settings: Settings | None = None) -> list[Document]:
    settings = settings or get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n", ". ", "; ", ", ", " ", ""],
        keep_separator="end",
    )

    chunks: list[Document] = []
    for raw_dir in settings.sops_source_dirs:
        source_dir = Path(raw_dir)
        if not source_dir.exists():
            logger.warning("sops.source_dir_missing path=%s", source_dir)
            continue
        for source_file in sorted(source_dir.glob("**/*.pdf")):
            try:
                chunks.extend(_load_pdf_chunks(source_dir, source_file, splitter))
            except Exception:
                logger.warning("sops.pdf_load_failed path=%s", source_file, exc_info=True)

    logger.info("sops.loaded chunks=%d", len(chunks))
    return chunks
