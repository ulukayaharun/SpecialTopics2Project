"""CV (PDF/DOCX/TXT) and job-posting parsers that return sectioned plain text."""
import io
import re
import unicodedata
from pathlib import Path

SECTION_HEADINGS = {
    "summary": r"summary|profile|professional summary|about me|objective|career objective|özet|profil|hakkımda|kariyer hedefi",
    "experience": r"experience|work experience|professional experience|employment|work history|internships?|deneyim|iş deneyimi|tecrübe|stajlar|staj",
    "education": r"education|academic background|qualifications|eğitim|öğrenim",
    "skills": r"skills|technical skills|core skills|competencies|tools|technologies|beceriler|yetenekler|yetkinlikler|teknik beceriler",
    "projects": r"projects|selected projects|portfolio|academic projects|projeler",
    "certifications": r"certifications?|licen[cs]es|courses|training|sertifikalar|kurslar",
}
HEADING = re.compile(
    r"^\s*(?:#+\s*)?(" + "|".join(f"(?P<{name}>{pattern})" for name, pattern in SECTION_HEADINGS.items())
    + r")\s*(?:[:\-–|]\s*(?P<rest>.*))?$", re.IGNORECASE)


def clean(text):
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +\n", "\n", text)  # lines that only hold spaces count as blank lines
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def read_document(source, filename=None):
    """Read text from a path or raw bytes. The extension decides the format."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data, filename = path.read_bytes(), filename or path.name
    else:
        data = source
    suffix = Path(filename or "cv.txt").suffix.lower()
    try:
        text = clean(_extract_text(data, suffix))
    except (ValueError, ImportError):
        raise
    except Exception as failure:  # pypdf and python-docx raise many unrelated types for damaged files
        raise ValueError(f"The {suffix[1:].upper()} file could not be read; it may be damaged, password-protected "
                         f"or saved with the wrong extension ({type(failure).__name__})") from failure
    if not text:
        raise ValueError("No text could be extracted from the document (scanned PDFs need OCR)")
    return text


def _extract_text(data, suffix):
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        from docx import Document

        document = Document(io.BytesIO(data))
        lines = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(lines)
    if suffix in (".txt", ".md", ""):
        if data.startswith((b"%PDF-", b"PK\x03\x04")):
            raise ValueError("This is a PDF or DOCX file saved with a text extension; rename it and upload it again")
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"Unsupported CV format: {suffix} (use PDF, DOCX or TXT)")


def split_cv_sections(text):
    """Split a CV into the schema's cv_section names. Lines before any heading go to 'other'."""
    sections, current = {}, "other"
    for line in clean(text).split("\n"):
        stripped = line.strip()
        match = HEADING.match(stripped)
        if match:
            current = next(name for name in SECTION_HEADINGS if match.group(name))
            rest = (match.group("rest") or "").strip()
            if rest:
                sections.setdefault(current, []).append(rest)
            continue
        if stripped:
            sections.setdefault(current, []).append(stripped)
    return {name: "\n".join(lines) for name, lines in sections.items()}


def bullets(section_text):
    """Individual lines of a section without bullet characters."""
    return [re.sub(r"^[\-•*·▪◦]\s*", "", line).strip()
            for line in (section_text or "").split("\n") if len(line.strip()) > 3]


def work_items(section_text):
    """Achievement lines only: when a section uses bullets, employer and date lines are left out."""
    lines = [line for line in (section_text or "").split("\n") if re.match(r"^\s*[\-•*·▪◦]\s*\S", line)]
    return bullets("\n".join(lines) if lines else section_text)


def parse_job(text):
    """Return the posting's title and cleaned text."""
    text = clean(text)
    if not text:
        raise ValueError("The job posting is empty")
    title = None
    for pattern in (r"(?im)^\s*(?:role|title|position|job title|pozisyon|rol|unvan|iş unvanı)\s*:\s*(.+?)(?:\.\s|$)",):
        match = re.search(pattern, text)
        if match:
            title = match.group(1).strip()
    if title is None:
        first = next(line for line in text.split("\n") if line.strip())
        title = first.strip() if len(first.split()) <= 12 else "Target role"
    return {"title": title.strip(" .:-"), "text": text}
