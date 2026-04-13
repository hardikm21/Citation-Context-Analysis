import re
import sys
import os
import urllib.request
import pdfplumber


def download_pdf(url: str, save_path: str = "paper.pdf") -> str:
    """Download PDF from a URL and save locally."""
    print(f"Downloading PDF from: {url}")
    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as response:
        with open(save_path, "wb") as f:
            f.write(response.read())
    print(f"Saved to: {save_path}")
    return save_path


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract text using pdfplumber, which handles multi-column layouts
    much better than PyMuPDF's get_text().
    """
    full_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text.append(text)
    return "\n".join(full_text)


def find_references_section(text: str) -> tuple[str, str]:
    """
    Split the document into body text and references section.
    Returns (body_text, references_text).
    """
    # Common section headers for references
    ref_headers = [
        r"\bReferences\b",
        r"\bBibliography\b",
        r"\bWorks Cited\b",
        r"\bLiterature Cited\b",
    ]
    pattern = "(" + "|".join(ref_headers) + ")"
    parts = re.split(pattern, text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) >= 3:
        return parts[0], parts[1] + parts[2]
    return text, ""


def extract_inline_citations(text: str) -> list[str]:
    """
    Extract sentences from body text that contain inline citations.
    """
    # Normalize whitespace but preserve sentence boundaries
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"\s+", " ", text)

    # Split into sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)

    # Citation patterns
    patterns = [
        r"\([A-Za-z][A-Za-z ,\.&\-']+,\s*\d{4}[a-z]?\)",          # (Smith et al., 2019)
        r"\(\s*\d{4}\s*\)",                                           # (2019) alone
        r"\[\d+(?:[,\s]*\d+)*\]",                                    # [1] or [1,2,3]
        r"[A-Z][A-Za-z'\-]+(?:\s+et\s+al\.|\s+and\s+[A-Z][A-Za-z'\-]+)?\s+\(\d{4}[a-z]?\)",  # Smith et al. (2019)
        r"[A-Z][A-Za-z'\-]+\s+(?:&|and)\s+[A-Z][A-Za-z'\-]+\s+\(\d{4}[a-z]?\)",              # Smith & Jones (2020)
    ]
    combined = re.compile("|".join(patterns))

    results = []
    seen = set()
    for s in sentences:
        s = s.strip()
        if combined.search(s) and s not in seen:
            results.append(s)
            seen.add(s)
    return results


def extract_reference_entries(ref_text: str) -> list[str]:
    """
    Extract individual reference list entries from the References section.
    Handles both numbered [1] and author-year styles.
    """
    entries = []
    seen = set()

    # Split on numbered entries like [1], [2], etc.
    numbered = re.split(r"(?=\[\d+\])", ref_text)
    for chunk in numbered:
        chunk = re.sub(r"\s+", " ", chunk).strip()
        if len(chunk) > 20 and chunk not in seen:
            entries.append(chunk)
            seen.add(chunk)

    # If no numbered entries found, try splitting on author-year entries
    if len(entries) <= 1:
        lines = ref_text.split("\n")
        buffer = []
        for line in lines:
            line = line.strip()
            if not line:
                if buffer:
                    entry = " ".join(buffer).strip()
                    if len(entry) > 20 and entry not in seen:
                        entries.append(entry)
                        seen.add(entry)
                    buffer = []
            else:
                buffer.append(line)
        if buffer:
            entry = " ".join(buffer).strip()
            if len(entry) > 20 and entry not in seen:
                entries.append(entry)

    return entries


def main():
    # -------------------------------------------------------
    # CONFIG: Set your PDF source here
    # -------------------------------------------------------
    # Option A: URL to a research paper PDF
    # source = "https://arxiv.org/pdf/2310.06825"

    # Option B: Local file path
    # source = "/path/to/your/paper.pdf"

    # Read from command-line argument if provided
    if len(sys.argv) > 1:
        source = sys.argv[1]
    else:
        print("Usage: python extract_citation.py <pdf_url_or_path>")
        print("Example: python extract_citation.py https://arxiv.org/pdf/2310.06825")
        sys.exit(1)

    # -------------------------------------------------------
    # STEP 1: Get the PDF
    # -------------------------------------------------------
    if source.startswith("http://") or source.startswith("https://"):
        pdf_path = download_pdf(source)
    elif os.path.isfile(source):
        pdf_path = source
        print(f"Using local file: {pdf_path}")
    else:
        print(f"Error: '{source}' is not a valid URL or existing file path.")
        sys.exit(1)

    # -------------------------------------------------------
    # STEP 2: Extract text
    # -------------------------------------------------------
    print("Extracting text from PDF...")
    full_text = extract_text_from_pdf(pdf_path)

    if not full_text.strip():
        print("Warning: No text extracted. The PDF may be scanned/image-based.")
        sys.exit(1)

    # -------------------------------------------------------
    # STEP 3: Split body vs references section
    # -------------------------------------------------------
    body_text, ref_text = find_references_section(full_text)

    # -------------------------------------------------------
    # STEP 4: Extract inline citations from body
    # -------------------------------------------------------
    print("Finding inline citations in body text...")
    inline_citations = extract_inline_citations(body_text)

    # -------------------------------------------------------
    # STEP 5: Extract reference list entries
    # -------------------------------------------------------
    print("Extracting reference list entries...")
    reference_entries = extract_reference_entries(ref_text) if ref_text else []

    # -------------------------------------------------------
    # STEP 6: Output results
    # -------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"INLINE CITATION SENTENCES: {len(inline_citations)}")
    print("=" * 60)
    for i, s in enumerate(inline_citations[:10], 1):
        print(f"\n[{i}] {s}")

    print("\n" + "=" * 60)
    print(f"REFERENCE LIST ENTRIES: {len(reference_entries)}")
    print("=" * 60)
    for i, entry in enumerate(reference_entries[:10], 1):
        print(f"\n[{i}] {entry}")

    if not inline_citations and not reference_entries:
        print("\nNo citations found. Possible reasons:")
        print("  - The PDF uses image-based text (scanned paper)")
        print("  - Citation format not covered by current patterns")
        print("  - Text extraction failed for this PDF layout")


if __name__ == "__main__":
    main()