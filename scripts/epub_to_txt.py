#!/usr/bin/env python3
"""Convert epub files to clean plain text for HOLLER corpus ingestion.

Usage:
    python epub_to_txt.py <input.epub> <output.txt>
    python epub_to_txt.py <input_dir/> <output_dir/>

Strips front/back matter, copyright pages, ToC, and HTML formatting.
Produces double-newline-separated paragraphs suitable for holler-corpus ingest.
"""

import sys
import re
import warnings
from pathlib import Path
from ebooklib import epub
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="ebooklib")

# Filename patterns for non-content epub sections
SKIP_FILENAME_PATTERNS = [
    re.compile(r'(?i)(nav|toc|contents)'),
    re.compile(r'(?i)(cop|copyright)'),
    re.compile(r'(?i)(ded|dedication)'),
    re.compile(r'(?i)(ack|acknowledgment)'),
    re.compile(r'(?i)(cre|credits?)'),
    re.compile(r'(?i)(ata|about.the.author)'),
    re.compile(r'(?i)(cvi|cover)'),
    re.compile(r'(?i)(adc|ad[_\-]card)'),
    re.compile(r'(?i)(tp|title.?page)'),
    re.compile(r'(?i)next.?reads'),
    re.compile(r'(?i)also.?by'),
    re.compile(r'(?i)praise'),
    re.compile(r'(?i)index'),
    re.compile(r'(?i)bibliography'),
    re.compile(r'(?i)endnotes?$'),
    re.compile(r'(?i)footnotes?$'),
]

# Content patterns that indicate boilerplate text
BOILERPLATE_PATTERNS = [
    re.compile(r'(?i)all\s+rights\s+reserved'),
    re.compile(r'(?i)ISBN[\s:\-]*[\dX\-]+'),
    re.compile(r'(?i)library\s+of\s+congress'),
    re.compile(r'(?i)published\s+(in|by)\s+'),
    re.compile(r'(?i)copyright\s+[©\u00a9\(]'),
    re.compile(r'(?i)cataloging[\-\s]in[\-\s]publication'),
    re.compile(r'(?i)first\s+(edition|printing|published)'),
    re.compile(r'(?i)cover\s+(design|art|illustration)\s+by'),
    re.compile(r'(?i)ebook\s+(edition|version|produced)'),
    re.compile(r'(?i)project\s+gutenberg'),
    re.compile(r'(?i)sign\s+up\s+(now|for|today)'),
    re.compile(r'(?i)next\s+on\s+your\s+reading\s+list'),
    re.compile(r'(?i)discover\s+your\s+next\s+great\s+read'),
]


def is_skip_filename(name: str) -> bool:
    """Check if an epub item filename indicates non-content."""
    basename = name.rsplit('/', 1)[-1] if '/' in name else name
    return any(p.search(basename) for p in SKIP_FILENAME_PATTERNS)


def is_boilerplate(text: str, threshold: int = 2) -> bool:
    """Check if text is boilerplate based on content patterns."""
    hits = sum(1 for p in BOILERPLATE_PATTERNS if p.search(text))
    return hits >= threshold


def html_to_text(html_content: str) -> str:
    """Convert HTML to clean text, preserving paragraph structure.

    Uses get_text() on the body to avoid double-counting from nested elements.
    Then splits on natural paragraph boundaries.
    """
    soup = BeautifulSoup(html_content, 'lxml')

    # Remove non-content elements
    for tag in soup.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside']):
        tag.decompose()

    # Get the body (or whole document if no body)
    body = soup.find('body') or soup

    # Insert paragraph markers before block elements so we can split later
    for tag in body.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
                               'blockquote', 'li', 'div']):
        tag.insert_before('\n\n')

    # Extract all text at once (avoids nested double-counting)
    raw_text = body.get_text(separator=' ')

    # Split into paragraphs on double newlines
    paragraphs = []
    for chunk in re.split(r'\n\s*\n', raw_text):
        chunk = re.sub(r'\s+', ' ', chunk).strip()
        if chunk and len(chunk) > 1:  # skip empty/single-char fragments
            paragraphs.append(chunk)

    return '\n\n'.join(paragraphs)


def convert_epub(epub_path: Path) -> str:
    """Convert an epub file to clean plain text."""
    book = epub.read_epub(str(epub_path), options={'ignore_ncx': True})

    # Get items in spine order (reading order) if available
    spine_ids = []
    try:
        spine_ids = [item_id for item_id, _ in book.spine]
    except (AttributeError, TypeError):
        pass

    # Build ordered item list
    items_by_id = {}
    all_items = []
    for item in book.get_items():
        if item.get_type() == 9:  # ITEM_DOCUMENT
            items_by_id[item.get_id()] = item
            all_items.append(item)

    # Use spine order if available, otherwise item order
    if spine_ids:
        ordered = []
        for sid in spine_ids:
            if sid in items_by_id:
                ordered.append(items_by_id[sid])
        # Add any items not in spine
        spine_set = set(spine_ids)
        for item in all_items:
            if item.get_id() not in spine_set:
                ordered.append(item)
        items = ordered
    else:
        items = all_items

    all_text = []
    content_started = False

    for item in items:
        name = item.get_name()

        # Skip non-content files by filename
        if is_skip_filename(name):
            continue

        html = item.get_content().decode('utf-8', errors='replace')
        text = html_to_text(html)

        if not text.strip():
            continue

        word_count = len(text.split())

        # Skip very short sections (likely boilerplate)
        if word_count < 30:
            continue

        # Skip boilerplate content
        if is_boilerplate(text):
            continue

        content_started = True
        all_text.append(text)

    full_text = '\n\n'.join(all_text)

    # Clean up common epub artifacts
    full_text = re.sub(r'\u00ad', '', full_text)     # soft hyphens
    full_text = re.sub(r'\u200b', '', full_text)      # zero-width spaces
    full_text = re.sub(r'\ufeff', '', full_text)       # BOM
    full_text = re.sub(r'\r\n', '\n', full_text)       # CRLF
    full_text = re.sub(r'\n{3,}', '\n\n', full_text)   # collapse excess newlines

    # Strip any trailing boilerplate paragraphs
    paragraphs = full_text.split('\n\n')
    while paragraphs and is_boilerplate(paragraphs[-1], threshold=1):
        paragraphs.pop()
    # Also strip leading boilerplate that slipped through
    while paragraphs and is_boilerplate(paragraphs[0], threshold=1):
        paragraphs.pop(0)

    return '\n\n'.join(paragraphs)


def process_single(epub_path: Path, output_path: Path):
    """Convert a single epub to txt."""
    print(f"  [convert] {epub_path.name}")
    text = convert_epub(epub_path)
    word_count = len(text.split())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding='utf-8')
    print(f"  [done] {word_count:,} words -> {output_path.name}")
    return word_count


def process_directory(input_dir: Path, output_dir: Path):
    """Convert all epubs in a directory tree to txt files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    epubs = sorted(input_dir.rglob('*.epub'))

    if not epubs:
        print(f"No .epub files found in {input_dir}")
        return

    print(f"Found {len(epubs)} epub files\n")
    total_words = 0

    for epub_path in epubs:
        rel = epub_path.relative_to(input_dir)
        out_path = output_dir / rel.with_suffix('.txt')
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            words = process_single(epub_path, out_path)
            total_words += words
        except Exception as e:
            print(f"  [ERROR] {epub_path.name}: {e}")

    print(f"\nTotal: {total_words:,} words across {len(epubs)} files")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])

    if src.is_dir():
        process_directory(src, dst)
    elif src.suffix == '.epub':
        dst.parent.mkdir(parents=True, exist_ok=True)
        process_single(src, dst)
    else:
        print(f"Input must be .epub file or directory, got: {src}")
        sys.exit(1)
