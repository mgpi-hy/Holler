#!/usr/bin/env python3
"""Acquire corpus texts for HOLLER training.

Search via Anna's Archive (better results), download via libgen.li (working chain).
Converts epubs to plain text for holler-corpus ingestion.

Usage:
    python acquire_corpus.py                    # acquire all priority 1
    python acquire_corpus.py --priority 2       # acquire all
    python acquire_corpus.py --author "Le Guin" # acquire one author
    python acquire_corpus.py --status           # show what we have vs need
    python acquire_corpus.py --convert-only     # just convert existing epubs
"""

import argparse
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

# --- Configuration ---

SCRIPT_DIR = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
EPUB_DIR = PROJECT_DIR / "corpus_epubs"
TXT_DIR = PROJECT_DIR / "corpus_txt"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
}

ANNAS_BASE = "https://annas-archive.gl"
LIBGEN_BASE = "https://libgen.li"
REQUEST_DELAY = 3.0


# --- Book List ---

BOOKS = [
    # Le Guin
    {
        "author": "Ursula K. Le Guin",
        "title": "The Left Hand of Darkness",
        "priority": 1,
        "slug": "le_guin_left_hand",
    },
    {
        "author": "Ursula K. Le Guin",
        "title": "The Dispossessed",
        "priority": 1,
        "slug": "le_guin_dispossessed",
        "search_override": "Le Guin Dispossessed ambiguous utopia",
    },
    {
        "author": "Ursula K. Le Guin",
        "title": "A Wizard of Earthsea",
        "priority": 2,
        "slug": "le_guin_wizard_earthsea",
    },
    {
        "author": "Ursula K. Le Guin",
        "title": "The Tombs of Atuan",
        "priority": 2,
        "slug": "le_guin_tombs_atuan",
    },
    {
        "author": "Ursula K. Le Guin",
        "title": "The Lathe of Heaven",
        "priority": 2,
        "slug": "le_guin_lathe_heaven",
    },
    {
        "author": "Ursula K. Le Guin",
        "title": "The Word for World Is Forest",
        "priority": 1,
        "slug": "le_guin_word_for_world",
    },
    {
        "author": "Ursula K. Le Guin",
        "title": "The Birthday of the World",
        "priority": 2,
        "slug": "le_guin_birthday_world",
    },
    {
        "author": "Ursula K. Le Guin",
        "title": "The Wind's Twelve Quarters",
        "priority": 2,
        "slug": "le_guin_winds_twelve",
    },
    # Chiang
    {
        "author": "Ted Chiang",
        "title": "Stories of Your Life and Others",
        "priority": 1,
        "slug": "chiang_stories_life",
    },
    {
        "author": "Ted Chiang",
        "title": "Exhalation Stories",
        "priority": 1,
        "slug": "chiang_exhalation",
    },
    # Wolfe
    {
        "author": "Gene Wolfe",
        "title": "The Shadow of the Torturer",
        "priority": 1,
        "slug": "wolfe_shadow_torturer",
    },
    {
        "author": "Gene Wolfe",
        "title": "The Claw of the Conciliator",
        "priority": 1,
        "slug": "wolfe_claw_conciliator",
    },
    {
        "author": "Gene Wolfe",
        "title": "The Sword of the Lictor",
        "priority": 1,
        "slug": "wolfe_sword_lictor",
    },
    {
        "author": "Gene Wolfe",
        "title": "The Citadel of the Autarch",
        "priority": 1,
        "slug": "wolfe_citadel_autarch",
    },
    {
        "author": "Gene Wolfe",
        "title": "The Fifth Head of Cerberus",
        "priority": 1,
        "slug": "wolfe_fifth_head",
    },
    {
        "author": "Gene Wolfe",
        "title": "The Island of Doctor Death and Other Stories",
        "priority": 2,
        "slug": "wolfe_island_doctor_death",
    },
    # Jackson
    {
        "author": "Shirley Jackson",
        "title": "The Haunting of Hill House",
        "priority": 1,
        "slug": "jackson_hill_house",
    },
    {
        "author": "Shirley Jackson",
        "title": "We Have Always Lived in the Castle",
        "priority": 1,
        "slug": "jackson_castle",
    },
    {
        "author": "Shirley Jackson",
        "title": "The Lottery and Other Stories",
        "priority": 1,
        "slug": "jackson_lottery",
        "search_override": "Shirley Jackson Lottery stories",
    },
    {"author": "Shirley Jackson", "title": "The Sundial", "priority": 2, "slug": "jackson_sundial"},
    # Butler
    {
        "author": "Octavia Butler",
        "title": "Kindred",
        "priority": 1,
        "slug": "butler_kindred",
        "search_override": "Octavia Butler Kindred",
    },
    {
        "author": "Octavia Butler",
        "title": "Parable of the Sower",
        "priority": 1,
        "slug": "butler_sower",
        "search_override": "Octavia Butler Parable Sower",
    },
    {
        "author": "Octavia Butler",
        "title": "Parable of the Talents",
        "priority": 2,
        "slug": "butler_talents",
    },
    {
        "author": "Octavia Butler",
        "title": "Dawn",
        "priority": 1,
        "slug": "butler_dawn",
        "search_override": "Octavia Butler Dawn Xenogenesis",
    },
    {
        "author": "Octavia Butler",
        "title": "Adulthood Rites",
        "priority": 2,
        "slug": "butler_adulthood_rites",
    },
    {
        "author": "Octavia Butler",
        "title": "Bloodchild and Other Stories",
        "priority": 1,
        "slug": "butler_bloodchild",
    },
    # O'Connor
    {
        "author": "Flannery O'Connor",
        "title": "A Good Man Is Hard to Find and Other Stories",
        "priority": 1,
        "slug": "oconnor_good_man",
    },
    {
        "author": "Flannery O'Connor",
        "title": "Everything That Rises Must Converge",
        "priority": 1,
        "slug": "oconnor_everything_rises",
    },
    {
        "author": "Flannery O'Connor",
        "title": "Wise Blood",
        "priority": 1,
        "slug": "oconnor_wise_blood",
    },
    {
        "author": "Flannery O'Connor",
        "title": "The Violent Bear It Away",
        "priority": 2,
        "slug": "oconnor_violent_bear",
    },
    # Tiptree
    {
        "author": "James Tiptree Jr",
        "title": "Her Smoke Rose Up Forever",
        "priority": 1,
        "slug": "tiptree_smoke_rose",
    },
    {
        "author": "James Tiptree Jr",
        "title": "Warm Worlds and Otherwise",
        "priority": 2,
        "slug": "tiptree_warm_worlds",
    },
    {
        "author": "James Tiptree Jr",
        "title": "Star Songs of an Old Primate",
        "priority": 2,
        "slug": "tiptree_star_songs",
    },
]


def search_annas(query: str, session: requests.Session) -> list[dict]:
    """Search Anna's Archive for epub files. Returns list of {md5, title, info}."""
    url = f"{ANNAS_BASE}/search?q={quote(query)}&ext=epub"

    try:
        resp = session.get(url, headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            print(f"  [warn] Anna's search returned {resp.status_code}")
            return []

        soup = BeautifulSoup(resp.text, "lxml")
        results = []
        seen_md5 = set()

        for a in soup.find_all("a", href=True):
            href = a.get("href", "")
            match = re.search(r"/md5/([a-fA-F0-9]{32})", href)
            if not match:
                continue

            md5 = match.group(1)
            text = a.get_text(separator=" ", strip=True)
            if not text or len(text) < 3:
                continue
            if md5 in seen_md5:
                continue
            seen_md5.add(md5)

            results.append(
                {
                    "md5": md5,
                    "title": text[:150],
                }
            )

        return results

    except requests.RequestException as e:
        print(f"  [error] Anna's search: {e}")
        return []


def download_via_libgen(md5: str, dest: Path, session: requests.Session) -> bool:
    """Download epub via libgen.li ads.php -> get.php chain."""
    # Step 1: ads.php to get the key
    ads_url = f"{LIBGEN_BASE}/ads.php?md5={md5}"
    try:
        resp = session.get(ads_url, headers=HEADERS, timeout=30)
        if resp.status_code != 200:
            return False

        soup = BeautifulSoup(resp.text, "lxml")
        get_url = None
        for a in soup.find_all("a", href=True):
            href = a.get("href", "")
            if "get.php" in href and "md5=" in href and "key=" in href:
                get_url = href if href.startswith("http") else f"{LIBGEN_BASE}/{href}"
                break

        if not get_url:
            return False

    except requests.RequestException:
        return False

    # Step 2: get.php to download
    time.sleep(REQUEST_DELAY)
    try:
        resp = session.get(get_url, headers=HEADERS, timeout=120, stream=True)
        if resp.status_code != 200:
            return False

        content = b""
        for chunk in resp.iter_content(chunk_size=8192):
            content += chunk

        if content[:2] != b"PK" or len(content) < 1000:
            return False

        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            f.write(content)
        return True

    except requests.RequestException:
        if dest.exists():
            dest.unlink()
        return False


def convert_one(epub_path: Path, txt_path: Path) -> bool:
    """Convert epub to txt."""
    try:
        sys.path.insert(0, str(SCRIPT_DIR))
        from epub_to_txt import convert_epub

        text = convert_epub(epub_path)
        word_count = len(text.split())

        if word_count < 500:
            print(f"  [WARN] Only {word_count} words, may be DRM-locked")
            return False

        txt_path.parent.mkdir(parents=True, exist_ok=True)
        txt_path.write_text(text, encoding="utf-8")
        print(f"  [converted] {word_count:,} words")
        return True

    except Exception as e:
        print(f"  [ERROR] Conversion: {e}")
        return False


def title_matches(result_title: str, book: dict) -> bool:
    """Check if a search result title plausibly matches the target book."""
    result_lower = result_title.lower()
    author_last = book["author"].split()[-1].lower()
    has_author = author_last in result_lower
    # Tiptree may be listed as Sheldon
    if not has_author and "tiptree" in book["author"].lower():
        has_author = "sheldon" in result_lower or "tiptree" in result_lower

    # Check title word overlap
    title_words = [w.lower() for w in book["title"].split() if len(w) > 3]
    matches = sum(1 for w in title_words if w in result_lower)

    # Strong title match (most key words present): don't require author
    if matches >= min(3, len(title_words)):
        return True
    # Weaker title match: require author name too
    if matches >= min(2, len(title_words)) and has_author:
        return True
    # Very short titles (1-2 key words): need both author + all words
    if len(title_words) <= 2 and matches == len(title_words) and has_author:
        return True
    return False


def acquire_book(book: dict, session: requests.Session) -> bool:
    """Search Anna's Archive, download via libgen.li, convert to txt."""
    slug = book["slug"]
    epub_path = EPUB_DIR / f"{slug}.epub"
    txt_path = TXT_DIR / f"{slug}.txt"

    # Already have good txt?
    if txt_path.exists() and txt_path.stat().st_size > 1000:
        words = len(txt_path.read_text(encoding="utf-8").split())
        print(f"  [skip] Already have txt ({words:,} words)")
        return True

    # Have epub but no txt?
    if epub_path.exists() and epub_path.stat().st_size > 1000:
        print("  [skip] Have epub, converting...")
        return convert_one(epub_path, txt_path)

    # Search Anna's Archive
    query = book.get("search_override", f"{book['author']} {book['title']}")
    print(f"  [search] {query}")
    time.sleep(REQUEST_DELAY)
    results = search_annas(query, session)

    if not results:
        print("  [MISS] No results from Anna's Archive")
        return False

    # Filter results by title match
    good_results = [r for r in results if title_matches(r["title"], book)]
    if not good_results:
        print(f"  [MISS] {len(results)} results but none matched title+author")
        for r in results[:3]:
            print(f"    rejected: {r['title'][:100]}")
        return False

    # Try each matching result
    for i, result in enumerate(good_results[:5]):
        print(f"  [try {i + 1}] {result['title'][:100]}")
        md5 = result["md5"]

        time.sleep(REQUEST_DELAY)
        print(f"  [download] md5={md5[:16]}...")
        if download_via_libgen(md5, epub_path, session):
            size_kb = epub_path.stat().st_size / 1024
            print(f"  [got] {size_kb:.0f} KB epub")
            if convert_one(epub_path, txt_path):
                return True
            else:
                # DRM-locked or corrupt, remove and try next
                print("  [drm/corrupt] Removing, trying next result...")
                epub_path.unlink(missing_ok=True)
                txt_path.unlink(missing_ok=True)
                continue
        else:
            print("  [fail] libgen.li download failed, trying next result...")

    print("  [MISS] All download attempts failed")
    return False


def show_status():
    """Show acquisition status."""
    print(f"\n{'Author':<25} {'Title':<45} {'P':<2} {'Status'}")
    print("-" * 95)

    total_have = 0
    total_words = 0
    current_author = None

    for book in BOOKS:
        if book["author"] != current_author:
            current_author = book["author"]
            if book != BOOKS[0]:
                print()

        slug = book["slug"]
        txt_path = TXT_DIR / f"{slug}.txt"
        epub_path = EPUB_DIR / f"{slug}.epub"

        if txt_path.exists() and txt_path.stat().st_size > 1000:
            words = len(txt_path.read_text(encoding="utf-8").split())
            status = f"OK ({words:,} words)"
            total_have += 1
            total_words += words
        elif epub_path.exists():
            status = "epub (needs convert)"
            total_have += 1
        else:
            status = "MISSING"

        print(f"  {book['author']:<23} {book['title']:<45} {book['priority']}  {status}")

    missing = len(BOOKS) - total_have
    print(f"\n  {total_have}/{len(BOOKS)} acquired, {missing} missing, {total_words:,} total words")


def main():
    parser = argparse.ArgumentParser(description="Acquire corpus texts for HOLLER")
    parser.add_argument("--author", help="Only acquire for this author (substring match)")
    parser.add_argument("--status", action="store_true", help="Show acquisition status")
    parser.add_argument("--priority", type=int, default=1, help="Max priority (1=essential, 2=all)")
    parser.add_argument("--convert-only", action="store_true", help="Only convert existing epubs")
    parser.add_argument("--force", action="store_true", help="Re-download even if epub exists")
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    EPUB_DIR.mkdir(parents=True, exist_ok=True)
    TXT_DIR.mkdir(parents=True, exist_ok=True)

    books = BOOKS
    if args.author:
        books = [b for b in books if args.author.lower() in b["author"].lower()]
    books = [b for b in books if b["priority"] <= args.priority]

    if not books:
        print("No books match filters")
        return

    # If force, remove existing bad epubs/txts
    if args.force:
        for book in books:
            for p in [EPUB_DIR / f"{book['slug']}.epub", TXT_DIR / f"{book['slug']}.txt"]:
                if p.exists():
                    p.unlink()
                    print(f"  [removed] {p.name}")

    print(f"Acquiring {len(books)} books (priority <= {args.priority})\n")

    session = requests.Session()
    success = 0
    failed = []

    for book in books:
        print(f"\n--- {book['author']}: {book['title']} ---")

        if args.convert_only:
            epub_path = EPUB_DIR / f"{book['slug']}.epub"
            txt_path = TXT_DIR / f"{book['slug']}.txt"
            if epub_path.exists():
                if convert_one(epub_path, txt_path):
                    success += 1
                else:
                    failed.append(book)
            else:
                print("  [skip] No epub")
                failed.append(book)
        else:
            if acquire_book(book, session):
                success += 1
            else:
                failed.append(book)

    print(f"\n\n{'=' * 60}")
    print(f"Success: {success}/{len(books)}")

    if failed:
        print(f"\nFailed ({len(failed)}):")
        for book in failed:
            print(f"  - {book['slug']}.epub  ({book['author']}: {book['title']})")
        print(f"\nManually place epubs in: {EPUB_DIR}/")
        print(f"Then run: python {sys.argv[0]} --convert-only --priority {args.priority}")

    show_status()


if __name__ == "__main__":
    main()
