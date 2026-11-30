"""
Forum thread HTML parser — tar.xz edition, pseudonymized output.

Reads one or more tar.xz archives containing flat HTML files named like:
    0180017_000001_20260414-00.html
    ^^^^^^^  ^^^^^^
    thread   page

Produces three append-mode CSVs:
    threads.csv    – (thread_id, title, author_id, datetime, tag, category, subcategory)
    posts.csv      – (thread_id, post_id, author_id, datetime, text)
    references.csv – (post_id, referenced_post_id)

Pseudonymization
----------------
- No usernames are written anywhere (thread author, post author, quoted author).
- thread_id, post_id and author_id are replaced by
      sha3_256(f"{raw_id}{salt}".encode()).hexdigest()
  with a separate salt per ID type.
- @mentions inside post text become <USER:{hashed_user_id}>.
- author_id 0 (guest / deleted account) is written as "" — NOT hashed, so that
  all deleted accounts are not merged into one pseudo-user.

Salts are read from environment variables and must stay secret (not in the repo,
not in the thesis). The raw IDs are public and small, so known salts make the
hashes trivially reversible by brute force.

    PSEUDO_SALT_USER, PSEUDO_SALT_THREAD, PSEUDO_SALT_POST

Usage:
    python parse_forum_pseudonymized.py <archive.tar.xz> [...] [-o <output_dir>] [-w <workers>]

Re-run safety: threads already in threads.csv are skipped automatically.
"""

import sys
import os
import csv
import re
import hashlib
import tarfile
import queue
import threading
from collections import defaultdict
from pathlib import Path
from lxml import html as lxml_html, etree
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Pseudonymization
# ---------------------------------------------------------------------------

_SALT_ENV = {
    "user": "PSEUDO_SALT_USER",
    "thread": "PSEUDO_SALT_THREAD",
    "post": "PSEUDO_SALT_POST",
}
SALTS: dict[str, str] = {}


def load_salts() -> None:
    missing = [env for env in _SALT_ENV.values() if not os.environ.get(env)]
    if missing:
        print(f"Error: missing salt env var(s): {', '.join(missing)}")
        sys.exit(1)
    salts = {kind: os.environ[env] for kind, env in _SALT_ENV.items()}
    if len(set(salts.values())) != len(salts):
        print("Error: salts must differ per ID type")
        sys.exit(1)
    SALTS.update(salts)


def pseudo(raw_id: int, kind: str) -> str:
    return hashlib.sha3_256(f"{raw_id}{SALTS[kind]}".encode()).hexdigest()


def pseudo_user(raw_id: int) -> str:
    """0 = guest/deleted account → empty, never hashed (would merge all into one node)."""
    return pseudo(raw_id, "user") if raw_id else ""


# ---------------------------------------------------------------------------
# Filename parsing
# ---------------------------------------------------------------------------

FILENAME_RE = re.compile(r"^0*(\d+)_0*(\d+)_[\w-]+\.html$", re.IGNORECASE)
_RE_WS = re.compile(r"\s+")
_RE_REF_SRC = re.compile(r"post:\s*(\d+)")
_RE_QUOTE_CHROME = re.compile(
    r"^.*?\bsaid:\s*|Click to expand\.\.\.\s*$",
    re.DOTALL,
)
_SENTINEL = object()


def thread_and_page(name: str) -> tuple[int, int] | None:
    m = FILENAME_RE.match(Path(name).name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


# ---------------------------------------------------------------------------
# Pre-compiled XPath expressions
# ---------------------------------------------------------------------------

_xp_h1 = etree.XPath('.//h1[contains(@class,"p-title-value")]')
_xp_label = etree.XPath('.//span[contains(@class,"label")]')
_xp_author_span = etree.XPath(
    './/div[contains(@class,"p-description")]//span[contains(@class,"username")]'
)
_xp_time = etree.XPath(
    './/div[contains(@class,"p-description")]//time[contains(@class,"u-dt")]'
)
_xp_breadcrumbs = etree.XPath('.//ul[contains(@class,"p-breadcrumbs")]/li')
_xp_articles = etree.XPath(
    './/article[contains(@class,"message--post") or contains(@class,"message-threadStarterPost")]'
)
_xp_attr_time = etree.XPath(
    './/header[contains(@class,"message-attribution")]//time[contains(@class,"u-dt")]'
)
_xp_bbwrapper = etree.XPath(
    './/article[contains(@class,"message-body")]//*[contains(@class,"bbWrapper")]'
)
_xp_user_id = etree.XPath('.//span[contains(@class,"username")]/@data-user-id')


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    return _RE_WS.sub(" ", text).strip()


def inner_text(el) -> str:
    """All text content of an element, whitespace-collapsed."""
    return clean_text("".join(el.itertext()))


# ---------------------------------------------------------------------------
# Post body extraction
# ---------------------------------------------------------------------------


def extract_post_body(bbwrapper) -> tuple[str, list[tuple[int | None, str, str]]]:
    """
    Walk a bbWrapper element tree and return:
      - flat processed text  (URLs→<URL>, images→<IMG>, blockquotes→<REF>,
                              @mentions→<USER:hash>)
      - list of reference tuples (post_id | None, quoted_author, quoted_text)
        (quoted_author is used in memory for ref resolution only; never written)
    """
    parts: list[str] = []
    refs: list[tuple[int | None, str, str]] = []

    def walk(el):
        tag = el.tag if isinstance(el.tag, str) else ""
        tag_local = tag.split("}")[-1].lower() if tag else ""

        # --- blockquote: emit <REF>, record reference info, skip children ---
        if tag_local == "blockquote":
            src = el.get("data-source", "")
            m = _RE_REF_SRC.search(src or "")
            ref_id = int(m.group(1)) if m else None
            ref_author = el.get("data-quote", "").strip()
            ref_text = clean_text(_RE_QUOTE_CHROME.sub("", "".join(el.itertext())))
            refs.append((ref_id, ref_author, ref_text))
            parts.append("<REF>")
            if el.tail:
                parts.append(el.tail)
            return

        # --- img: smilie → <EMO:alttext:>, else <IMG> ---
        if tag_local == "img":
            classes = el.get("class", "")
            if "smilie" in classes:
                alt = el.get("alt", "").strip().strip(":")
                parts.append(f"<EMO:{alt}:>")
            else:
                parts.append("<IMG>")
            if el.tail:
                parts.append(el.tail)
            return

        # --- @mention (<span class="username" data-user-id=..>, any tag):
        #     replace username with hashed user id ---
        if (
            "username" in (el.get("class") or "").split()
            or el.get("data-username") is not None
        ):
            uid = el.get("data-user-id", "")
            parts.append(
                f"<USER:{pseudo_user(int(uid))}>" if uid.isdigit() else "<USER>"
            )
            if el.tail:
                parts.append(el.tail)
            return

        if tag_local == "a":
            # --- external href → <URL>, internal → recurse for text ---
            href = el.get("href", "")
            if href and not href.startswith("#") and not href.startswith("/"):
                parts.append("<URL>")
                if el.tail:
                    parts.append(el.tail)
                return

        # --- br → space ---
        if tag_local == "br":
            parts.append(" ")
            if el.tail:
                parts.append(el.tail)
            return

        # --- script / style: skip entirely ---
        if tag_local in ("script", "style"):
            if el.tail:
                parts.append(el.tail)
            return

        # --- everything else: text, recurse into children, tail ---
        if el.text:
            parts.append(el.text)
        for child in el:
            walk(child)
        if el.tail:
            parts.append(el.tail)

    if bbwrapper.text:
        parts.append(bbwrapper.text)
    for child in bbwrapper:
        walk(child)

    return clean_text("".join(parts)), refs


# ---------------------------------------------------------------------------
# Per-page parsing (raw IDs + names; stays in memory)
# ---------------------------------------------------------------------------


def parse_page(raw_html: bytes) -> dict:
    doc = lxml_html.fromstring(raw_html.decode("utf-8", errors="replace"))

    # -- Thread header --
    thread_meta = None
    h1_els = _xp_h1(doc)
    if h1_els:
        h1 = h1_els[0]

        label_els = _xp_label(h1)
        tag = inner_text(label_els[0]) if label_els else ""

        full_title = inner_text(h1)
        title = (
            full_title[len(tag) :].strip()
            if tag and full_title.startswith(tag)
            else full_title
        )

        author_els = _xp_author_span(doc)
        author_id = int(author_els[0].get("data-user-id", 0) or 0) if author_els else 0

        time_els = _xp_time(doc)
        dt = int(time_els[0].get("data-time", 0)) if time_els else 0

        crumb_items = [
            inner_text(li)
            for li in _xp_breadcrumbs(doc)
            if "listItem--current" not in (li.get("class") or "")
        ]
        crumb_items = crumb_items[1:]  # drop "Forums"
        category = (
            crumb_items[-2]
            if len(crumb_items) >= 2
            else (crumb_items[0] if crumb_items else "")
        )
        subcategory = crumb_items[-1] if len(crumb_items) >= 2 else ""

        thread_meta = {
            "title": title,
            "author_id": author_id,
            "datetime": dt,
            "tag": tag,
            "category": category,
            "subcategory": subcategory,
        }

    # -- Posts --
    posts = []

    for article in _xp_articles(doc):
        content_attr = article.get("data-content", "")
        m = re.search(r"(\d+)$", content_attr)
        if not m:
            continue
        post_id = int(m.group(1))
        author = article.get(
            "data-author", ""
        ).strip()  # in-memory only (ref resolution)
        uid_els = _xp_user_id(article)
        author_id = int(uid_els[0]) if uid_els and uid_els[0].isdigit() else 0

        time_els = _xp_attr_time(article)
        dt = int(time_els[0].get("data-time", 0)) if time_els else 0

        bb_els = _xp_bbwrapper(article)
        if bb_els:
            text, refs = extract_post_body(bb_els[0])
        else:
            text, refs = "", []

        posts.append(
            {
                "post_id": post_id,
                "author_id": author_id,
                "author": author,
                "datetime": dt,
                "text": text,
                "refs": refs,
            }
        )

    return {"thread_meta": thread_meta, "posts": posts}


def _resolve_ref(ref_author: str, ref_text: str, prior_posts: list[dict]) -> int | None:
    """Look back through prior posts to find the quoted post by author + text."""
    candidates = [p for p in reversed(prior_posts) if p["author"] == ref_author]
    if len(candidates) == 1:
        return candidates[0]["post_id"]
    if not candidates:
        candidates = [p for p in reversed(prior_posts) if "Deleted" in p["author"]]
        if not candidates:
            return None
    for p in candidates:
        if ref_text and ref_text in p["text"]:
            return p["post_id"]
    return candidates[0]["post_id"]


# ---------------------------------------------------------------------------
# Thread-level parsing + pseudonymization (only hashed output leaves here)
# ---------------------------------------------------------------------------

# Plain-text @mention (older posts, not linked). Not preceded by a word char,
# so e-mail addresses (a@b.com) are left alone.
_RE_AT_MENTION = re.compile(r"(?<![\w.@])@[\w.\-]+")


def known_names_regex(names: set[str]) -> re.Pattern | None:
    """@<name> for names seen in this thread; longest first so multi-word
    names ('@Transcended Trucel') are caught whole."""
    if not names:
        return None
    alts = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    return re.compile(rf"(?<![\w.@])@(?:{alts})(?![\w])", re.IGNORECASE)


def scrub_plain_mentions(text: str, known_re: re.Pattern | None) -> str:
    """Unlinked @mentions → <USER>. Known thread names first (handles spaces),
    then any remaining @token."""
    if "@" not in text:
        return text
    if known_re is not None:
        text = known_re.sub("<USER>", text)
    return _RE_AT_MENTION.sub("<USER>", text)


THREAD_META_EMPTY = {
    "title": "",
    "author_id": "",
    "datetime": 0,
    "tag": "",
    "category": "",
    "subcategory": "",
}


def parse_thread_work(thread_id: int, pages_bytes: list[bytes]) -> dict:
    """Parse all pages of one thread, resolve references, return pseudonymized rows."""
    thread_meta = None
    all_posts: list[dict] = []
    for html_bytes in pages_bytes:
        result = parse_page(html_bytes)
        if result["thread_meta"] and thread_meta is None:
            thread_meta = result["thread_meta"]
        all_posts.extend(result["posts"])

    # Resolve references on raw data (needs author names)
    raw_refs: list[tuple[int, int]] = []
    unresolved = 0
    known_names: set[str] = {p["author"] for p in all_posts if p["author"]}
    for idx, post in enumerate(all_posts):
        for ref_id, ref_author, ref_text in post.pop("refs"):
            if ref_author:
                known_names.add(ref_author)
            if ref_id is None and ref_author:
                ref_id = _resolve_ref(ref_author, ref_text, all_posts[:idx])
            if ref_id is not None:
                raw_refs.append((post["post_id"], ref_id))
            else:
                unresolved += 1
    # Pseudonymize — names dropped, IDs hashed, plain-text @mentions scrubbed
    known_re = known_names_regex(known_names)
    t_hash = pseudo(thread_id, "thread")
    out_meta = (
        {**thread_meta, "author_id": pseudo_user(thread_meta["author_id"])}
        if thread_meta
        else dict(THREAD_META_EMPTY)
    )
    out_posts = [
        {
            "post_id": pseudo(p["post_id"], "post"),
            "author_id": pseudo_user(p["author_id"]),
            "datetime": p["datetime"],
            "text": scrub_plain_mentions(p["text"], known_re),
        }
        for p in all_posts
    ]
    out_refs = [
        {"post_id": pseudo(src, "post"), "referenced_post_id": pseudo(dst, "post")}
        for src, dst in raw_refs
    ]

    return {
        "thread_id": t_hash,
        "thread_meta": out_meta,
        "posts": out_posts,
        "references": out_refs,
    }


# ---------------------------------------------------------------------------
# Reader thread
# ---------------------------------------------------------------------------


def reader_thread(
    archive_path: Path,
    seen: set[str],
    work_queue: queue.Queue,
    n_workers: int,
    count_out: list[int],
) -> None:
    threads: dict[int, list[tuple[int, bytes]]] = defaultdict(list)
    try:
        with tarfile.open(archive_path, "r:xz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                parsed = thread_and_page(member.name)
                if parsed is None:
                    continue
                thread_id, page_num = parsed
                if pseudo(thread_id, "thread") in seen:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                threads[thread_id].append((page_num, fobj.read()))
    except Exception as e:
        print(f"  READER ERROR in {archive_path}: {e}", flush=True)

    count_out.append(len(threads))

    for thread_id, pages in sorted(threads.items()):
        pages.sort(key=lambda t: t[0])
        work_queue.put((thread_id, [data for _, data in pages]))

    for _ in range(n_workers):
        work_queue.put(_SENTINEL)


# ---------------------------------------------------------------------------
# Parser thread
# ---------------------------------------------------------------------------


def parser_thread(work_queue: queue.Queue, result_queue: queue.Queue) -> None:
    while True:
        item = work_queue.get()
        if item is _SENTINEL:
            result_queue.put(_SENTINEL)
            return
        thread_id, pages_bytes = item
        try:
            result = parse_thread_work(thread_id, pages_bytes)
        except Exception as e:
            result = {
                "thread_id": pseudo(thread_id, "thread"),
                "thread_meta": None,
                "posts": [],
                "references": [],
                "error": f"raw thread {thread_id}: {e}",
            }
        result_queue.put(result)


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

THREAD_FIELDS = [
    "thread_id",
    "title",
    "author_id",
    "datetime",
    "tag",
    "category",
    "subcategory",
]
POST_FIELDS = ["thread_id", "post_id", "author_id", "datetime", "text"]
REF_FIELDS = ["post_id", "referenced_post_id"]


def check_header(path: Path, fields: list[str]) -> None:
    """Refuse to append to CSVs from the old (non-pseudonymized) schema."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header != fields:
        print(
            f"Error: {path} has header {header}, expected {fields}.\n"
            f"  Likely old non-pseudonymized output — delete it and re-run."
        )
        sys.exit(1)


def open_csv_append(path: Path, fields: list[str]):
    is_new = not path.exists() or path.stat().st_size == 0
    fh = open(path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=fields)
    if is_new:
        writer.writeheader()
    return writer, fh


def load_seen_thread_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {row["thread_id"] for row in csv.DictReader(f) if row.get("thread_id")}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    load_salts()

    output_dir = Path(__file__).parent.parent.parent / "data/incels_is/parquet_final/"
    n_workers = 1
    archive_paths: list[Path] = []

    i = 0
    while i < len(args):
        if args[i] == "-o":
            i += 1
            output_dir = Path(args[i])
        elif args[i] == "-w":
            i += 1
            n_workers = int(args[i])
        else:
            archive_paths.append(Path(args[i]))
        i += 1

    if not archive_paths:
        print("Error: no archive files specified")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    threads_path = output_dir / "threads.csv"
    posts_path = output_dir / "posts.csv"
    refs_path = output_dir / "references.csv"

    for path, fields in (
        (threads_path, THREAD_FIELDS),
        (posts_path, POST_FIELDS),
        (refs_path, REF_FIELDS),
    ):
        check_header(path, fields)

    seen_threads = load_seen_thread_ids(threads_path)

    t_writer, t_fh = open_csv_append(threads_path, THREAD_FIELDS)
    p_writer, p_fh = open_csv_append(posts_path, POST_FIELDS)
    r_writer, r_fh = open_csv_append(refs_path, REF_FIELDS)

    total_threads = total_posts = total_refs = skipped = errors = 0

    try:
        for archive_path in archive_paths:
            work_queue = queue.Queue(maxsize=64)
            result_queue = queue.Queue()
            count_out: list[int] = []

            rt = threading.Thread(
                target=reader_thread,
                args=(archive_path, seen_threads, work_queue, n_workers, count_out),
                daemon=True,
            )
            rt.start()

            pts = [
                threading.Thread(
                    target=parser_thread, args=(work_queue, result_queue), daemon=True
                )
                for _ in range(n_workers)
            ]
            for pt in pts:
                pt.start()

            pbar = tqdm(desc=archive_path.name, unit="thread")
            parsers_done = 0
            while parsers_done < n_workers:
                item = result_queue.get()
                if item is _SENTINEL:
                    parsers_done += 1
                    continue

                if pbar.total is None and count_out:
                    pbar.total = count_out[0]
                    pbar.refresh()

                pbar.update(1)

                thread_id = item["thread_id"]  # hashed
                err = item.get("error")

                if err:
                    tqdm.write(f"  thread {thread_id}: ERROR: {err}")
                    errors += 1
                    continue

                if thread_id in seen_threads:
                    skipped += 1
                    continue

                t_writer.writerow({"thread_id": thread_id, **item["thread_meta"]})
                for p in item["posts"]:
                    p_writer.writerow({"thread_id": thread_id, **p})
                for ref in item["references"]:
                    r_writer.writerow(ref)

                seen_threads.add(thread_id)
                total_threads += 1
                total_posts += len(item["posts"])
                total_refs += len(item["references"])

            pbar.close()
            rt.join()
            for pt in pts:
                pt.join()

        print("\nDone.")
        print(
            f"  Threads written : {total_threads}  (skipped {skipped}, errors {errors})"
        )
        print(f"  Posts           : {total_posts}")
        print(f"  References      : {total_refs}")
        print(f"  Output          : {output_dir}")

    finally:
        t_fh.close()
        p_fh.close()
        r_fh.close()


if __name__ == "__main__":
    main()
