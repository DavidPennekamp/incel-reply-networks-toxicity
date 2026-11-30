"""Incremental crawler for incels.is, driven by the sitemap, fetching through a real browser.

The site sits behind a Cloudflare managed challenge. A visible browser window opens;
you solve the challenge by hand once. All requests then run as fetch() calls inside
that tab, so they carry the clearance cookie and the browser's own fingerprint.
If the challenge comes back mid-crawl, the crawl pauses and asks you to solve it again.

Per batch of BATCH_SIZE thread ids:
  - old archive exists and no thread in it needs recrawl -> hardlink old archive into NEW_ARCHIVE_DIR
  - otherwise crawl new/changed threads and write a new archive that merges them with
    the untouched pages from the old archive.

A thread needs a recrawl if: it is not in the old archive, it has no <lastmod>,
or its <lastmod> >= CUTOFF. Without old archives, everything is crawled (from scratch).
Resumable: finished batches (archive exists) and finished threads (html on disk) are skipped.

Setup: pip install playwright && playwright install chromium
"""

import asyncio
import datetime as dt
import glob
import os
import re
import shutil
import tarfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from urllib.robotparser import RobotFileParser

import bs4
from playwright.async_api import BrowserContext, Page, async_playwright
from playwright.async_api import Error as PlaywrightError

BASE_URL = "https://incels.is/"
DATA_DIR = os.path.join("data", "incels_is")
HTML_DIR = os.path.join(DATA_DIR, "html")
OLD_ARCHIVE_DIR = os.path.join(DATA_DIR, "tar")
NEW_ARCHIVE_DIR = os.path.join(DATA_DIR, "tar_2026-09")
BROWSER_PROFILE_DIR = os.path.join(
    DATA_DIR, "browser_profile"
)  # keeps clearance between runs

CUTOFF = dt.datetime(2026, 4, 1, tzinfo=dt.timezone.utc)  # start date of previous crawl
MAX_CONCURRENT = 16  # concurrent in-browser fetches; high values trigger re-challenges
BATCH_SIZE = 10_000  # keep equal to old crawl so batches line up
MAX_RETRIES = 5

REGEX_SITEMAP_THREAD = re.compile(r"/threads/(?:[^/]*\.)?(\d+)/?$")
REGEX_PAGE = re.compile(r"/page-(\d+)")
CHALLENGE_MARKER = "<title>Just a moment...</title>"

JS_FETCH = """
async (url) => {
  try {
    const r = await fetch(url, {credentials: "include"});
    return [r.status, await r.text(), r.headers.get("cf-mitigated"), r.headers.get("retry-after")];
  } catch (e) {
    return [0, "", null, null];
  }
}
"""


# ---------------------------------------------------------------- browser fetching


async def wait_until_cleared(page: Page) -> None:
    """Poll until the tab shows the forum instead of the challenge page."""
    while True:
        try:
            if not (await page.title()).startswith("Just a moment"):
                return
        except PlaywrightError:
            pass  # page mid-navigation
        await asyncio.sleep(1)


class BrowserFetcher:
    def __init__(self, context: BrowserContext, page: Page) -> None:
        self.context = context
        self.page = page  # stays on incels.is, used for same-origin fetch()
        self.sem = asyncio.Semaphore(MAX_CONCURRENT)
        self.solve_lock = asyncio.Lock()

    async def _probe_ok(self) -> bool:
        status, text, mitigated, _ = await self.page.evaluate(JS_FETCH, BASE_URL)
        return (
            status == 200 and mitigated != "challenge" and CHALLENGE_MARKER not in text
        )

    async def solve_challenge(self) -> None:
        """Only one coroutine prompts; others wait on the lock, then see it's solved."""
        async with self.solve_lock:
            if await self._probe_ok():
                return
            print(
                ">>> Cloudflare challenge. Solve it in the browser window; crawl resumes after."
            )
            solver = (
                await self.context.new_page()
            )  # separate tab so pending fetches survive
            await solver.goto(BASE_URL)
            await wait_until_cleared(solver)
            await solver.close()
            print(">>> Cleared, resuming.")

    async def fetch(self, url: str) -> tuple[int, str] | None:
        """GET via the browser tab. Retries on 429/5xx/network errors, re-solves challenges."""
        for attempt in range(MAX_RETRIES):
            try:
                async with self.sem:
                    status, text, mitigated, retry_after = await self.page.evaluate(
                        JS_FETCH, url
                    )
            except PlaywrightError as error:
                print(f"!!! Browser error on {url}: {error}")
                status, retry_after = 0, None
            else:
                if mitigated == "challenge" or CHALLENGE_MARKER in text:
                    await self.solve_challenge()
                    continue
                if status in (200, 403, 404):
                    return status, text
                if status not in (0, 429) and status < 500:
                    print(f"!!! {status} for {url}")
                    return None
            delay = (
                float(retry_after)
                if retry_after and retry_after.isdigit()
                else 2**attempt
            )
            await asyncio.sleep(delay)
        print(f"!!! Giving up on {url}")
        return None


# ---------------------------------------------------------------- sitemap


def local_tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def parse_lastmod(text: str | None) -> dt.datetime | None:
    if not text:
        return None
    parsed = dt.datetime.fromisoformat(text.strip())
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def parse_sitemap(text: str) -> tuple[str, list[tuple[str, str | None]]]:
    """Returns (root tag, [(loc, lastmod), ...]) for a sitemap or sitemap index."""
    root = ET.fromstring(text.lstrip("\ufeff").strip().encode("utf-8"))
    entries = []
    for element in root:
        fields = {local_tag(child): (child.text or "").strip() for child in element}
        if fields.get("loc"):
            entries.append((fields["loc"], fields.get("lastmod")))
    return local_tag(root), entries


async def get_sitemap_roots(fetcher: BrowserFetcher) -> list[str]:
    result = await fetcher.fetch(BASE_URL + "robots.txt")
    if result is None or result[0] != 200:
        print("!!! robots.txt unavailable, using /sitemap.xml")
        return [BASE_URL + "sitemap.xml"]
    parser = RobotFileParser()
    parser.parse(result[1].lstrip("\ufeff").splitlines())
    return parser.site_maps() or [BASE_URL + "sitemap.xml"]


async def get_thread_lastmods(fetcher: BrowserFetcher) -> dict[int, dt.datetime | None]:
    """Walks sitemap index -> sitemaps, returns {thread_id: lastmod}."""
    lastmods: dict[int, dt.datetime | None] = {}
    queue = await get_sitemap_roots(fetcher)

    while queue:
        urls, queue = queue, []
        results = await asyncio.gather(*(fetcher.fetch(url) for url in urls))
        for url, result in zip(urls, results):
            if result is None or result[0] != 200:
                print(f"!!! Sitemap {url} failed")
                continue
            root_tag, entries = parse_sitemap(result[1])
            if root_tag == "sitemapindex":
                queue.extend(loc for loc, _ in entries)
                continue
            for loc, lastmod in entries:
                match = REGEX_SITEMAP_THREAD.search(loc)
                if match:
                    lastmods[int(match.group(1))] = parse_lastmod(lastmod)

    return lastmods


# ---------------------------------------------------------------- thread crawling


def get_save_path(thread_id: int, page_number: int, stamp: str) -> str:
    return os.path.join(HTML_DIR, f"{thread_id:07d}_{page_number:06d}_{stamp}-00.html")


def last_page_number(soup: bs4.BeautifulSoup, thread_id: int) -> int:
    """Highest page number in the page navigation that belongs to this thread."""
    numbers = [
        int(match.group(1))
        for link in soup.select(".pageNav-main a[href]")
        if f".{thread_id}/" in link["href"]
        and (match := REGEX_PAGE.search(link["href"]))
    ]
    return max(numbers, default=1)


async def fetch_page(
    fetcher: BrowserFetcher, thread_id: int, page_number: int
) -> bs4.BeautifulSoup | None:
    url = BASE_URL + f"threads/{thread_id}"
    if page_number != 1:
        url += f"/page-{page_number}"
    result = await fetcher.fetch(url)
    return None if result is None else bs4.BeautifulSoup(result[1], "html.parser")


async def crawl_thread(fetcher: BrowserFetcher, thread_id: int, stamp: str) -> bool:
    """Fetch all pages (page 2..N concurrently). Writes files only if every page succeeded."""
    first = await fetch_page(fetcher, thread_id, 1)
    if first is None:
        return False

    last = last_page_number(first, thread_id)
    rest = await asyncio.gather(
        *(fetch_page(fetcher, thread_id, page) for page in range(2, last + 1))
    )
    soups = [first, *rest]
    if any(soup is None or soup.body is None for soup in soups):
        print(f"!!! Thread {thread_id} incomplete, falling back to old data")
        return False

    for page_number, soup in enumerate(soups, start=1):
        top = soup.body.select_one("#top")
        if top is None:
            continue
        with open(get_save_path(thread_id, page_number, stamp), "w") as f:
            f.write(top.prettify())
    return True


# ---------------------------------------------------------------- archives


def thread_id_of(filename: str) -> int:
    return int(os.path.basename(filename).split("_")[0])


def find_old_archive(batch_start: int) -> str | None:
    matches = glob.glob(
        os.path.join(OLD_ARCHIVE_DIR, f"threads_{batch_start:07d}_*.tar.xz")
    )
    return matches[0] if matches else None


def old_archive_thread_ids(path: str) -> set[int]:
    with tarfile.open(path, "r|xz") as tar:
        return {thread_id_of(member.name) for member in tar}


def thread_ids_on_disk(batch_start: int, batch_end: int) -> set[int]:
    return {
        thread_id_of(f)
        for f in os.listdir(HTML_DIR)
        if f.endswith(".html") and batch_start <= thread_id_of(f) <= batch_end
    }


def link_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_batch_archive(
    batch_start: int, batch_end: int, old_path: str | None, out_path: str
) -> None:
    """New pages from HTML_DIR + old-archive pages of threads that were not recrawled."""
    new_files = sorted(
        f
        for f in os.listdir(HTML_DIR)
        if f.endswith(".html") and batch_start <= thread_id_of(f) <= batch_end
    )
    recrawled = {thread_id_of(f) for f in new_files}
    tmp_path = out_path + ".tmp"
    kept = 0

    with tarfile.open(tmp_path, "w:xz") as out_tar:
        if old_path:
            with tarfile.open(old_path, "r|xz") as old_tar:
                for member in old_tar:
                    if thread_id_of(member.name) not in recrawled:
                        out_tar.addfile(member, old_tar.extractfile(member))
                        kept += 1
        for filename in new_files:
            out_tar.add(os.path.join(HTML_DIR, filename), arcname=filename)

    os.replace(tmp_path, out_path)  # atomic: batch only counts as done when complete
    for filename in new_files:
        os.remove(os.path.join(HTML_DIR, filename))
    print(
        f"Archived {os.path.basename(out_path)}: {len(new_files)} new + {kept} old pages"
    )


# ---------------------------------------------------------------- main


def needs_crawl(thread_id: int, lastmod: dt.datetime | None, old_ids: set[int]) -> bool:
    return thread_id not in old_ids or lastmod is None or lastmod >= CUTOFF


async def crawl(fetcher: BrowserFetcher) -> None:
    lastmods = await get_thread_lastmods(fetcher)
    print(f"{len(lastmods)} threads in sitemap")
    if not lastmods:
        print("!!! Empty sitemap, aborting")
        return

    by_batch: dict[int, dict[int, dt.datetime | None]] = defaultdict(dict)
    for thread_id, lastmod in lastmods.items():
        by_batch[thread_id // BATCH_SIZE * BATCH_SIZE][thread_id] = lastmod

    old_ends = [
        int(os.path.basename(p).split("_")[2].split(".")[0])
        for p in glob.glob(os.path.join(OLD_ARCHIVE_DIR, "threads_*.tar.xz"))
    ]
    max_id = max([*lastmods, *old_ends])
    archive_task: asyncio.Task | None = None

    for batch_start in range(0, max_id + 1, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE - 1, max_id)
        out_path = os.path.join(
            NEW_ARCHIVE_DIR, f"threads_{batch_start:07d}_{batch_end:07d}.tar.xz"
        )
        if os.path.exists(out_path):
            continue

        old_path = find_old_archive(batch_start)
        old_ids = (
            await asyncio.to_thread(old_archive_thread_ids, old_path)
            if old_path
            else set()
        )
        done = thread_ids_on_disk(batch_start, batch_end)
        todo = [
            tid
            for tid, lastmod in by_batch[batch_start].items()
            if needs_crawl(tid, lastmod, old_ids) and tid not in done
        ]

        if not todo and not done:
            if old_path:
                link_or_copy(old_path, out_path)
                print(f"Batch {batch_start}-{batch_end}: unchanged, reused old archive")
            continue

        print(f"Batch {batch_start}-{batch_end}: crawling {len(todo)} threads")
        stamp = dt.datetime.now().strftime("%Y%m%d")
        results = await asyncio.gather(*(crawl_thread(fetcher, t, stamp) for t in todo))
        print(f"Batch {batch_start}-{batch_end}: {sum(results)}/{len(todo)} threads ok")

        # Compress this batch in background while the next batch crawls
        if archive_task:
            await archive_task
        archive_task = asyncio.create_task(
            asyncio.to_thread(
                write_batch_archive, batch_start, batch_end, old_path, out_path
            )
        )

    if archive_task:
        await archive_task


async def main() -> None:
    os.makedirs(HTML_DIR, exist_ok=True)
    os.makedirs(NEW_ARCHIVE_DIR, exist_ok=True)

    async with async_playwright() as playwright:
        # Attach to the Chrome you started yourself; no automation flags at launch
        browser = await playwright.chromium.connect_over_cdp("http://localhost:9222")
        context = browser.contexts[0]
        page = next((p for p in context.pages if "incels.is" in p.url), None)
        if page is None:
            page = await context.new_page()
            await page.goto(BASE_URL)

        print(">>> Solve the challenge in the Chrome window if one shows.")
        await wait_until_cleared(page)
        print(">>> Cleared, starting crawl.")
        await crawl(BrowserFetcher(context, page))
        # No close(): leaves your Chrome running, playwright just disconnects


if __name__ == "__main__":
    asyncio.run(main())
