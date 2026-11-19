"""Download public web pages into a corpus folder as markdown-ish text.
    python bench/real/fetch_corpus.py urls.txt corpus/
urls.txt: one URL per line ('#' comments). Respect each site's terms/robots.txt and licence; keep the delay polite.
NOTE: written without network access in the authoring sandbox. The HTML->text conversion is tested; fetching is not."""
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from docqa.loaders import _Strip  # noqa: E402


def html_to_md(html: str) -> str:
    p = _Strip()
    p.feed(html)
    text = "".join(p.out)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def slug(url: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"^https?://", "", url.lower())).strip("-")[:80]


def main(urls_file: str, out_dir: str, delay: float = 1.0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for line in open(urls_file):
        url = line.split("#")[0].strip()
        if not url:
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "docqa-eval/1.0 (personal research)"})
            body = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
            (out / f"{slug(url)}.md").write_text(f"# Source: {url}\n\n" + html_to_md(body))
            print("ok  ", url)
        except Exception as e:
            print("FAIL", url, e)
        time.sleep(delay)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "corpus")
