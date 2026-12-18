"""HTML reader (Phase 2): visible text only, via beautifulsoup4."""

from pathlib import Path


def _read_html_file(filepath: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(Path(filepath).read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
    return "\n".join(lines)
