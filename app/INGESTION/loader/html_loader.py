from bs4 import BeautifulSoup
import logfire

UNWANTED_TAGS = [
    "script", "style", "noscript", "iframe", "object", "embed",
    "nav", "footer", "header", "aside", "svg", "canvas", "head",
]

def parser_html(filepath: str) -> str:
    with logfire.span("Reading HTML file", path=filepath):
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f.read(), "html.parser")

            for tag in soup(UNWANTED_TAGS):
                tag.decompose()

            text = soup.get_text(separator="\n")
            lines = (" ".join(line.split()) for line in text.splitlines())
            return "\n".join(line for line in lines if line)
        except Exception:
            logfire.exception("HTML parsing failed", path=filepath)
            raise




