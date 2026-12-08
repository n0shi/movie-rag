"""ETL step 2: plot texts and posters from English Wikipedia -> data/raw/plots.jsonl

For every film we keep two pieces of text:
  * the lead: the intro of the article (genre, director, stars, reception)
  * the plot: the "Plot" section (or "Synopsis" / "Premise")
and the poster (the main picture of the article).

Wikipedia limits how often we may call it, so we ask for 50 articles in one request.
The articles come as wikitext (Wikipedia's markup language), so we clean it ourselves.

Run:  python -m etl.fetch_plots          (takes ~2 minutes)
"""
import html
import json
import re
import time

import requests

from movierag import config

API = "https://en.wikipedia.org/w/api.php"
BATCH = 50  # articles per request (the maximum for normal users)

# Names the plot section can have in different articles
PLOT_HEADINGS = ("plot", "synopsis", "premise", "plot summary", "summary", "story", "storyline")

# A heading line in wikitext: "== Plot ==" (section) or "=== Filming ===" (sub-section).
# Group 1 = the "=" signs (their count is the level), group 2 = the heading text.
HEADING_RE = re.compile(r"^(==+)\s*(.+?)\s*\1\s*$", re.M)

# One connection for all requests; Wikipedia asks every program to send a User-Agent
session = requests.Session()
session.headers.update({"User-Agent": config.HTTP_USER_AGENT})


def get(params: dict) -> dict:
    """Call the Wikipedia API. If it says "too many requests" or fails, wait and try again."""
    params = {**params, "action": "query", "format": "json", "formatversion": 2,
              "redirects": 1}  # redirects=1: if an article was renamed, follow it to the new name
    reason = ""
    for attempt in range(6):
        retry_after = 0
        try:
            r = session.get(API, params=params, timeout=120)
            retry_after = int(r.headers.get("Retry-After", 0) or 0)  # seconds the server wants us to wait
            data = r.json() if r.status_code == 200 else {}
            if data and "error" not in data:
                return data
            reason = data.get("error", {}).get("code") if data else f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as e:
            reason = type(e).__name__
        wait = max(retry_after, 2 ** attempt)  # wait 1, 2, 4, 8 ... seconds (or what the server asked)
        print(f"  {reason}; waiting {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"Wikipedia API failed: {reason}")


# ------------------------------------------------------------------ wikitext -> plain text
def strip_nested(text: str, open_: str, close_: str) -> str:
    """Remove blocks like {{...}}, also blocks inside blocks (an infobox contains other {{...}}).
    A regex cannot count nesting, so we walk through the text and count the depth."""
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith(open_, i):  # a block starts: one level deeper
            depth += 1
            i += len(open_)
        elif depth and text.startswith(close_, i):  # a block ends: one level up
            depth -= 1
            i += len(close_)
        else:
            if depth == 0:  # keep the character only when we are outside all blocks
                out.append(text[i])
            i += 1
    return "".join(out)


def clean_wikitext(text: str) -> str:
    """Turn wikitext into plain text."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)  # comments
    text = re.sub(r"<ref[^>]*/>", "", text)  # references: <ref name="x"/>
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)  # references: <ref>...</ref>
    text = strip_nested(text, "{{", "}}")  # templates, e.g. the infobox
    text = strip_nested(text, "{|", "|}")  # tables
    # links: [[Christopher Nolan]] -> Christopher Nolan, [[Leonardo DiCaprio|DiCaprio]] -> DiCaprio
    # (repeated, because a file caption can contain a link inside a link)
    text = re.sub(r"\[\[(?:File|Image|Category):[^\[\]]*\]\]", "", text)  # pictures and categories
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)  # [https://site.com Site] -> Site
    text = re.sub(r"\[https?://\S+\]", "", text)  # [https://site.com] -> nothing
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)  # other HTML tags: <small>, <br> ...
    text = re.sub(r"'{2,}", "", text)  # ''italic'' and '''bold''' marks
    text = text.replace(chr(160), " ")  # non-breaking space -> normal space
    text = re.sub(r"[ \t]+", " ", text)  # many spaces -> one
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()  # many empty lines -> one


def split_sections(wikitext: str) -> tuple[str, str]:
    """Cut the lead and the plot section out of an article. Returns (lead, plot) as plain text."""
    matches = list(HEADING_RE.finditer(wikitext))  # all headings of the article
    lead = wikitext[: matches[0].start()] if matches else wikitext  # lead = text before the first heading
    plot = ""
    for i, m in enumerate(matches):
        # a level-2 heading ("== Plot ==") with a plot-like name
        if len(m.group(1)) == 2 and m.group(2).strip().lower() in PLOT_HEADINGS:
            # the section ends at the next level-2 heading (or at the end of the article)
            end = next((n.start() for n in matches[i + 1 :] if len(n.group(1)) == 2), len(wikitext))
            plot = HEADING_RE.sub("", wikitext[m.end() : end])  # remove sub-headings, keep their text
            break
    return clean_wikitext(lead), clean_wikitext(plot)


# ------------------------------------------------------------------ download
def fetch_batch(titles: list[str]) -> dict[str, dict]:
    """Download up to 50 articles: {title: {"wikitext": ..., "poster": ...}}."""
    params = {
        "prop": "revisions|pageimages",  # two things at once: the article text and its main picture
        "rvprop": "content", "rvslots": "main",  # the text of the latest version
        "piprop": "thumbnail", "pithumbsize": 300,  # picture 300 px wide
        "pilicense": "any",  # posters are not free images; without this the API skips them
        "pilimit": BATCH,
        "titles": "|".join(titles),  # "Inception|Titanic (1997 film)|..."
    }
    pages = {}
    back = {}  # the API may rename a title (redirect): new name -> the name we asked for
    while True:
        data = get(params)
        q = data.get("query", {})
        for item in q.get("normalized", []) + q.get("redirects", []):
            back[item["to"]] = back.get(item["from"], item["from"])
        for page in q.get("pages", []):
            entry = pages.setdefault(back.get(page["title"], page["title"]), {})  # store under our name
            if page.get("revisions"):
                entry["wikitext"] = page["revisions"][0]["slots"]["main"]["content"]
            if "thumbnail" in page:
                entry["poster"] = page["thumbnail"]["source"]
        # a big answer can come in parts: "continue" says where the next part starts
        if "continue" not in data:
            return pages
        params = {**params, **data["continue"]}


def main():
    films = json.loads(config.FILMS_JSON.read_text(encoding="utf-8"))  # the result of step 1
    rows = []
    for start in range(0, len(films), BATCH):
        batch = films[start : start + BATCH]
        pages = fetch_batch([f["wikipedia_title"] for f in batch])
        for f in batch:
            page = pages.get(f["wikipedia_title"], {})  # {} if the article was not found
            lead, plot = split_sections(page.get("wikitext", ""))
            rows.append({"qid": f["qid"], "title": f["title"], "lead": lead, "plot": plot,
                         "poster": page.get("poster")})
        print(f"  {start + len(batch)}/{len(films)}")
        time.sleep(1)  # a short pause between requests, to be polite to Wikipedia

    # JSON Lines: one film per line
    with config.PLOTS_JSONL.open("w", encoding="utf-8") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} films: {sum(1 for r in rows if r['plot'])} with a plot section, "
          f"{sum(1 for r in rows if r['poster'])} with a poster")


if __name__ == "__main__":
    main()
