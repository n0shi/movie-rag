"""ETL step 1: film facts from Wikidata -> data/raw/films.json

Which films: the most popular ones (by number of Wikipedia language editions, "sitelinks")
that have an English Wikipedia article (step 2 takes the plot text from it).

Run:  python -m etl.fetch_wikidata          (takes ~15 minutes)
"""
import json
import time
from urllib.parse import unquote

import requests

from movierag import config

ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {"User-Agent": config.HTTP_USER_AGENT, "Accept": "application/sparql-results+json"}
LIMIT = 3000  # how many films
BATCH = 150  # films per query (the endpoint stops queries after 60 s)
MAX_CAST = 12  # keep the best-known actors only

# Animated films are typed "animated feature film" / "anime film", not "film": we ask for each type.
FILM_TYPES = ["Q11424", "Q24869", "Q29168811", "Q202866", "Q20650540"] # film, feature film, animated feature film, animated film, anime film.


# Which films: instance of the type, popular enough, with an English Wikipedia article.
SELECT_FILMS = """
SELECT ?film ?sl WHERE {{
  ?film wdt:P31 wd:{type} ;            # the item is an instance of this film type
        wikibase:sitelinks ?sl .       # in how many Wikipedia languages it has an article
  FILTER(?sl >= 20)                    # skip little-known films
  ?article schema:about ?film ;        # it must have an article ...
           schema:isPartOf <https://en.wikipedia.org/> .   # ... in the English Wikipedia
}} ORDER BY DESC(?sl) LIMIT {limit}"""

# One value per film: title, article, release date, runtime.
BASIC = """
SELECT ?film ?filmLabel ?article ?date ?duration WHERE {{
  VALUES ?film {{ {values} }}          # the films of this batch: wd:Q25188 wd:Q44578 ...
  ?article schema:about ?film ; schema:isPartOf <https://en.wikipedia.org/> .
  OPTIONAL {{ ?film wdt:P577 ?date }}      # release date (OPTIONAL: keep the film if it has none)
  OPTIONAL {{ ?film wdt:P2047 ?duration }} # runtime in minutes
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}   # adds ?filmLabel
}}"""

# Many values per film: asked one property at a time (all together would multiply the rows:
# 21 actors x 8 genres x 7 awards = 1176 rows instead of 36).
MULTI = """
SELECT ?film ?v ?vLabel ?vsl WHERE {{
  VALUES ?film {{ {values} }}
  ?film wdt:{prop} ?v .                    # e.g. P161 = cast member
  OPTIONAL {{ ?v wikibase:sitelinks ?vsl }} # how well-known the actor/genre/... is
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}
}}"""
MULTI_PROPS = {"directors": "P57", "cast": "P161", "genres": "P136", "countries": "P495",
               "studios": "P272", "awards": "P166", "instance_of": "P31"}

# An award category ("Academy Award for Best Cinematography") belongs to a family ("Academy Awards").
AWARD_FAMILY = """
SELECT ?award ?family ?familyLabel WHERE {{
  VALUES ?award {{ {values} }}
  {{ ?award wdt:P361 ?family }} UNION {{ ?award wdt:P31 ?family }}   # "part of" or "instance of"
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}
}}"""


def sparql(query: str) -> list[dict]:
    """Run a query; on "too many requests" / server errors wait and try again (up to 4 times)."""
    for attempt in range(4):
        try:
            r = requests.post(ENDPOINT, data={"query": query}, headers=HEADERS, timeout=120)
            if r.status_code == 200:
                return r.json()["results"]["bindings"]
            print(f"  HTTP {r.status_code}, retrying")
        except requests.RequestException as e:
            print(f"  network error {e}, retrying")
        time.sleep(10 * (attempt + 1))
    raise RuntimeError("Wikidata query failed")


def qid(uri: str) -> str:
    return uri.rsplit("/", 1)[1]  # "http://www.wikidata.org/entity/Q25188" -> "Q25188"


def val(row: dict, key: str):
    return row[key]["value"] if key in row else None  # OPTIONAL fields can be missing


def values(qids) -> str:
    return " ".join(f"wd:{q}" for q in qids)  # ["Q1", "Q2"] -> "wd:Q1 wd:Q2"


def has_label(label, q) -> bool:
    return bool(label) and label != q  # with no English name Wikidata returns the id itself


def main():
    # 1. which films: the most popular over all film types
    popularity = {}
    for film_type in FILM_TYPES:
        for r in sparql(SELECT_FILMS.format(type=film_type, limit=LIMIT)):
            popularity[qid(val(r, "film"))] = int(val(r, "sl"))
    top = sorted(popularity, key=popularity.get, reverse=True)[:LIMIT]
    films = {q: {"qid": q} for q in top}
    print(f"{len(films)} films selected")

    # 2. their facts, 150 films per query
    for start in range(0, len(top), BATCH):
        batch = values(top[start : start + BATCH])
        for r in sparql(BASIC.format(values=batch)):
            f = films[qid(val(r, "film"))]
            f["title"] = val(r, "filmLabel")
            f["wikipedia_title"] = unquote(val(r, "article").rsplit("/wiki/", 1)[1]).replace("_", " ")
            if val(r, "date") and val(r, "date")[:4].isdigit():  # several release dates: keep the earliest
                f["year"] = min(int(val(r, "date")[:4]), f.get("year", 9999))
            if val(r, "duration"):
                f["runtime"] = int(float(val(r, "duration")))

        for field, prop in MULTI_PROPS.items():
            found = {}  # film -> {value id -> value}; the dict also removes duplicate rows
            for r in sparql(MULTI.format(values=batch, prop=prop)):
                if has_label(val(r, "vLabel"), qid(val(r, "v"))):
                    item = {"qid": qid(val(r, "v")), "label": val(r, "vLabel"), "sl": int(val(r, "vsl") or 0)} # "qid": "Q38111", "label": "Leonardo DiCaprio", "sl": 150
                    found.setdefault(qid(val(r, "film")), {})[item["qid"]] = item
            for film_id, items in found.items():
                items = sorted(items.values(), key=lambda x: -x["sl"])  # best-known first
                if field == "cast":
                    items = items[:MAX_CAST]
                films[film_id][field] = [{"qid": i["qid"], "label": i["label"]} for i in items]
        print(f"  {min(start + BATCH, len(top))}/{len(top)}")

    # # 3. award families, 300 award categories per query
    # awards = sorted({a["qid"] for f in films.values() for a in f.get("awards", [])})
    # families = {}
    # for start in range(0, len(awards), 300):
    #     for r in sparql(AWARD_FAMILY.format(values=values(awards[start : start + 300]))):
    #         if has_label(val(r, "familyLabel"), qid(val(r, "family"))):
    #             families.setdefault(qid(val(r, "award")), []).append(
    #                 {"qid": qid(val(r, "family")), "label": val(r, "familyLabel")})
    # for f in films.values():
    #     for a in f.get("awards", []):
    #         a["families"] = families.get(a["qid"], [])

    # result = [films[q] for q in top if has_label(films[q].get("title"), q)]
    # config.FILMS_JSON.parent.mkdir(parents=True, exist_ok=True)
    # config.FILMS_JSON.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    # print(f"Saved {len(result)} films to {config.FILMS_JSON}")


if __name__ == "__main__":
    main()
