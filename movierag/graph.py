"""The knowledge graph at question time: find films/people by name, read facts, run SPARQL.

The graph file already contains everything the reasoner derived (etl/build_graph.py did that),
so here we only read from it. We also load the ABox (only the facts our ETL wrote) to know
which facts were derived by the reasoner: the chat marks them "(inferred)".
"""
import json
import re

from rapidfuzz import fuzz, process
from rdflib import RDF, RDFS, Graph, Literal, Namespace, URIRef

from movierag import config

EX = Namespace(config.NS)
PREFIX = f"PREFIX : <{config.NS}>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"

# Other words people use for our genre classes
GENRE_SYNONYMS = {"sci fi": "Science_Fiction", "scifi": "Science_Fiction", "sf": "Science_Fiction",
                  "romcom": "Romantic_Comedy", "rom com": "Romantic_Comedy", "noir": "Neo_Noir",
                  "superhero": "Superhero", "biopic": "Biographical", "romantic": "Romance",
                  "kids": "Family", "children": "Family", "detective": "Mystery", "scary": "Horror"}
# The graph stores "USA" / "UK" (as in the ontology) and full names for other countries
COUNTRY_SYNONYMS = {"us": "USA", "united states": "USA", "america": "USA", "american": "USA",
                    "uk": "UK", "united kingdom": "UK", "britain": "UK", "british": "UK",
                    "japanese": "Japan", "french": "France", "korean": "South Korea", "chinese": "People's Republic of China"}
# The defined classes of the ontology, with a short description for the LLM,
# so it can pick a class when the question asks for it ("Oscar-winning" -> Oscar_Winner)
CLASS_HINTS = {
    "Oscar_Winner": "won at least one Academy Award (Oscar)",
    "Nolan_Film": "directed by Christopher Nolan",
    "Anime": "Japanese animated work",
    "Classic_Cinema_Work": "released before 1980 (classic cinema era)",
    "New_Hollywood_Work": "released 1960-1979 (New Hollywood era)",
    "Contemporary_Cinema_Work": "released 1980 or later",
    "Blockbuster_Era_Work": "released 1980-1999 (blockbuster era)",
    "Digital_Era_Work": "released 2000-2012 (digital era)",
    "Streaming_Era_Work": "released 2013 or later (streaming era)",
}
# The film properties shown as facts, with readable names
FILM_PROPS = [
    ("directed by", EX.directedBy), ("starring", EX.hasActor), ("genre", EX.hasGenre),
    ("country", EX.countryOfOrigin), ("type", EX.isOfType), ("produced by", EX.producedBy),
    ("won award", EX.wonAward), ("released during", EX.releasedDuring), ("runtime (min)", EX.runtimeMinutes),
]


def norm(text: str) -> str:
    """For comparing names: 'The Lord of the Rings: The Two Towers' -> 'the lord of the rings the two towers'."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def local(uri) -> str:
    """The short name of a URI: '...#Oscar_Winner' -> 'Oscar_Winner'."""
    return str(uri).split("#")[-1]


class KnowledgeGraph:
    def __init__(self):
        self.g = Graph()  # everything: ontology + our facts + what the reasoner derived
        self.g.parse(config.INFERRED_NT, format="nt")
        self.asserted = Graph()  # only the facts our ETL wrote
        self.asserted.parse(config.ABOX_TTL, format="turtle")

        # films: {uri: {"qid", "label", "year"}}, in popularity order (films.json is sorted),
        # so when two films have the same title the better-known one wins ("Titanic" -> 1997)
        self.films = {}
        for f in json.loads(config.FILMS_JSON.read_text(encoding="utf-8")):
            uri = EX[f"film_{f['qid']}"]
            if (uri, RDFS.label, None) in self.g:
                self.films[uri] = {"qid": f["qid"], "label": f["title"], "year": f.get("year")}

        # people: {uri: name}, and how many films each one made (to prefer well-known people)
        self.persons = {}
        for s, label in self.g.subject_objects(RDFS.label):
            if local(s).startswith("person_"):
                self.persons[s] = str(label)
        self.person_film_count = {p: 0 for p in self.persons}
        for p in (EX.directedBy, EX.hasActor):
            for _, person in self.g.subject_objects(p):
                if person in self.person_film_count:
                    self.person_film_count[person] += 1

        # genre classes: {"science fiction": :Science_Fiction, "heist": :Heist, ...}
        genre_classes = set(self.g.transitive_subjects(RDFS.subClassOf, EX.Genre)) - {EX.Genre}
        self.genres = {norm(local(c).replace("_", " ")): c for c in genre_classes if isinstance(c, URIRef)}
        # defined classes that exist in the graph: {"Oscar_Winner": :Oscar_Winner, ...}
        self.defined_classes = {name: EX[name] for name in CLASS_HINTS if (EX[name], None, None) in self.g}

        # names for searching
        self._film_choices = {uri: norm(v["label"]) for uri, v in self.films.items()}
        self._person_choices = {uri: norm(label) for uri, label in self.persons.items()}
        # short film names: "The Lord of the Rings: The Fellowship of the Ring" -> "the fellowship of the ring",
        # "Star Wars: Episode IV - A New Hope" -> "a new hope"
        self._film_aliases = {}
        for uri, v in self.films.items():
            for part in re.split(r"[:–—]| - ", v["label"])[1:]:  # the parts after ":" or a dash
                alias = norm(re.sub(r"^\s*episode [ivx]+\s*", "", part, flags=re.I))
                if len(alias) >= 6:
                    self._film_aliases.setdefault(alias, uri)  # the more popular film keeps the alias

    # ----------------------------------------------------------------- small helpers
    def label(self, node) -> str:
        """Readable name of a node (its rdfs:label) or the text of a literal."""
        if isinstance(node, Literal):
            return str(node)
        lab = self.g.value(node, RDFS.label)
        return str(lab) if lab else local(node).replace("_", " ")

    def film_title(self, uri) -> str:
        """'Inception (2010)'."""
        f = self.films.get(uri)
        return f"{f['label']} ({f['year']})" if f and f.get("year") else self.label(uri)

    def is_inferred(self, s, p, o) -> bool:
        """True if the reasoner added this triple (our ETL did not write it)."""
        return (s, p, o) not in self.asserted

    def class_hints(self) -> str:
        """The class list for the LLM prompt."""
        return "\n".join(f"    - {name}: {CLASS_HINTS[name]}" for name in self.defined_classes)

    # ----------------------------------------------------------------- names -> graph nodes
    def link_film(self, name: str):
        """Film title from the question -> film node (or None)."""
        n = norm(name)
        for uri, title in self._film_choices.items():  # 1. exact title (the most popular film first)
            if title == n:
                return uri
        if n in self._film_aliases:  # 2. short name ("The Fellowship of the Ring")
            return self._film_aliases[n]
        # 3. similar title, allows small typos ("Incepton")
        hit = process.extractOne(n, self._film_choices, scorer=fuzz.ratio, score_cutoff=85)
        return hit[2] if hit else None

    def link_person(self, name: str):
        """Person name from the question -> person node (or None)."""
        tokens = norm(name).split()
        if not tokens:
            return None
        if len(tokens) == 1:
            # only a surname ("Nolan"): the person with that surname who made the most films
            hits = [p for p, label in self._person_choices.items() if label.split()[-1:] == tokens]
            return max(hits, key=lambda p: self.person_film_count.get(p, 0)) if hits else None
        # full name: compare whole names (allows typos and another word order, but not a partial
        # match, so a film character like "Keyser Soze" is not matched to a real person)
        hits = process.extract(" ".join(tokens), self._person_choices, scorer=fuzz.token_sort_ratio,
                               limit=8, score_cutoff=88)
        if not hits:
            return None
        best = max(hits, key=lambda h: (round(h[1]), self.person_film_count.get(h[2], 0)))
        return best[2]

    def link_genre(self, name: str):
        """'sci-fi movies' -> :Science_Fiction (or None)."""
        n = re.sub(r"\b(films?|movies?|cinema)\b", "", norm(name)).strip()
        if n in GENRE_SYNONYMS:
            return EX[GENRE_SYNONYMS[n]]
        if n in self.genres:
            return self.genres[n]
        hit = process.extractOne(n, self.genres, scorer=fuzz.ratio, score_cutoff=80)
        return hit[2] if hit else None

    def link_country(self, name: str | None):
        """'American' -> 'USA', 'japan' -> 'Japan'."""
        if not name:
            return None
        return COUNTRY_SYNONYMS.get(norm(name), name.strip().title() if name.islower() else name.strip())

    # ----------------------------------------------------------------- facts for the LLM
    def film_facts(self, film) -> list[dict]:
        """Facts about a film as short texts: [{"text": "Inception (2010) - directed by: ...", "inferred": False}]."""
        title = self.film_title(film)
        facts = []
        for pred_label, prop in FILM_PROPS:
            values = list(self.g.objects(film, prop))
            if prop == EX.hasActor:
                values = values[:10]
            # written facts and inferred facts go into separate lines
            for inferred in (False, True):
                vals = [v for v in values if self.is_inferred(film, prop, v) == inferred]
                if vals:
                    text = ", ".join(sorted(self.label(v) for v in vals))
                    facts.append({"text": f"{title} - {pred_label}: {text}", "inferred": inferred})
        # genre classes of the film's genres (e.g. "heist film" is a Heist, so also a Crime)
        genre_classes = {c for gnode in self.g.objects(film, EX.hasGenre) for c in self.g.objects(gnode, RDF.type)
                         if c in self.genres.values()}
        if genre_classes:
            facts.append({"text": f"{title} - genre classes: " + ", ".join(sorted(local(c) for c in genre_classes)),
                          "inferred": True})
        # ontology classes of the film (Oscar_Winner, Nolan_Film, Digital_Era_Work ...)
        classes = [c for c in self.g.objects(film, RDF.type)
                   if str(c).startswith(config.NS) and c != EX.Famous_Work]
        for inferred in (False, True):
            vals = [local(c) for c in classes if self.is_inferred(film, RDF.type, c) == inferred]
            if vals:
                facts.append({"text": f"{title} - ontology classes: " + ", ".join(sorted(vals)), "inferred": inferred})
        return facts

    def person_facts(self, person, max_films: int = 25) -> list[dict]:
        """Facts about a person: films (sorted by year), eras, classes."""
        name = self.label(person)
        facts = []
        # isDirectorOf / actsIn are never written by the ETL: the reasoner got them from owl:inverseOf
        for role, prop in (("directed", EX.isDirectorOf), ("acted in", EX.actsIn)):
            films = [f for f in self.g.objects(person, prop) if f in self.films]
            films.sort(key=lambda f: self.films[f].get("year") or 0)
            if films:
                shown = ", ".join(self.film_title(f) for f in films[:max_films])
                more = f" (+{len(films) - max_films} more)" if len(films) > max_films else ""
                facts.append({"text": f"{name} {role}: {shown}{more}",
                              "inferred": all(self.is_inferred(person, prop, f) for f in films)})
        # activeIn / madeWorkOfType come from property chains
        for pred_label, prop in (("active in era", EX.activeIn), ("made works of type", EX.madeWorkOfType)):
            vals = sorted({self.label(v) for v in self.g.objects(person, prop)})
            if vals:
                facts.append({"text": f"{name} - {pred_label}: {', '.join(vals)}", "inferred": True})
        types = sorted(local(t) for t in self.g.objects(person, RDF.type)
                       if str(t).startswith(config.NS) and t != EX.Person)
        if types:
            facts.append({"text": f"{name} - ontology classes: {', '.join(types)}", "inferred": True})
        return facts

    # ----------------------------------------------------------------- SPARQL filter
    def films_matching(self, people=(), genres=(), year_from=None, year_to=None, country=None, classes=()):
        """Build and run a SPARQL query from the conditions of the question.
        Returns (film nodes in popularity order, the SPARQL text) - the text is shown in the chat."""
        lines = ["SELECT DISTINCT ?film WHERE {", "  ?film a :Famous_Work ."]
        for p in people:  # the person directed it or acted in it
            lines.append(f"  ?film (:directedBy|:hasActor) <{p}> .")
        for i, gcls in enumerate(genres):
            # "?g a :Crime" is also true for heist films: the reasoner already wrote that
            lines.append(f"  ?film :hasGenre ?g{i} . ?g{i} a :{local(gcls)} .")
        if year_from is not None or year_to is not None:
            lines.append("  ?film :releaseYear ?year .")
            if year_from is not None:
                lines.append(f"  FILTER(?year >= {int(year_from)})")
            if year_to is not None:
                lines.append(f"  FILTER(?year <= {int(year_to)})")
        if country:
            lines.append(f'  ?film :countryOfOrigin "{country.replace(chr(34), "")}" .')  # chr(34) = "
        for c in classes:  # e.g. ":Oscar_Winner" - a class the reasoner computed
            lines.append(f"  ?film a :{local(c)} .")
        lines.append("}")
        query = "\n".join(lines)
        found = {row.film for row in self.g.query(PREFIX + query)}
        ordered = [f for f in self.films if f in found]  # keep the popularity order
        return ordered, query
