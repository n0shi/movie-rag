"""ETL step 3: build the knowledge graph -> data/graph/abox.ttl and data/graph/inferred.nt

TBox = the schema: classes, properties, axioms (our Protégé ontology + extension.ttl).
ABox = the facts about concrete things: "Inception is a film, directed by Nolan, from 2010".

What this script does:
  1. load the TBox
  2. create the ABox from data/raw/films.json: one individual per film, person, genre, studio, award
  3. put films into eras (Blockbuster_Era_Work ...) using the year limits written in the ontology
     (the reasoner cannot do this part, see era_rules)
  4. link real films/people to the classes made in Protégé: the real Inception gets type :Inception
  5. run the OWL RL reasoner: it adds every fact that follows from the axioms
     (inverse properties, property chains, Oscar_Winner, Nolan_Film, Anime ...)

Run:  python -m etl.build_graph          (takes ~5 minutes)
"""
import json
import re

import owlrl
from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection

from movierag import config

EX = Namespace(config.NS)  # EX.directedBy = the full URI of :directedBy in our ontology

# Wikidata has hundreds of genre names ("heist film", "science fiction action film").
# These rules map a genre name to our genre classes; one name can match several rules.
GENRE_RULES = [
    (r"superhero", "Superhero"), (r"heist|caper", "Heist"), (r"romantic comedy", "Romantic_Comedy"),
    (r"neo-noir", "Neo_Noir"), (r"psychological thriller", "Psychological_Thriller"),
    (r"cyberpunk", "Cyberpunk"), (r"slasher", "Slasher"),
    (r"thriller", "Thriller"), (r"crime|gangster|mafia|film noir", "Crime"), (r"drama", "Drama"),
    (r"fantasy", "Fantasy"), (r"romance|romantic", "Romance"),
    (r"science fiction|sci-fi|space opera|dystopian", "Science_Fiction"),
    (r"action|martial arts", "Action"), (r"adventure|swashbuckler", "Adventure"),
    (r"comedy|parody|satire", "Comedy"), (r"horror|zombie|vampire", "Horror"),
    (r"mystery|detective", "Mystery"), (r"\bwar\b", "War"), (r"western", "Western"),
    (r"musical", "Musical"), (r"biographical|biopic", "Biographical"), (r"family|children", "Family"),
]

# The ontology writes "USA" (e.g. Inception: countryOfOrigin "USA"), Wikidata writes "United States"
COUNTRY_NAMES = {"United States": "USA", "United States of America": "USA", "United Kingdom": "UK"}


def is_animation(label: str) -> bool:
    """'animated feature film', 'anime film' -> True; 'live-action/animated film' -> False."""
    label = label.lower()
    return ("animat" in label or "anime" in label) and "live-action" not in label


def norm(text: str) -> str:
    """For comparing names: 'Warner Bros. Pictures' -> 'warner bros pictures'."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def local(uri) -> str:
    """The short name of a URI: '...film-series-ontology#Inception' -> 'Inception'."""
    return str(uri).split("#")[-1]


def load_tbox() -> Graph:
    """The schema: our Protégé ontology (unchanged)"""
    g = Graph()
    g.parse(config.ONTOLOGY_FILE, format="xml")  # Protégé saves RDF/XML
    g.parse(config.EXTENSION_FILE, format="turtle")
    return g


def era_rules(tbox: Graph) -> list[tuple]:
    """Read the year limits of the era classes from the ontology.

    The ontology says e.g.  Blockbuster_Era_Work = Famous_Work and releaseYear in [1980, 2000)
                            Blockbuster_Era_Work is releasedDuring some Blockbuster_Era
    The OWL RL reasoner does not support year ranges like this, so we read them here and
    apply them in add_film(). The years stay in the ontology: change them in Protégé and
    the result changes too.

    Returns [(work_class, era_class, first_year, end_year), ...], e.g.
            [(Blockbuster_Era_Work, Blockbuster_Era, 1980, 2000), ...]
    """
    rules = []
    for work_cls in tbox.subjects(RDFS.subClassOf, EX.Work_by_Era):  # every era class
        lo = hi = era = None
        # the year range is inside: equivalentClass -> intersectionOf -> releaseYear restriction
        for eq in tbox.objects(work_cls, OWL.equivalentClass):
            for member in Collection(tbox, tbox.value(eq, OWL.intersectionOf)):
                if tbox.value(member, OWL.onProperty) != EX.releaseYear:
                    continue
                datatype = tbox.value(member, OWL.someValuesFrom)
                for facet in Collection(tbox, tbox.value(datatype, OWL.withRestrictions)):
                    for p, o in tbox.predicate_objects(facet):
                        if p == XSD.minInclusive: lo = int(o)  # year >= o
                        elif p == XSD.minExclusive: lo = int(o) + 1  # year > o
                        elif p == XSD.maxExclusive: hi = int(o)  # year < o
                        elif p == XSD.maxInclusive: hi = int(o) + 1  # year <= o
        # the era itself: "releasedDuring some Blockbuster_Era"
        for sup in tbox.objects(work_cls, RDFS.subClassOf):
            if tbox.value(sup, OWL.onProperty) == EX.releasedDuring:
                era = tbox.value(sup, OWL.someValuesFrom)
        rules.append((work_cls, era, lo, hi))
    return rules


def handmade_classes(tbox: Graph) -> tuple[dict, dict]:
    """The classes made in Protégé for concrete films and people (Inception, Christopher_Nolan ...).
    Returns ({"inception": (:Inception, 2010), ...}, {"christopher nolan": :Christopher_Nolan, ...})."""
    works, people = {}, {}
    # films: subclasses of Famous_Work that are not defined classes (Oscar_Winner etc. have equivalentClass)
    for c in tbox.subjects(RDFS.subClassOf, EX.Famous_Work):
        if isinstance(c, URIRef) and (c, OWL.equivalentClass, None) not in tbox:
            year = None  # the year tells Titanic 1997 from Titanic 1953
            for sup in tbox.objects(c, RDFS.subClassOf):
                if tbox.value(sup, OWL.onProperty) == EX.releaseYear:
                    year = int(tbox.value(sup, OWL.hasValue))
            works[norm(local(c))] = (c, year)
    # people: all subclasses of Person at any depth, except the general ones
    for c in tbox.transitive_subjects(RDFS.subClassOf, EX.Person):
        if isinstance(c, URIRef) and c not in (EX.Person, EX.Actor, EX.Director):
            people[norm(local(c))] = c
    return works, people


def existing_individuals(tbox: Graph, cls) -> dict:
    """Individuals already in the ontology, e.g. studios {"warner bros": :Warner_Bros, ...}."""
    return {norm(local(i)): i for i in tbox.subjects(RDF.type, cls) if isinstance(i, URIRef)}


def match_existing(label: str, existing: dict):
    """Find an existing individual by name: 'Warner Bros. Pictures' -> :Warner_Bros,
    'Academy Awards' -> :Academy_Award. Returns None if there is none."""
    n = norm(label)
    for key, uri in existing.items():
        if n.startswith(key) or key.startswith(n):
            return uri
    return None


class AboxBuilder:
    """Turns the films from films.json into triples (the ABox)."""

    def __init__(self, tbox: Graph):
        self.g = Graph()  # the ABox we are building
        self.g.bind("", EX)  # write ":Inception" instead of the full URI in the .ttl file
        self.studios = existing_individuals(tbox, EX.Studio)  # :Warner_Bros, :Miramax ...
        self.awards = existing_individuals(tbox, EX.Award)  # :Academy_Award, :Primetime_Emmy_Award
        self.eras = era_rules(tbox)
        self.work_classes, self.person_classes = handmade_classes(tbox)

    def node(self, prefix: str, item: dict, types=()) -> URIRef:
        """Create an individual once. The URI is built from the Wikidata id (:person_Q25191),
        so Nolan in 13 films is one node, not 13."""
        uri = EX[f"{prefix}_{item['qid']}"]
        if (uri, RDFS.label, None) not in self.g:  # not created yet
            self.g.add((uri, RDF.type, OWL.NamedIndividual))
            self.g.add((uri, RDFS.label, Literal(item["label"])))
            for t in types:
                self.g.add((uri, RDF.type, t))
        return uri

    def person(self, item: dict) -> URIRef:
        uri = self.node("person", item)
        # Actor / Director types are not written here: the reasoner gets them from the property ranges
        cls = self.person_classes.get(norm(item["label"]))
        if cls is not None:  # the real Christopher Nolan gets type :Christopher_Nolan
            self.g.add((uri, RDF.type, cls))
        return uri

    def genre_types(self, label: str) -> list:
        """'science fiction action film' -> [:Science_Fiction, :Action]; no match -> [:Genre]."""
        types = [EX[cls] for pattern, cls in GENRE_RULES if re.search(pattern, label.lower())]
        return types or [EX.Genre]

    def award(self, item: dict) -> URIRef:
        """An award category + "partOfAward" links to its family:
        'Academy Award for Best Cinematography' partOfAward :Academy_Award."""
        uri = self.node("award", item, [EX.Award])
        for fam in item.get("families", []):
            # keep real award names ("Academy Awards"), skip general classes ("award for best film")
            if not fam["label"][:1].isupper() or not re.search(r"awards?$", fam["label"], re.I):
                continue
            fam_uri = match_existing(fam["label"], self.awards) or self.node("award", fam, [EX.Award])
            if fam_uri != uri:
                self.g.add((uri, EX.partOfAward, fam_uri))
        return uri

    def add_film(self, f: dict):
        """All triples about one film."""
        g = self.g
        film = self.node("film", {"qid": f["qid"], "label": f["title"]}, [EX.Famous_Work])

        # numbers and texts (Literals)
        year = f.get("year")
        if year:
            g.add((film, EX.releaseYear, Literal(year, datatype=XSD.integer)))
        if f.get("runtime"):
            g.add((film, EX.runtimeMinutes, Literal(f["runtime"], datatype=XSD.integer)))
        for c in f.get("countries", []):
            g.add((film, EX.countryOfOrigin, Literal(COUNTRY_NAMES.get(c["label"], c["label"]))))

        # type of work: animated or live-action (the Anime class needs this)
        labels = [i["label"] for i in f.get("instance_of", []) + f.get("genres", [])]
        animated = any(is_animation(label) for label in labels)
        g.add((film, EX.isOfType, EX.AnimatedFilmType if animated else EX.LiveActionFilmType))

        # links to other individuals
        for d in f.get("directors", []):
            g.add((film, EX.directedBy, self.person(d)))
        for a in f.get("cast", []):
            g.add((film, EX.hasActor, self.person(a)))
        for gen in f.get("genres", []):
            if is_animation(gen["label"]):
                continue  # in this ontology animation is a type of work, not a genre
            g.add((film, EX.hasGenre, self.node("genre", gen, self.genre_types(gen["label"]))))
        for s in f.get("studios", []):
            # use the studio from the ontology if it exists, otherwise a new individual
            studio = match_existing(s["label"], self.studios) or self.node("studio", s, [EX.Studio])
            g.add((film, EX.producedBy, studio))
        for a in f.get("awards", []):
            g.add((film, EX.wonAward, self.award(a)))

        # eras: apply the year limits read from the ontology
        if year:
            for work_cls, era, lo, hi in self.eras:
                if (lo is None or year >= lo) and (hi is None or year < hi):
                    g.add((film, RDF.type, work_cls))  # e.g. :Digital_Era_Work
                    if era is not None:
                        # one individual per era (:period_Digital_Era) and a link to it
                        period = EX[f"period_{local(era)}"]
                        g.add((period, RDF.type, OWL.NamedIndividual))
                        g.add((period, RDF.type, era))
                        g.add((period, RDFS.label, Literal(local(era).replace("_", " "))))
                        g.add((film, EX.releasedDuring, period))

        # the real film gets the type of the class made in Protégé (same name and year),
        # so the axioms written for that class apply to it
        match = self.work_classes.get(norm(f["title"]))
        if match and (match[1] is None or match[1] == year):
            g.add((film, RDF.type, match[0]))


def reason(graph: Graph) -> None:
    """Run the OWL RL reasoner: it applies the OWL rules again and again until nothing new
    follows, and adds the new triples to the graph."""
    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics, axiomatic_triples=False, datatype_axioms=False).expand(graph)
    # Remove triples we never use or cannot save:
    #  * "x sameAs x" - owlrl adds it for every node
    #  * triples with a number as subject ("2010" type integer) - not allowed in an .nt file
    #  * membership in anonymous classes ("Nolan is in [activeIn some Digital_Era]") and in
    #    owl:Thing - correct, but ~70% of all new triples and never asked for
    for s, p, o in list(graph):
        if (isinstance(s, Literal) or (p == OWL.sameAs and s == o)
                or (p == RDF.type and not isinstance(s, BNode) and (isinstance(o, BNode) or o == OWL.Thing))):
            graph.remove((s, p, o))


def main():
    # 1-4: schema + facts
    tbox = load_tbox()
    films = json.loads(config.FILMS_JSON.read_text(encoding="utf-8"))
    builder = AboxBuilder(tbox)
    for f in films:
        builder.add_film(f)
    abox = builder.g
    config.ABOX_TTL.parent.mkdir(parents=True, exist_ok=True)
    abox.serialize(config.ABOX_TTL, format="turtle")  # only our facts; can be opened in Protégé
    print(f"TBox {len(tbox)} triples, ABox {len(abox)} triples for {len(films)} films")

    # 5: reasoning over schema + facts together
    full = Graph()
    full.bind("", EX) #<http://www.semanticweb.org/ruslan/ontologies/2026/9/film-series-ontology#Inception>
    full += tbox
    full += abox
    before = len(full)
    reason(full)  # takes ~5 minutes
    print(f"Reasoning: {before} -> {len(full)} triples")
    for name in ["Actor", "Director", "Oscar_Winner", "Nolan_Film", "Anime", "Blockbuster_Era_Work"]:
        print(f"  {name}: {len(set(full.subjects(RDF.type, EX[name])))}")
    full.serialize(config.INFERRED_NT, format="nt", encoding="utf-8")  # N-Triples: one triple per line
    print(f"Saved {config.INFERRED_NT}")


if __name__ == "__main__":
    main()
