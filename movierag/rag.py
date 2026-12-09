"""The RAG pipeline: question -> analysis -> knowledge graph -> text search -> answer.

  1. analyze   LLM turns the question into JSON (films, people, genres, years, ...)
  2. graph     names -> graph nodes, facts about them, SPARQL filter -> candidate films
  3. search    hybrid text search (vector + BM25 + reranker) inside the candidate films
  4. generate  LLM answers from graph facts + top documents, with citations
"""
import re

from movierag.graph import CLASS_HINTS, EX, KnowledgeGraph, local
from movierag.llm import LLM
from movierag.retrieval import Retriever

# Prompt for step 1: the LLM reads the question and returns its parts as JSON.
# {classes} is replaced with the list of ontology classes (see KnowledgeGraph.class_hints);
# {{ }} are normal braces (the string is a Python template).
ANALYZE_PROMPT = """You turn a user's question about movies into search constraints for a movie knowledge graph.
Return ONLY a JSON object with these keys:
  "films": titles of specific films the question is about (list of strings)
  "people": names of directors or actors mentioned (list of strings)
  "genres": genres asked for, e.g. "crime", "science fiction" (list of strings)
  "year_from": first year of the requested period, or null
  "year_to": last year of the requested period, or null
  "country": country of origin if the question asks for one, else null
  "classes": ontology classes the question asks for, chosen ONLY from this list (else []):
{classes}
  "plot_query": text to search for in plot descriptions, or "" if the question only asks for facts
                (who, when, which awards ...). Use the question's own words; never invent story details.
  "story_question": true if the question asks about the story of a film it names (plot summary,
                ending, characters, what happens, why someone does something), else false
Extract ONLY what the question states. Never add films, people, years or genres from your own
knowledge (if the question describes a plot, do not guess the film: put the description into plot_query).
Resolve references such as "it" or "that film" using the conversation history.

Examples:
Q: Who directed Pulp Fiction?
{{"films": ["Pulp Fiction"], "people": [], "genres": [], "year_from": null, "year_to": null, "country": null, "classes": [], "plot_query": "", "story_question": false}}
Q: 90s sci-fi movies about time travel
{{"films": [], "people": [], "genres": ["science fiction"], "year_from": 1990, "year_to": 1999, "country": null, "classes": [], "plot_query": "time travel", "story_question": false}}
Q: Which Christopher Nolan films won an Oscar?
{{"films": [], "people": ["Christopher Nolan"], "genres": [], "year_from": null, "year_to": null, "country": null, "classes": ["Oscar_Winner"], "plot_query": "", "story_question": false}}
Q: The movie where a man is stranded alone on Mars
{{"films": [], "people": [], "genres": [], "year_from": null, "year_to": null, "country": null, "classes": [], "plot_query": "a man is stranded alone on Mars and has to survive", "story_question": false}}
Q: How does Titanic end?
{{"films": ["Titanic"], "people": [], "genres": [], "year_from": null, "year_to": null, "country": null, "classes": [], "plot_query": "how does the film end, ending", "story_question": true}}
"""

# Prompt for step 4: the LLM writes the answer only from the facts and documents we give it.
ANSWER_PROMPT = """You are a movie assistant. Answer the question using ONLY the context below:
knowledge-graph facts (cite them as [KG]) and numbered Wikipedia excerpts (cite them as [1], [2], ...).
Rules:
- Put a citation after every factual statement. Cite only in the form [1] or [KG].
- Knowledge-graph facts are curated structured data: prefer them for names, years, awards and lists.
- A fact starting with "Complete answer list" is the full answer to a "which films" question:
  list EVERY film in it (even if no document mentions it) and cite [KG].
- A fact starting with "Candidate films" only lists films that match the year/genre/person filters,
  not the described story: name a film as an answer only if a document supports the story part.
- For questions about a film's story, retell it from the documents (they are in story order).
- If the context does not contain the answer, say "I don't know based on the available data." Never use outside knowledge.
- Answer in complete sentences: a few sentences or a short list.
- Write plain text without Markdown (no ** or #); for a list, start each line with "- "."""

MAX_LISTED = 30  # how many films of a SPARQL result are shown to the LLM
STORY_K = 7  # story questions: how many chunks of the named film are given to the LLM


class MovieRAG:
    def __init__(self):
        # loaded once when the server starts (~30 s)
        self.kg = KnowledgeGraph()
        self.retriever = Retriever()
        self.llm = LLM()

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        """The whole pipeline for one question. history = previous turns of the chat."""
        history = history or []
        analysis = self.analyze(question, history)  # 1. question -> JSON
        graph = self.graph_step(analysis)  # 2. graph facts + candidate films
        candidates = graph["candidates"]  # Wikidata ids to search in, or None = all films

        # 3. text search

        if analysis.get("story_question") and candidates and len(candidates) <= 3:
            # "How does Titanic end?": more chunks of that film, given to the LLM in story order
            query = f"{question} {analysis.get('plot_query') or ''}"
            docs = self.retriever.search(query, candidates, k=STORY_K, max_per_film=STORY_K)
            docs.sort(key=story_order(docs))
        else:
            docs = self.retriever.search(analysis.get("plot_query") or question, candidates)

        if not graph["films"]:
            # the question names no film ("Who directed the film where astronauts travel through a
            # wormhole?"): text search found the film, now the graph adds its director and cast
            graph["facts"] += self.facts_for_found_films(docs)

        answer = self.generate(question, history, graph["facts"], docs)  # 4. the answer
        # everything the chat page shows
        return {"answer": answer, "sources": docs, "facts": graph["facts"], "sparql": graph["sparql"]}

    # ----------------------------------------------------------------- 1. analyze
    def analyze(self, question: str, history: list[dict]) -> dict:
        convo = "".join(f"{m['role']}: {m['content'][:300]}\n" for m in history[-4:])
        user = (f"Conversation history:\n{convo}\n" if convo else "") + f"Q: {question}"
        try:
            return self.llm.chat_json([
                {"role": "system", "content": ANALYZE_PROMPT.format(classes=self.kg.class_hints())},
                {"role": "user", "content": user},
            ])
        except Exception as e:  # no usable answer: no graph constraints, search with the raw question
            print(f"Question analysis failed: {e}")
            return {"plot_query": question}

    # ----------------------------------------------------------------- 2. graph
    def graph_step(self, a: dict) -> dict:
        """a = the JSON from analyze(). Returns facts for the LLM and the films to search in."""
        kg = self.kg
        # names from the question -> graph nodes (names that are not found are dropped)
        films = [f for f in (kg.link_film(t) for t in a.get("films") or []) if f]
        people = [p for p in (kg.link_person(n) for n in a.get("people") or []) if p]
        genres = [g for g in (kg.link_genre(n) for n in a.get("genres") or []) if g]
        classes = [kg.defined_classes[c] for c in a.get("classes") or [] if c in kg.defined_classes]
        country = kg.link_country(a.get("country"))
        year_from, year_to = a.get("year_from"), a.get("year_to")

        # facts about the films and people named in the question
        facts = []
        for f in films[:3]:
            facts += kg.film_facts(f)
        for p in people[:3]:
            facts += kg.person_facts(p)

        candidates, sparql = None, None  # None = search all films
        if films and a.get("story_question"):
            # "How does Titanic end?": search only in that film
            candidates = [kg.films[f]["qid"] for f in films]
        elif people or genres or classes or country or year_from or year_to:
            # the question has conditions: SPARQL finds the films that meet all of them
            matched, sparql = kg.films_matching(people, genres, year_from, year_to, country, classes)
            candidates = [kg.films[f]["qid"] for f in matched]
            # Without a plot part the SPARQL result IS the answer; with one it is only a pre-filter.
            label = "Candidate films" if a.get("plot_query") else "Complete answer list"
            # The conditions are spelled out: the LLM trusts a list more when it sees why a film is in it.
            conditions = ([f"directed by or starring {kg.label(p)}" for p in people]
                          + [f"genre {local(g)}" for g in genres]
                          + ([f"released {year_from or '...'}-{year_to or '...'}"] if year_from or year_to else [])
                          + ([f"country {country}"] if country else [])
                          + [f"{local(c)} ({CLASS_HINTS.get(local(c), '')})" for c in classes])
            listed = ", ".join(kg.film_title(f) for f in matched[:MAX_LISTED])
            # inserted first: at the end of a long fact list the LLM tends to overlook it
            facts.insert(0, {"text": f"{label} - {len(matched)} films in the knowledge graph satisfy ALL of: "
                                     f"{'; '.join(conditions)}: {listed}", "inferred": False})
        elif films:
            # a question about named films ("Who directed Pulp Fiction?"): search only in them
            candidates = [kg.films[f]["qid"] for f in films]
        return {"films": films, "facts": facts, "candidates": candidates, "sparql": sparql}

    def facts_for_found_films(self, docs: list[dict]) -> list[dict]:
        """Director and cast of the two best films found by text search."""
        qids = list(dict.fromkeys(d["qid"] for d in docs))[:2]
        return [f for q in qids for f in self.kg.film_facts(EX[f"film_{q}"])
                if " - directed by:" in f["text"] or " - starring:" in f["text"]]

    # ----------------------------------------------------------------- 4. generate
    def generate(self, question: str, history: list[dict], facts: list[dict], docs: list[dict]) -> str:
        # the context: graph facts as a list, documents numbered [1], [2] ... for citations
        fact_text = "\n".join(f"- {f['text']}" for f in facts) or "- (none)"
        doc_text = "\n\n".join(f"[{i}] {d['title']} ({d['year']}), {d['section']}: {d['text']}"
                               for i, d in enumerate(docs, 1)) or "(none)"
        messages = [{"role": "system", "content": ANSWER_PROMPT}]
        messages += [{"role": m["role"], "content": m["content"]} for m in history[-4:]]
        messages.append({"role": "user", "content":
                         f"Knowledge graph facts:\n{fact_text}\n\nDocuments:\n{doc_text}\n\nQuestion: {question}"})
        try:
            text = self.llm.chat(messages)
        except Exception as e:
            return f"LLM error: {e}"
        # gpt-oss sometimes cites in its own style: 【6†L1-L4】 -> [6]
        return re.sub(r"【\s*(KG|\d+)[^】]*】", r"[\1]", text)


def story_order(docs: list[dict]):
    """Sort key: film (by best rank), then summary before plot, then position in the text."""
    film_rank = {}
    for d in docs:
        film_rank.setdefault(d["qid"], len(film_rank))

    def key(d):
        _, section, idx = d["id"].rsplit("-", 2)
        return film_rank[d["qid"]], section != "lead", int(idx)
    return key
