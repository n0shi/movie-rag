# Movie RAG: OWL ontology + Wikipedia plots

A chat about films. It combines a **knowledge graph** (built on the Protégé ontology) with
**text search** over Wikipedia plots; the LLM (Groq) writes the answer with citations.

A step-by-step explanation (data sources, preparation, how a question is answered, trade-offs):
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

```
question
  ├─1. analyze ── LLM → JSON {films, people, genres, years, country, classes, plot_query, story_question}
  ├─2. graph ──── names → graph nodes, facts about them, SPARQL filter → candidate films
  ├─3. search ─── vector + BM25 → RRF → reranker, only inside the candidate films
  └─4. generate ─ LLM answers from graph facts [KG] + top documents [1..5]
```

## Files

```
ontology/
  film_series_ontology_small.owl   the ontology made in Protégé (loaded unchanged)
  extension.ttl                    our additions: inverse properties, property chains, more genres
etl/                               data preparation, run once, in this order:
  fetch_wikidata.py                1. film facts from Wikidata      → data/raw/films.json
  fetch_plots.py                   2. plot texts + posters from Wikipedia → data/raw/plots.jsonl
  build_graph.py                   3. individuals + OWL RL reasoning → data/graph/
  build_index.py                   4. text chunks + embeddings      → data/index/
movierag/                          the running system:
  config.py                        file paths, model names, Groq key (from .env)
  graph.py                         knowledge graph: find films/people by name, facts, SPARQL
  retrieval.py                     text search: vector + BM25 + reranker
  llm.py                           Groq client
  rag.py                           the pipeline (steps 1-4 above)
  main.py                          web server: chat page + POST /api/chat
static/index.html                  the chat page
.env                               Groq key (not in git)
```

## Run

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env          # put a free Groq key into GROQ_API_KEY

.venv\Scripts\python -m etl.fetch_wikidata     # ~15 min
.venv\Scripts\python -m etl.fetch_plots        # ~2 min
.venv\Scripts\python -m etl.build_graph        # ~5 min
.venv\Scripts\python -m etl.build_index        # ~10 min

.venv\Scripts\python -m uvicorn movierag.main:app --port 8000
```

Open http://localhost:8000 (start-up takes ~30 s: the graph has 270k triples).

## Question types

| Question | Example | What happens |
|---|---|---|
| Facts / lists | "Which Christopher Nolan films won an Oscar?" | SPARQL over the reasoned graph gives the complete list |
| Find a film by its story | "The movie where a man is stranded alone on Mars" | text search over all plots |
| Story of a named film | "How does Titanic end?" | search only inside that film, 7 chunks in story order |
| Story → fact | "Who directed the film where astronauts travel through a wormhole?" | text search finds Interstellar, the graph adds its director |

## How the ontology is used

The ontology models concrete works and people (Inception, Christopher_Nolan, ...) as **classes**.
The ETL creates **individuals** for 3000 real films (`:film_Q25188`, `:person_Q25191`) and links them:

1. The real Inception gets `rdf:type :Inception`, so the axioms written for that class apply to it.
   The real Christopher Nolan gets `rdf:type :Christopher_Nolan`, so `:Nolan_Film` is inferred for all his films.
2. Era classes (`Blockbuster_Era_Work` = releaseYear in [1980, 2000)) use datatype facets, which
   OWL 2 RL does not support: `build_graph.py` reads the year intervals from the ontology and applies them.
3. The OWL RL reasoner (`owlrl`) derives: inverse properties, `activeIn` / `madeWorkOfType`
   (property chains), `Actor` / `Director` (property ranges), genre hierarchy (`Heist ⊑ Crime`),
   `Oscar_Winner` (via `wonAward ∘ partOfAward ⊑ wonAward`), `Anime` (animated + Japan).

The chat marks such facts as **(inferred)**.
