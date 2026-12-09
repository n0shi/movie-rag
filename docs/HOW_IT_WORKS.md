# How the Movie RAG works

A plain-language guide: where the data comes from, how it is prepared, and what happens
when you ask a question. For the file list and run commands see [README.md](../README.md).

---

## 1. The idea in one picture

**RAG** (Retrieval-Augmented Generation) means: before the LLM answers, we **find** the relevant
information ourselves and give it to the LLM. The LLM only writes the answer from what we gave it,
so it does not invent facts and every statement has a source.

This project finds information in **two** ways:

| | Knowledge graph | Text search |
|---|---|---|
| What it holds | structured facts: director, actors, year, genre, awards | Wikipedia texts: plot and summary |
| Good for | exact lists and facts ("Which Nolan films won an Oscar?") | stories and descriptions ("How does Titanic end?") |
| Built from | Wikidata + the Protégé ontology + a reasoner | Wikipedia + an embedding model |
| Cited as | `[KG]` | `[1]`, `[2]`, ... |

```
            ┌───────────── OFFLINE (run once, ~30 min) ─────────────┐
 Wikidata ──► 1. fetch_wikidata ──► films.json ──┐                  │
            │                                     ├─► 3. build_graph ──► graph (272k triples)
 Protégé ontology + extension.ttl ────────────────┘                  │
 Wikipedia ─► 2. fetch_plots ────► plots.jsonl ─────► 4. build_index ──► chunks + vectors
            └───────────────────────────────────────────────────────┘

            ┌───────────── ONLINE (every question, ~5-15 s) ─────────┐
 question ──► 1. analyze  (LLM → JSON)                               │
            │ 2. graph    (names → nodes, facts, SPARQL filter)      │
            │ 3. search   (vectors + BM25 → RRF → reranker)          │
            │ 4. generate (LLM writes the answer with citations)     │──► answer + sources + facts
            └────────────────────────────────────────────────────────┘
```

---

## 2. Where the data comes from

### Wikidata: facts (`etl/fetch_wikidata.py` → `data/raw/films.json`)

[Wikidata](https://www.wikidata.org) is the free structured database behind Wikipedia.
Every thing has an id (`Q25188` = Inception) and facts are stored as properties
(`P57` = director, `P161` = cast member, `P166` = award received).

We ask its public SPARQL endpoint (`query.wikidata.org`) for:

- **which films**: the 3000 most popular films, where popularity = in how many Wikipedia
  languages the film has an article ("sitelinks"). We ask separately for 5 film types
  (film, feature film, animated feature film, animated film, anime film), because animated
  films are often not typed as plain "film".
- **facts for each film**: title, year, runtime, directors, cast (the 12 best-known actors),
  genres, countries, studios, awards. Films are asked in batches of 150 (the endpoint stops
  queries after 60 seconds).
- **award families**: "Academy Award for Best Director" belongs to "Academy Awards". This
  lets the ontology say "won any Oscar".

Result: **3000 films, released 1915–2027**.

### Wikipedia: texts and posters (`etl/fetch_plots.py` → `data/raw/plots.jsonl`)

For each film we download its English Wikipedia article (50 articles per request) and keep:

- the **lead**: the introduction before the first heading (a short summary of the film);
- the **Plot** section (or Synopsis / Premise);
- the **poster** image URL.

The wiki markup (templates, references, links) is cleaned into plain text.
Result: 3000 texts, 2980 with a plot section, 2996 with a poster.

### The ontology (`ontology/`)

- `film_series_ontology_small.owl`: **the ontology made in Protégé**, loaded unchanged.
  Classes like `Famous_Work`, `Person`, `Genre`, `Oscar_Winner`, `Nolan_Film`, film eras
  (`Blockbuster_Era_Work` = released 1980–1999) and properties like `directedBy`, `hasActor`,
  `wonAward`.
- `extension.ttl`: small additions needed to reason over 3000 real films: inverse properties
  (`directedBy` ↔ `isDirectorOf`), property chains, more genre classes (`Heist ⊑ Crime`, ...).

---

## 3. Preparing the data (offline)

### Step 3: the knowledge graph (`etl/build_graph.py`)

1. **Facts → triples.** Each film from `films.json` becomes an **individual** with triples:
   ```
   :film_Q25188  rdf:type     :Famous_Work
   :film_Q25188  rdfs:label   "Inception"
   :film_Q25188  :directedBy  :person_Q25191
   :film_Q25188  :releaseYear 2010
   ```
   This part is called the **ABox** (assertion box: facts about individuals). The ontology
   with its classes and rules is the **TBox** (terminology box). About 123k ABox triples.
2. **Link to the handmade classes.** The ontology models some concrete films and people as
   classes (`:Inception`, `:Christopher_Nolan`). The real Inception gets `rdf:type :Inception`,
   so the axioms written for that class apply to it.
3. **Eras.** Era classes are defined by year ranges (datatype facets). The OWL RL reasoner
   cannot handle these, so the code reads the ranges from the ontology and assigns eras itself.
4. **Reasoning.** The OWL RL reasoner (`owlrl`) applies the ontology's rules to all facts and
   adds what follows from them:

   | Rule in the ontology | What it adds |
   |---|---|
   | `isDirectorOf` is the inverse of `directedBy` | "Nolan isDirectorOf Inception" |
   | `Heist ⊑ Crime` | every heist film's genre is also Crime |
   | `wonAward ∘ partOfAward ⊑ wonAward` | won "Best Cinematography" → won "Academy Awards" |
   | `Oscar_Winner` = won the Academy Awards | Inception is an `Oscar_Winner` |
   | the range of `hasActor` is `Actor` | everyone who acted in a film is an `Actor` |

   The graph grows from ~124k to **272,577 triples**.

Two files are saved:
- `abox.ttl`: only the facts we wrote (it can be opened in Protégé);
- `inferred.nt`: everything, including what the reasoner derived.

The chat compares them: a fact that is not in `abox.ttl` was **derived by the reasoner** and is
shown with the mark **(inferred)**.

### Step 4: the text index (`etl/build_index.py`)

1. **Chunking.** Each lead and plot is cut into **chunks of ~180 words**, only at sentence
   ends. Neighbour chunks share one sentence, so a fact on the border is not lost.
   Why: one vector for a 1500-word plot "blurs" its meaning, and the LLM should get only
   the relevant parts.
2. **A header for each chunk.** Before encoding, the film's name is added:
   `Inception (2010) - plot: He wakes up ...`. A plot chunk often never says which film it is.
3. **Embeddings.** The model `BAAI/bge-small-en-v1.5` turns every chunk into **384 numbers**
   (a vector). Texts with a similar meaning get similar vectors. The vectors are normalized
   (length 1), so the similarity of two vectors is just their dot product.

Result: **17,014 chunks** (4,986 summary + 12,028 plot) in `chunks.jsonl`, and a 17014 × 384
matrix in `embeddings.npy`. Row *i* of the matrix is the vector of line *i* of the chunks file.

No vector database is used: for 17k vectors one numpy matrix multiplication takes milliseconds.

---

## 4. Answering a question (online)

The server (`movierag/main.py`) loads the graph, the chunks and the models once at start-up
(~30 s). Then every question goes through `MovieRAG.ask` in `movierag/rag.py`.

Example question: **"Which Christopher Nolan films won an Oscar?"**

### Step 1: analyze (LLM → JSON)

The LLM (Groq, `gpt-oss-120b`) reads the question and returns its parts as JSON:

```json
{"films": [], "people": ["Christopher Nolan"], "genres": [], "year_from": null, "year_to": null,
 "country": null, "classes": ["Oscar_Winner"], "plot_query": "", "story_question": false}
```

The prompt contains the list of the ontology's defined classes with a short description each,
so the LLM can map "won an Oscar" to the class `Oscar_Winner`. The LLM only *extracts* what the
question says; it does not answer yet.

### Step 2: knowledge graph (`movierag/graph.py`)

1. **Entity linking**: names → graph nodes.
   - "Christopher Nolan" → `:person_Q25191` (fuzzy matching allows typos; with a surname only,
     the person with the most films wins).
   - Film titles also match short names ("The Fellowship of the Ring") and typos ("Incepton").
2. **Facts** about the named films and people are turned into short sentences for the LLM:
   `Christopher Nolan directed: Following (1998), Memento (2000), ...`
3. **SPARQL filter.** The conditions are put together into a query:
   ```sparql
   SELECT DISTINCT ?film WHERE {
     ?film a :Famous_Work .
     ?film (:directedBy|:hasActor) <...person_Q25191> .
     ?film a :Oscar_Winner .
   }
   ```
   `:Oscar_Winner` is never written in the data: **the reasoner computed it**. Result: 5 films.

   If the question asks only for facts (no `plot_query`), this list **is** the answer
   ("Complete answer list"). If it also describes a story, it is only a pre-filter for the
   text search ("Candidate films").

The SPARQL query is built by code, not written by the LLM. So it is always valid and cannot use
properties that do not exist. The price: only the condition types above are supported.

### Step 3: text search (`movierag/retrieval.py`)

Hybrid search, limited to the candidate films from step 2 (or all films if there are none):

1. **Vector search**: the question becomes a vector; the 50 most similar chunks are taken.
   It finds meaning and paraphrases ("stranded on Mars" ≈ "left behind on the red planet").
2. **BM25** (keyword search): the 50 chunks that share the most rare words with the question.
   It finds exact names and rare words that vectors may miss.
3. **RRF** (Reciprocal Rank Fusion) merges the two lists: each list gives a chunk
   `1 / (60 + rank)` points. Only ranks are used, so the different score scales do not matter.
4. **Reranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`): reads the question and each of the
   top 30 chunks **together** and scores how well the chunk answers it. This is slower but much
   more precise than comparing two separate vectors, which is why it runs only on 30 chunks.
5. The **top 5** are kept, at most 2 chunks per film (so one film does not fill all places).

Special case: **story questions** about a named film ("How does Titanic end?") get 7 chunks of
that film, sorted in story order (summary first, then the plot from start to end).

Another special case: if the question names no film ("Who directed the film where astronauts
travel through a wormhole?"), the text search finds the film, and the graph then adds its
director and cast.

### Step 4: generate (LLM writes the answer)

The LLM gets a strict prompt and the context:

```
Knowledge graph facts:
- Complete answer list - 5 films in the knowledge graph satisfy ALL of: ... : The Dark Knight (2008), ...
- Christopher Nolan directed: Following (1998), Memento (2000), ...
Documents:
[1] Oppenheimer (2023), summary: ...
[2] Inception (2010), summary: ...
Question: Which Christopher Nolan films won an Oscar?
```

Rules in the prompt: use **only** this context, put a citation after every statement
(`[KG]` or `[1]`), list every film of a "Complete answer list", say "I don't know" if the
context has no answer.

The chat page (`static/index.html`) shows the answer, the **Sources** (poster, Wikipedia link,
chunk text) and the **Knowledge graph** block (facts with "(inferred)" marks and the SPARQL query).

---

## 5. Question types and what handles them

| Question | Example | Main source |
|---|---|---|
| Facts / lists | "Which Christopher Nolan films won an Oscar?" | SPARQL over the reasoned graph |
| Filters | "Animated comedy films from the 1990s" | SPARQL (genre + years), then text search inside the result |
| Find a film by its story | "The movie where a man is stranded alone on Mars" | text search over all plots |
| Story of a named film | "How does Titanic end?" | 7 chunks of that film in story order |
| Story → fact | "Who directed the film where astronauts travel through a wormhole?" | text search finds the film, graph adds the director |
| Follow-up | "And who stars in it?" | the last 4 chat turns are sent with the question |

---

## 6. Why it is built this way (trade-offs)

| Choice | Why | What we give up |
|---|---|---|
| Graph **and** text, not text only | Lists like "all Nolan films that won an Oscar" are complete and exact from the graph; text search would return only the top 5 chunks | Two pipelines to maintain |
| Reasoning **offline** (materialization) | Questions stay fast: SPARQL just reads already derived triples | The graph is 2× bigger; a change needs a re-run of step 3 |
| SPARQL built by code, not by the LLM | Always valid, no invented properties | Only the supported condition types |
| Hybrid search + RRF | Vectors find meaning, BM25 finds exact names; together they miss less | Two indexes in memory |
| Cross-encoder reranker | Much better order of the final top 5 | ~1 s per question on a CPU |
| numpy instead of a vector database | 17k vectors need no database; less to install and explain | Would not scale to millions of chunks |
| Small local models (bge-small, MiniLM) | Free, run on a CPU, good for English | Lower quality than large or paid models |
| Groq `gpt-oss-120b`, reasoning "low" | Free tier, fast, strong model | Rate limit (8000 tokens/minute); needs internet |
| Strict answer prompt with citations | Answers can be checked against the sources; fewer hallucinations | Says "I don't know" when the data lacks the answer |

---

## 7. Limitations

- Only the **3000 most popular films** and only **English** Wikipedia; the data is a snapshot
  from the day the ETL ran (no automatic updates).
- Up to 12 actors per film: minor roles are not in the graph.
- The question analysis depends on the LLM: if it misreads the question, the wrong filter is
  used (the SPARQL shown in the chat helps to see this).
- No evaluation set: quality was checked by hand on typical questions.

---

## 8. Numbers at a glance

| | |
|---|---|
| Films | 3,000 (1915–2027) |
| Graph | ~123k written triples → 272,577 after reasoning |
| Text chunks | 17,014 (~180 words each) |
| Embedding vector | 384 numbers (`bge-small-en-v1.5`) |
| Search | 50 + 50 candidates → RRF → top 30 reranked → top 5 |
| LLM | Groq `openai/gpt-oss-120b`, 2 calls per question |
| Answer time | ~5–15 s |
