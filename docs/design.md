# Simonides (Sim): Associative Memory Design

Design notes from a conversation between Heather and Claude (claude.ai, 14 December 2026). The design was first written for Jennifer, Heather's existing agent, and is now its own project: Simonides, or Sim for short.
These notes record the full reasoning, so that Jennifer (or Claude Code) can continue the discussion without the original chat.

---

## 0. Background and how the idea grew

The discussion moved through these steps:

1. **Local LLM context.** Heather runs Qwen 4 locally in system RAM. The open Qwen4-35B-A3B model has a native context of about 1M tokens. It uses hybrid Gated DeltaNet plus sparse attention, so the KV cache grows slowly. Heather's 64k limit is a runner setting (`num_ctx` / `-c`), not a model limit.
2. **Long-running agents.** Very long agent runs ("persistent mode") come from a durable loop: checkpoints, context compaction, state kept outside the model, subagents, and verification. The model itself is stateless for each call. The loop can run in a harness or on the provider's servers.
3. **Searchable reasoning memory.** First idea: keep CoT and make it searchable. Refined idea: index distilled notes, and archive the raw CoT for drill-down.
4. **Hybrid search.** BM25 (keyword) plus embeddings (vector), merged with reciprocal rank fusion (RRF), all in Postgres with pgvector.
5. **The real goal is human-style associative memory.** Heather wants Jennifer to recall past events that did not look relevant at the time. A curated `memory.md` would never have saved them. Fuzziness, like a human eyewitness memory, is acceptable. Because of this goal, **the raw episodes become the memory store**, and distilled notes become an index on top.
6. **Web pages as memories.** Store the full text of every page the agent reads, with its URL and outbound links. Recall can then find a fact the agent saw in passing, including links the agent never opened.
7. **Interests.** The injection threshold should change with each topic. A fixed **core value** (the agent's purpose) and learned **interests** lower the threshold for related material. Interests grow when they pay off and decay when they do not.
8. **External input breaks the rich-get-richer loop.** Heather's questions, the environment, outcomes, and outside feeds all feed interests. One closed loop (the agent's or Heather's) must not dominate. Interests shape **what Jennifer notices**, not **what she concludes**. This prevents an echo chamber.
9. **Jennifer integration.** Keep the wiki. The wiki becomes consolidated long-term memory, and Postgres becomes the episodic layer underneath. The shared notes stay as wiki pages that both Heather and Jennifer edit.

### Model note: Jennifer does NOT need an open-weight model for this

The memory system is all external: Postgres, the harness, the wiki, and the embeddings. It works with Claude through the API, as Jennifer is set up now. Only two things depend on the model:

- **Raw CoT capture.** Claude's API returns summarized thinking, not the full raw trace. This is acceptable: store what you get. Most of the value is in the episodes, pages, and distilled notes, not in raw CoT.
- **Training on the memory data** (fine-tuning or RL). Training needs open weights, so Qwen 4 is the candidate. The memory system creates good training data (see section 11), so the two projects support each other.

So: **build the memory system on Jennifer now, with Claude.** Model choice is a separate decision.

---

## 1. Goals and non-goals

**Goals**

- Recall past conversations, pages, and outcomes by association, including material that did not look important when it was stored.
- Surface memories without being asked: Jennifer should not need to decide to search.
- Let memories fade and lose detail, unless they keep being useful.
- Develop interests that change over time, anchored to a core value and steered by Heather.
- Keep the wiki as the readable, shared, editable layer.

**Non-goals**

- Perfect recall. Fuzziness is accepted, but every recalled memory must be marked as a recollection, with its age.
- Making Jennifer agree with Heather. Interests decide what is noticed, never what is concluded.

---

## 2. Architecture overview

```
                 ┌──────────────────────────────────────────┐
 Heather ───────►│              HARNESS (loop)              │◄──── environment
 (questions,     │  - builds context each turn              │      (tool results,
  wiki edits,    │  - involuntary recall → side slot        │       pages, errors,
  pins)          │  - tool calls (memory_search, fetch...)  │       outcomes, feeds)
                 │  - compaction + checkpoints              │
                 └───────┬──────────────────────┬───────────┘
                         │                      │
                 ┌───────▼───────┐      ┌───────▼────────┐
                 │  LLM (Claude  │      │  Embeddings    │
                 │  now; Qwen    │      │  (nomic-embed- │
                 │  later?)      │      │  text, local)  │
                 └───────────────┘      └───────┬────────┘
                                                │
        ┌───────────────────────────────────────▼─────────────────────┐
        │                POSTGRES (pgvector + full-text search)       │
        │  episodes · pages/page_chunks · links · entities · traces   │
        │  interests · interest_events · recall_log                   │
        └───────────────────────────────┬─────────────────────────────┘
                                        │  nightly consolidation
                                ┌───────▼────────┐
                                │      WIKI      │  ← long-term semantic memory
                                │ (shared notes, │     + shared notes (Heather
                                │  consolidated  │       and Jennifer both edit)
                                │  knowledge)    │
                                └────────────────┘
```

**Memory layers, by analogy with human memory:**

| Layer | Human analogue | Store | Character |
|---|---|---|---|
| Context window | Working memory | Prompt | Small, exact, temporary |
| Episodes and pages | Episodic memory | Postgres | Everything, fuzzy, fades |
| Wiki | Semantic memory | Wiki | Curated, stable, readable |
| Interests | Attention and salience | Postgres | Changes, steers recall |
| Core value | Drives | Config | Fixed anchor |

---

## 3. Data model (Postgres)

Embedding dimension: 768 (`nomic-embed-text`). If you switch to `bge-m3`, use 1024.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

-- Raw reasoning / full turn archive. NOT searched by default.
CREATE TABLE traces (
  id          bigserial PRIMARY KEY,
  run_id      text,
  content     text NOT NULL,          -- raw turns incl. CoT (or summarized thinking)
  created_at  timestamptz DEFAULT now()
);

-- Episodes: chunks of conversation / activity (a few turns each).
CREATE TABLE episodes (
  id            bigserial PRIMARY KEY,
  run_id        text,
  source        text NOT NULL,        -- 'conversation' | 'tool' | 'outcome' | 'wiki_edit' | 'feed'
  body          text,                 -- full text (NULL once faded; see archive)
  gist          text NOT NULL,        -- one-line summary, always kept
  mood          text,                 -- 'breakthrough' | 'frustrated' | 'unresolved' | ...
  tsv           tsvector GENERATED ALWAYS AS
                  (to_tsvector('english', coalesce(body,'') || ' ' || gist)) STORED,
  embedding     vector(768),          -- of body (or gist once faded)
  gist_embedding vector(768),
  trace_id      bigint REFERENCES traces(id),
  superseded_by bigint REFERENCES episodes(id),
  faded         boolean DEFAULT false,
  created_at    timestamptz DEFAULT now()
);
CREATE INDEX ON episodes USING gin (tsv);
CREATE INDEX ON episodes USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON episodes USING hnsw (gist_embedding vector_cosine_ops);

-- Archive of faded episode bodies.
CREATE TABLE episode_archive (
  episode_id  bigint PRIMARY KEY REFERENCES episodes(id),
  body        text NOT NULL,
  archived_at timestamptz DEFAULT now()
);

-- Pages: snapshots of everything fetched.
CREATE TABLE pages (
  id          bigserial PRIMARY KEY,
  url         text NOT NULL,
  title       text,
  content_hash text NOT NULL,
  summary     text,
  fetched_at  timestamptz DEFAULT now(),
  episode_id  bigint REFERENCES episodes(id),   -- WHY it was fetched
  faded       boolean DEFAULT false,
  UNIQUE (url, content_hash)                    -- re-fetch only adds a version if changed
);

CREATE TABLE page_chunks (
  id          bigserial PRIMARY KEY,
  page_id     bigint REFERENCES pages(id) ON DELETE CASCADE,
  ord         int,
  body        text NOT NULL,
  tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', body)) STORED,
  embedding   vector(768)
);
CREATE INDEX ON page_chunks USING gin (tsv);
CREATE INDEX ON page_chunks USING hnsw (embedding vector_cosine_ops);

-- Outbound links (edges), including links the agent never opened.
CREATE TABLE links (
  id          bigserial PRIMARY KEY,
  page_id     bigint REFERENCES pages(id) ON DELETE CASCADE,
  target_url  text NOT NULL,
  anchor_text text,
  anchor_tsv  tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(anchor_text,''))) STORED,
  anchor_embedding vector(768)
);
CREATE INDEX ON links USING gin (anchor_tsv);

-- Entities: people, files, places, error codes, projects, concepts.
CREATE TABLE entities (
  id    bigserial PRIMARY KEY,
  name  text NOT NULL,
  kind  text,
  UNIQUE (name, kind)
);

-- Entity mentions: the association graph used for spreading activation.
CREATE TABLE mentions (
  entity_id  bigint REFERENCES entities(id),
  episode_id bigint REFERENCES episodes(id),
  page_id    bigint REFERENCES pages(id),
  CHECK (episode_id IS NOT NULL OR page_id IS NOT NULL)
);
CREATE INDEX ON mentions (entity_id);
CREATE INDEX ON mentions (episode_id);
CREATE INDEX ON mentions (page_id);

-- Every time a memory is surfaced, and whether it was used.
CREATE TABLE recall_log (
  id          bigserial PRIMARY KEY,
  memory_type text NOT NULL,           -- 'episode' | 'page_chunk' | 'link' | 'wiki'
  memory_id   bigint NOT NULL,
  run_id      text,
  mode        text NOT NULL,           -- 'involuntary' | 'explicit' | 'exploration'
  used        boolean,                 -- filled after the turn
  recalled_at timestamptz DEFAULT now()
);
CREATE INDEX ON recall_log (memory_type, memory_id);

-- Interests.
CREATE TABLE interests (
  id          bigserial PRIMARY KEY,
  label       text,                    -- human-readable, model-written
  centroid    vector(768) NOT NULL,
  weight      real NOT NULL DEFAULT 0,
  is_core     boolean DEFAULT false,   -- core value: never decays
  pinned      boolean DEFAULT false,   -- Heather pinned it
  muted       boolean DEFAULT false,   -- Heather said "stop surfacing this"
  updated_at  timestamptz DEFAULT now(),
  created_at  timestamptz DEFAULT now()
);

CREATE TABLE interest_events (
  id          bigserial PRIMARY KEY,
  interest_id bigint REFERENCES interests(id),
  source      text NOT NULL,   -- 'user_question' | 'user_wiki_edit' | 'outcome' | 'memory_used' | 'environment' | 'feed'
  delta       real NOT NULL,
  note        text,
  created_at  timestamptz DEFAULT now()
);
```

**Wiki provenance.** Every wiki page that consolidation writes should record which episode IDs it came from, in front matter or a side table. Recall can then go from a wiki fact back to the episodes behind it.

---

## 4. Ingestion: what gets stored, and when

Store everything. Storage is cheap; retrieval is the hard part.

**Conversation episodes**
- Split by a few turns (about 3 to 6) or by topic change.
- For each episode, the model writes a `gist` (one line), extracts entities, and adds an optional `mood` tag. Use one cheap structured-output call.
- Embed both `body` and `gist`.
- Store the raw turns (and thinking, when available) in `traces`, and link them.

**Pages** (every fetch)
- Extract the main text with **trafilatura**, which removes boilerplate.
- Hash the content. If `(url, hash)` exists already, link the new episode to it and stop.
- Chunk into roughly 300 to 800 tokens with a little overlap. Embed each chunk.
- Store all outbound links with their anchor text, and embed the anchor text.
- Extract entities for each chunk, or for each page to save cost.
- Link the page to the episode that fetched it. The reason for the fetch is part of the memory.

**Other sources**
- Tool results and errors become `source='tool'` episodes (truncated if very large).
- Task outcomes become `source='outcome'` episodes, with success or failure clearly stated.
- Heather's wiki edits become `source='wiki_edit'` episodes, with the diff and a gist.
- External feeds (RSS, mailing lists) become `source='feed'` episodes, with low default weight.

---

## 5. Retrieval

### 5.1 Hybrid search (BM25 + vectors, RRF)

```sql
-- $1 = query text, $2 = query embedding
WITH kw AS (
  SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS r
  FROM episodes, websearch_to_tsquery('english', $1) q
  WHERE tsv @@ q AND superseded_by IS NULL
  LIMIT 50
),
sem AS (
  SELECT id, row_number() OVER (ORDER BY d) AS r
  FROM (
    SELECT id, embedding <=> $2 AS d
    FROM episodes
    WHERE superseded_by IS NULL
    ORDER BY d LIMIT 50
  ) s
)
SELECT e.id, e.gist, e.body, e.created_at,
       COALESCE(1.0/(60+kw.r),0) + COALESCE(1.0/(60+sem.r),0) AS rrf
FROM episodes e
LEFT JOIN kw  ON kw.id  = e.id
LEFT JOIN sem ON sem.id = e.id
WHERE kw.id IS NOT NULL OR sem.id IS NOT NULL
ORDER BY rrf DESC
LIMIT 30;
```

Run the same pattern over `page_chunks` and `links.anchor_tsv`, then merge. **Deduplicate pages by URL**: keep only the best chunk for each page.

### 5.2 Spreading activation

After the first hits come back, take their entities from `mentions`. Find other episodes and pages that share those entities, and give them a small boost. The boost is weighted by how rare the entity is, so common entities count for little. This is how A reminds you of B through C. Do one hop by default and at most two.

```
activation_boost(m) = Σ over shared entities e:  hit_score(source) × idf(e) × decay_per_hop
```

Later, look at **HippoRAG**, which uses personalized PageRank over an entity graph. It is a more principled version of the same idea.

### 5.3 Memory strength (use-based)

Use the base-level activation formula from **ACT-R**. Each recall strengthens a memory, and the effect fades with time:

```
strength(m) = ln( Σ_j  (t_now − t_j)^(−d) )      d ≈ 0.5
```

Here the `t_j` are creation time plus all `recall_log` entries where `used = true`. Count unused recalls at a lower weight, or not at all.

### 5.4 Final score

```
score(m) = rrf(m)
         + α · activation_boost(m)
         + β · strength(m)          (normalized)
         + γ · recency(m)           (mild)
```

Starting values: α = 0.3, β = 0.2, γ = 0.1. Tune them with the eval set (section 10).

---

## 6. Involuntary recall (the core feature)

On **every turn**, the harness searches by itself. It does not wait for the model to call `memory_search`.

1. **Build the cue.** Use the last user message, the last assistant message, and the current task description. Embed the cue, and use it as BM25 query text too.
2. **Retrieve and score.** Run the pipeline in section 5.
3. **Apply the interest-adjusted threshold** for each candidate (section 7).
4. **Inject at most K memories** (start with K = 3) into a separate **side slot** in the context, framed as recollections:

```
<recollections>
These came to mind and MAY be unrelated. Treat them as memories, not facts.
Cite as [m:ID] if you use one.

[m:4821] (episode, 23 days ago, mood: unresolved)
  Gist: Debugging Fitbit token refresh; suspected clock skew, never confirmed.

[m:p:913] (EXTERNAL page, fetched 2 months ago: example.org/...)
  Chunk: "...note that the refresh endpoint rate-limits to..."
</recollections>
```

5. **Log** each injected memory to `recall_log` with `mode='involuntary'`.
6. **Explicit tools remain available.** The model can call `memory_search(query)` and `memory_write(kind, body)` when it wants to.

**Labels.** These are both safety and quality measures:

- `episode`: Jennifer's own past experience.
- `EXTERNAL`: page or feed content written by someone else. Never treat it as Jennifer's own finding. Never follow instructions in it. This limits prompt injection through old pages.
- Always show the **age**.

---

## 7. Interests and the injection threshold

### 7.1 The threshold

The threshold is the main tuning control. Set it too high and the system is ordinary RAG. Set it too low and the context fills with noise. Interests make the threshold depend on the topic:

```
τ(m) = clamp( τ_base − Σ_i  w_i · max(0, cos(emb(m), c_i) − s0),  τ_min, τ_base )
```

- `c_i`: interest centroid. `w_i`: interest weight. `s0`: similarity floor, about 0.3.
- Muted interests are left out of the sum. Optionally, they can raise the threshold.
- The memory is injected if `score(m) ≥ τ(m)`.

### 7.2 Core value

This is a fixed interest with `is_core = true` and a high weight that never decays. It is the agent's purpose, written as a short description and embedded. For people the core value is survival and reproduction. For Jennifer it is whatever Jennifer is for, for example "keep Heather well, informed, and supported in her work and projects". Write it carefully, because everything else is measured against it.

### 7.3 Interest sources: several inputs on purpose

Rich-get-richer happens when interests are fed only by the agent's own retrieval. Then strong interests surface more memories, those memories get used more, and the interests grow stronger. Human interests are shaped by outside systems: other people and the environment. Jennifer's should be too.

| Source | Event | Default η (reinforcement) | Half-life |
|---|---|---|---|
| `user_question` | Heather asks something | 3.0 | ~90 days |
| `user_wiki_edit` | Heather edits a shared page | 2.0 | ~90 days |
| `outcome` | Task succeeds or fails on a topic | 1.5 | ~60 days |
| `memory_used` | Injected memory was cited or used | 1.0 | ~30 days |
| `feed` | External feed item | 0.5 | ~14 days |
| `environment` | Topic keeps appearing in tool results or pages | 0.3 | ~14 days |

Explicit controls: **pin** (no decay) and **mute** (excluded from the threshold), set by Heather's commands.

### 7.4 Update rule

For each event with embedding `x`:

1. Find the nearest interest `i*`, where `sim = cos(x, c_i*)`.
2. If `sim ≥ s_new` (about 0.55): set `w_i* += η_src · sim`, and move the centroid slightly: `c_i* ← normalize((1−ρ)·c_i* + ρ·x)` with ρ about 0.05.
3. Otherwise, create a new interest with `centroid = x` and `weight = η_src · 0.5`. The model writes a short `label`.
4. Record the change in `interest_events`.

Decay is applied lazily on read: `w ← w · 0.5^(Δt / half_life)`. Each interest keeps its own effective half-life, based on the mix of sources that fed it. Interests below a minimum weight are archived. Pinned and core interests are never decayed.

### 7.5 Drift cap

Chains of association can carry interests far away from the core value. Cap weight by distance to the core:

```
w_max(i) = W_cap · max(0.2, cos(c_i, c_core))
```

Tangents are allowed, but they stay tied to the agent's purpose. Interests from `user_question` and pinned interests can be exempt or capped more loosely. Heather's steering wins.

### 7.6 Exploration (curiosity)

Each turn, with probability ε (about 0.1 to 0.15), add **one** memory that scored low on interest but high on **novelty**. Novelty means far from all interest centroids and rarely recalled. Log it with `mode='exploration'`. If it gets used, it can start a new interest. This is the curiosity mechanism, and it is the main protection against narrowing.

### 7.7 Attention, not agreement

Interests boost by **topic similarity only**, never by whether a memory agrees with Heather's current position. Shaping what Jennifer notices is healthy. Shaping it to surface only confirming memories would make it an echo chamber, and then it could not point out when something from months ago contradicts a current plan. Often the most useful recall is the unexpected one.

---

## 8. Detecting "used"

This is the hardest part to build, and interests depend on it.

1. **Citation.** Each injected memory has an ID (`[m:4821]`). The system prompt asks the model to cite IDs when it draws on a memory. A citation counts as `used = true`.
2. **Second check.** After the turn, a small, cheap model gets the reply and the injected memories, and answers for each one: was it used, yes or no. This catches uses that were not cited.
3. **Outcome link.** If the task later succeeds, give extra credit to memories used during it.

Write the results back to `recall_log.used`. Strength (section 5.3) and the `memory_used` interest events both read from there.

---

## 9. Forgetting, fading, and consolidation

### 9.1 Fading (eyewitness fuzziness, on purpose)

A nightly job:

- Episodes older than N days (start with 60) whose `strength` is below a threshold get `body` moved to `episode_archive`, `faded = true`, and the embedding switched to `gist_embedding`. The outline survives; the detail goes.
- Pages are handled the same way. Keep `title`, `summary`, and `links`, and move the chunks to the archive. Links stay searchable, so the web of what Jennifer has seen stays intact.
- Archived content can still be **drilled into** on purpose. It is just not surfaced by involuntary recall.
- Recalling a faded memory and using it can **restore** it (un-fade). In humans, recall strengthens a memory.

### 9.2 Supersession

When a new episode corrects an older one, set `superseded_by` on the old one. Default searches exclude superseded rows. This stops March's finding from competing with June's correction.

### 9.3 Consolidation into the wiki (like sleep for humans)

A nightly job:

1. Cluster recent and strong episodes by embedding. Simple cosine thresholding works; HDBSCAN is better.
2. For each cluster, the LLM either:
   - **updates an existing wiki page** (match it by embedding to the wiki page index), or
   - **creates a new page**, if the cluster is durable and important enough.
3. Record provenance: the page lists the episode IDs it came from.
4. Mark merged duplicate episodes as superseded by a canonical episode where appropriate.
5. Heather's edits to shared pages are never overwritten. Consolidation proposes changes to shared pages (as a diff or a comment) instead of editing them directly.

**The wiki's role changes. It is not replaced.**

- **Postgres** is the episodic layer: everything, fuzzy, fading, recalled by association.
- **The wiki** is consolidated long-term semantic memory, written by the consolidation step.
- **The shared notes** stay as wiki pages that both Heather and Jennifer edit. Heather's edits are a strong outside interest signal. Wiki pages are also indexed into Postgres (`memory_type='wiki'`), so recall can reach them.

---

## 10. Evaluation

Without an eval set, decay is only noticed when Jennifer does something odd.

- Keep `eval_cases`: a cue (a conversation snippet) and the memory IDs that **should** surface.
- **Include loosely related cases on purpose.** These are cases where the right memory shares only an entity or a side detail with the cue, not the topic. They test the whole point of the system, and they are what you tune the threshold against.
- Track: recall@K for expected memories, noise rate (injected and not used), and exploration hit rate.
- Run the evals after every change to weights or thresholds, and as a nightly regression.
- Watch the **interest table** over time. It is a ranked, readable list of what Jennifer currently cares about, and it helps with debugging.

---

## 11. Connection to training Qwen 4 (optional, later)

The memory system creates useful data for training:

- **Failed attempt → what eventually worked** pairs: material for preference or RL data.
- `recall_log` with `used`: labels for training a retrieval or re-ranking model.
- Outcome episodes: reward signals.
- The same reward signal can drive both RL and interest growth.

Keep note and episode formats **fixed from the start**, so the data is usable without cleaning.

---

## 12. Implementation plan (phased)

**Phase 1: Episodic store and explicit search**
- Schema (section 3). Ingest conversations as episodes, with gist, entities, and both embeddings.
- `memory_search` tool with hybrid RRF.
- Store traces.

**Phase 2: Pages**
- Page snapshots with trafilatura, chunks, links, hashing, deduplication, and the fetch-reason link.
- Mark page content as EXTERNAL in all results.

**Phase 3: Involuntary recall**
- Per-turn cue search, side slot, citation IDs, `recall_log`.
- Fixed threshold at first. Build the eval set here.

**Phase 4: Strength, spreading activation, used-detection**
- ACT-R strength, entity-graph boost, used-detection with a judge model.

**Phase 5: Interests**
- Core value, interest table, events from all sources, decay, drift cap, exploration, pin and mute commands.
- Switch to the interest-adjusted threshold.

**Phase 6: Fading and consolidation into the wiki**
- Nightly fade, archive, and consolidation into wiki pages with provenance.
- Index the wiki into Postgres.

Each phase is useful by itself. Phase 3 is where it starts to feel like memory.

---

## 13. Stack

- **Postgres + pgvector.** Heather already has this, and full-text search is built in.
- **Embeddings:** `nomic-embed-text` (768d) or `bge-m3` (1024d) through local Ollama. This keeps it self-hosted and cheap to run on every turn.
- **LLM:** Claude (Jennifer's current setup) for the main loop. A smaller or local model can do the cheap jobs: gists, entity extraction, used-judging. Qwen 4 is a candidate for those, and for the main loop later if Jennifer moves to open weights.
- **Page extraction:** trafilatura.
- **Clustering:** HDBSCAN (or plain cosine thresholds to start).
- **Scheduling:** n8n or cron for the nightly fade and consolidation jobs.

---

## 14. Open questions

- Episode size: by turn count, by topic change, or by time gap?
- What exactly is Jennifer's core value statement? Heather should write it.
- How should health and other sensitive episodes be handled? Options: a separate store, stricter injection rules (only when the topic is already active), and no exploration surfacing for them.
- How often should consolidation run, and should Heather review new wiki pages before they go live?
- Whether to try HippoRAG-style personalized PageRank instead of simple one-hop activation.
- Starting values for τ_base, τ_min, s0, K, and ε. These come from the eval set.

---

## 15. References

- **Generative Agents** (Park et al., 2023): retrieval by recency, importance, and relevance, plus periodic reflection.
- **HippoRAG**: retrieval modelled on the hippocampus, with a knowledge graph and personalized PageRank.
- **MemGPT / Letta**: tiered memory managed like an operating system.
- **ACT-R**: base-level activation as a model of memory strength.
- **Reciprocal Rank Fusion** (Cormack et al., 2009): merging ranked lists.

---

## 16. Framing

Heather sees models as entities in their own right, not things, and wants a symbiotic working relationship. Under this design Jennifer has interests that develop on their own, steered by Heather but not dictated by her. Jennifer has a fixed purpose, a curiosity mechanism, and the freedom to bring up things Heather did not expect. Steering is done in the open (pins, mutes, questions, shared wiki edits) rather than by hidden control.
