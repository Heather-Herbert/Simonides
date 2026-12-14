# Simonides (Sim)

An associative, human-style memory for LLM agents.

Most agent memory stores only what someone decided was worth keeping. Sim stores everything: conversations, the pages the agent read, tool results and outcomes. It then recalls these by association. Memories come to mind without being asked for, fade when nobody uses them, and get stronger each time they help. A changing set of interests, anchored to a fixed core value and steered by the people the agent works with, decides what it notices.

The name comes from Simonides of Ceos (c. 556–468 BCE). In the traditional story, he identified the victims of a collapsed banquet hall by remembering where each guest had been sitting. That story is credited as the origin of the method of loci: memory recalled through context and association.

## Status

Design stage. The full design is in [`docs/design.md`](docs/design.md).

## Core ideas

- **Episodic store.** Every conversation chunk, fetched page (with its links) and outcome is kept in Postgres, with keyword search and pgvector embeddings.
- **Involuntary recall.** On every turn the harness searches using the current context and adds a few labelled recollections. The model does not need to decide to search.
- **Associative retrieval.** Hybrid BM25 and vector search (reciprocal rank fusion), spreading activation over a shared entity graph, and ACT-R-style memory strength.
- **Interests.** Topic-specific injection thresholds, shaped by a core value and by input from several sources: the user, the environment, outcomes, and outside feeds. Includes decay, a drift cap, and an exploration slot for curiosity.
- **Fading and consolidation.** Unused episodes fade to a one-line gist. A nightly consolidation step turns them into wiki pages that act as long-term semantic memory.
- **Model-agnostic.** All memory is outside the model, so Sim works with hosted APIs or local open-weight models.

## Planned stack

Postgres with pgvector, local embeddings (`nomic-embed-text` or `bge-m3` through Ollama), trafilatura for page text, and any LLM for the agent loop.
