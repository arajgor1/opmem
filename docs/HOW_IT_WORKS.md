# How it works

OPM (Origin-Paged Memory) keeps what you tell it exactly as you said it, and builds a small index on top so the right
pieces can be found later. The name comes from the idea of keeping the **origins** (the original text) as the source
of truth, and paging the relevant ones in when a question needs them, the way an operating system pages memory in.

For the research behind it, see the preprint (DOI 10.20944/preprints202611.1367.v1).

## The pieces

**Origin pages.** Everything you store is kept verbatim, as exact quotes, with its source and date. A string is one
memory. A list of chat messages is grouped into rounds: a user message plus the assistant reply that follows it is one
round. Nothing is summarised in place of the original. When you search, you get the original words back, and an
answer's citations are those same stored quotes. The text is never rewritten.

**Sessions.** Rounds belong to a session (`session_id`). A session keeps the date of its first `add`. Rounds added to
it later join it and inherit that date, so give each day its own session id if a conversation spans days.

**Save-time notes and names.** When a session is stored, a write-time record is made for it:

- *Notes*: 3 to 5 one-line notes per session (fewer for a trivial one). Each is a fact, event, preference, plan or
  change, with its date if known ("yesterday" is resolved against the session date). Each note points to the rounds it
  came from.
- *Names*: up to 25 of the most specific people, places, products, dates and numbers, copied exactly, each linked to the
  rounds that mention it.

The record is written by one of two writers.

1. A model you configured. It makes one call per session, in the background, after `add` has already returned. A
   very long session (more than about 6,000 tokens) is cut at round boundaries and takes one call per part. The model's
   names are merged with names found by simple lexical rules, so a model miss never loses a name.
2. The host. In Claude Code, the AI that calls `remember` also passes `notes` and `names`. Then no model call is made by
   opmem at all, and the notes are searchable at once.

With neither writer, the session is stored without notes and the search runs on the lexical variant (see
[MODES.md](MODES.md)).

**The index.** Everything lives in one SQLite file: the verbatim rounds, a full-text index, the notes, the name-to-round
links, and the embedding vectors (BAAI/bge-small-en-v1.5, computed on CPU). Retrieval is hybrid: BM25 keyword scores
and embedding similarity, each scaled and added together. It runs over the rounds and the notes together.

**Question-ranked notes.** At question time the notes are not all shown. The notes that rank best for the question, from
any session, are chosen. `fast` shows the 30 best. Each note carries its session and date and is presented as
"written when stored; check against the excerpts". Notes help the model find and connect facts. The quotes stay the
evidence.

## The write path and the read path

```mermaid
flowchart TD
    subgraph Write["Write path: add() or the remember tool"]
        A[Text or chat messages] --> B[Split into rounds, stored verbatim<br/>with session and date]
        B --> C[Returns round ids at once]
        B --> D{Who writes notes and names?}
        D -->|Host passes notes and names| E[Stored with the rounds, no model call]
        D -->|Model configured| F[Background worker: one call per session<br/>notes plus names]
        D -->|Neither| G[Stored without notes]
        B --> H[Background worker embeds rounds and notes<br/>full-text index updated]
        E --> I[(One SQLite file:<br/>rounds, notes, names, vectors)]
        F --> I
        G --> I
        H --> I
    end

    subgraph Read["Read path: ask(mode='fast')"]
        Q[Question] --> R[Hybrid retrieval over rounds and notes<br/>BM25 plus embeddings]
        I --> R
        R --> S[Top 10 units become seed rounds]
        S --> T[Expand through the name index<br/>up to 2 hops, at most 6 new rounds per hop]
        T --> U[Rank, keep 11 rounds<br/>plus the 30 best notes for the question]
        U --> V[One model call: answer plus exact quotes]
        V --> W{Reply says MISSING: something?}
        W -->|No| X[Answer and citations]
        W -->|Yes| Y[Look that name up, add up to 6 rounds,<br/>second call]
        Y --> X
    end
```

## `fast`: the default

1. **Seeds.** Hybrid retrieval over rounds and notes. A hit on a note stands for the rounds it cites. The first 10 units
   become seed rounds.
2. **Expansion, no model.** Names in the question and in the seed rounds are looked up in the name index, to follow a
   person, place or thing to other rounds that mention it. Up to 2 hops, at most 6 new rounds per hop. Very common
   names are not followed.
3. **Answer.** The 11 best-ranked rounds are shown in time order with their dates, followed by the 30 best notes for the
   question, and the model answers from them. If the answer says something was missing and names it, opmem looks that
   up in the index, adds up to 6 rounds, and asks once more. Usually that is one call; about 1.1 calls per question
   were measured.

`search` runs steps 1 and 2 (and the ranking) with no answer call, and returns the stored quotes.

## `deep` (experimental)

`deep` is OPM-R. A reading step goes through the retrieved candidates in windows of 5 rounds, pins exact quotes (a
quote must match the stored text character for character) and names follow-up lookups. Each lookup pages in up to 3
more rounds that mention it, up to 12 in all, and they are read in turn. The answer sees the pinned rounds in full plus
the pinned quotes. It makes about 3 to 4 model calls per question, and in the measurements it was slower and less
accurate than `fast`. See [MODES.md](MODES.md).

## Forgetting is a hard delete

`forget` removes the rounds, their full-text entries, the notes, the name links and the embeddings no other row uses,
turns on SQLite's secure delete, optimises the full-text index, and vacuums the file. It is not a flag on a row.

One nuance. When you delete part of a session whose notes a model wrote, the session is processed again so its notes
no longer quote what you deleted. When the notes were written by the host, opmem cannot rewrite them (they may still
quote the deleted round), so deleting one round keeps them. Forget the whole session to remove them.

## What is not done

- No cloud service. The store is a local file. Nothing is uploaded except to the model endpoint you choose.
- No background re-writing of your text. Quotes are exact.
- No telemetry.
