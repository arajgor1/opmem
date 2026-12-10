# Why OPM

Three things set OPM apart from other memory layers. Each claim below comes with the measurement behind it. All
numbers are from [BENCHMARKS.md](BENCHMARKS.md) and the
[product scorecard](../evaluation/results/product_scorecard/PRODUCT_SCORECARD.md), where the per-question judge labels
are linked.

## 1. The accuracy comes from the memory design, not the model, so it runs cheap

**What happens at question time.** Search uses BM25 keyword scores plus a small embedding model
(BAAI/bge-small-en-v1.5, about 33M parameters) running locally on your CPU. Search makes no language-model calls and no
paid API calls. It takes tens of milliseconds. The paid model calls are:

- **When saving:** one call per stored session, to write its notes. In Claude Code the host model writes them, so opmem
  makes no call.
- **When answering:** usually one call. A second call happens only when the first answer reports missing evidence. The
  measured average is 1.08 calls per question.

**Evidence that the gain is the design's.**

| LongMemEval-S, all 500 | OPM `fast` | RAG, same model |
|---|---|---|
| DeepSeek V4.1 Flash answering | 90.2 | 73.2 |
| Claude Haiku 5.5 answering | 90.6 | 78.2 |

- **Changing the answer model barely moves OPM.** Two different answer models score within half a point of each other
  (OPM@Haiku − OPM@DeepSeek = +0.4 [−2.4, +3.0]).
- **The gap over RAG holds with either model:** +17.0 points with DeepSeek, +12.4 with Haiku.
- **The cost is low:** on LoCoMo 300 a question costs $0.00019 at list price with DeepSeek V4.1 Flash, about twice the
  cost of RAG, for +13.3 points [+9.3, +17.3].

What this does not show: we have not measured frontier-class answer models, and small local models gain less
(Gemma 4 E4B: 76 vs RAG 64 on 100 LongMemEval questions).

## 2. Memory is kept intact, indexed and traceable

Most memory layers change what you said when they save it. OPM keeps it as it was and builds an index on top.

| | How memory is stored | What an answer is built from |
|---|---|---|
| Plain RAG | Text cut into chunks, found by similarity | Retrieved chunks; nothing is understood at save time |
| mem0 | Conversations rewritten into extracted facts, which are later added, updated or deleted | Retrieved facts; the original wording is not kept as evidence |
| Zep | A temporal knowledge graph built from conversations with model calls | Facts and entity summaries drawn from the graph |
| Letta | The agent edits its own memory blocks and searches its archive through tool calls | Whatever the agent chose to keep or fetch, at the cost of extra model calls |
| **OPM** | **Every conversation word for word, with source and date (origin pages), plus save-time notes and names as an index** | **The original words, found through the notes and cited with quote, source and date** |

**Why that is better.**

- **More accurate.** Answers are read from what was actually said, not from a rewritten version. Under mem0's own
  LoCoMo protocol, with the same answer model, OPM scores 87.7 against mem0 OSS's 81.0: +6.7 [+4.4, +8.9].
- **The notes find the evidence; the original words are the evidence.** With notes off, the package scores 75.7 on
  LoCoMo 300, about RAG's 75.0. With notes on, it scores 88.3. The notes are shown with a reminder to check them
  against the quotes.
- **Traceable.** Every answer cites the exact stored text, character for character, with its source and date. You can
  check any answer.
- **Changes are kept over time, not overwritten.** A new preference does not erase the old one. Both stay, with their
  dates, and the answer prompt treats the most recent statement as current. Knowledge-update questions on BEAM: 76.4
  vs RAG's 71.4.

## 3. Unlimited history through a fixed window

However long the history grows, `fast` shows the model a bounded set: at most 11 stored rounds and the 30 notes ranked
best for the question. The memory can grow without limit while the model's window stays the same size.

On BEAM-1M, each conversation history is about one million tokens. OPM answers with about 15,300 input tokens per
question, roughly 1.5% of the history. It scores 65.2 [62.5, 68.0] against RAG's 58.1. Cost per question therefore
depends on the size of that window, not on the length of the history.

This is the same goal as giving a model a longer attention span, reached at the system level: the right pages are
brought into a small window when the question needs them, the way an operating system pages memory in.

## Where it is weaker

- **Abstention.** BEAM abstention scores 63.6 vs RAG's 80.0 by the primary judge and −4.3 [−10.0, 0.0] by the cross
  judge. OPM declines about as often as RAG (56 vs 57 of 70), but its declines also name the related facts it found,
  which the primary judge often scores as wrong. Four fixes tried on development data each cost 2.5–4.7 points on
  answerable questions, so none shipped.
- **Temporal and event-order questions on BEAM.** Every system scores below 30 on event ordering.
- **Other vendors' published scores.** These come from their own models, judges and question sets, so they are not
  comparable with the numbers here. Only the mem0 comparison was run under one protocol with one model.

## Research direction: origin paging inside the model

The longer-term idea is to move origin paging from the system into the model's attention itself, so that a model
natively keeps track of which source each piece of context came from.

This has not worked yet. In a pre-registered experiment we fine-tuned a model with origin-anchored attention. Its
attention did not learn to stay within its source: about 32% of attention mass stayed on the right origin, against a
90% target. Plain text headers did that job better. The same experiments supported the system-level design this
package uses:

- paging memory in at question time beat one-shot retrieval by 14 points;
- pinning cut repeated fetches 2.5×.

Native origin attention therefore remains research, and nothing in this package depends on it.
