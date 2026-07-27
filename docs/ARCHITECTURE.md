# Architecture

OpenCoder organizes repository-level code generation into five stages. The
implementation keeps the stages explicit so retrieval sources and uncertainty
components can be inspected or ablated independently.

## Repository Knowledge and Profiling

`opencoder.phase1_repo_knowledge` parses Python repositories into retrievable
functions, methods, and classes. It can generate natural-language symbol
descriptions and attaches a knowledge-uncertainty value derived from available
token log probabilities.

## Query Decomposition

`opencoder.phase2_query` decomposes a target requirement into implementation
steps, estimates step uncertainty, and predicts source-specific retrieval
queries and weights.

## Multi-Source Retrieval

`opencoder.phase3_retrieval` maintains separate API, repository-context, and
similar-code indexes. For candidate evidence \(e\), the implementation uses:

```text
score(e) = relevance(e) * source_weight(e)
           * (1 - alpha * knowledge_uncertainty(e))
```

Candidates are filtered within each source and fused under a shared evidence
budget. `opencoder.phase3_retrieval.api_refine` provides deterministic
target-aware API-name normalization, self-retrieval removal, and
de-duplication utilities for analysis and retrieval-policy extensions.

## Generation and Uncertainty

`opencoder.phase4_generation` samples an ordered candidate set and records
token-entropy, self-consistency, and semantic-variance signals. Their weighted
aggregate is represented by `UncertaintyTrace`. If provider token log
probabilities are unavailable, self-consistency and semantic variance remain
available.

## Validation, Selection, and Repair

`opencoder.phase5_verify` performs syntax-oriented static checks and executes
task tests when supplied. The pipeline validates generated candidates in their
original order and selects the earliest candidate that passes all available
executable checks. If no raw candidate passes, the earliest member of the
largest normalized self-consistency group is the repair seed. The validation
diagnostics guide at most the configured number of repair rounds, with a
default of two. Retrieval is not rerun inside this final repair loop.

## Backends

The public client supports:

- `offline`, a deterministic heuristic for plumbing tests only;
- `openai`, using `OPENAI_API_KEY`;
- `gemini`, using `GEMINI_API_KEY` and Google's OpenAI-compatible endpoint.

`OPENCODER_LLM_BASE_URL` can redirect requests to a trusted
OpenAI-compatible endpoint. TLS verification remains enabled.

## Embeddings

The default encoder attempts to use UniXcoder when the optional Torch stack is
installed. Otherwise it falls back to a deterministic hashing encoder, which
keeps smoke tests and pipeline inspection lightweight.
