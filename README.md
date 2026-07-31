# OpenCoder V1

**Uncertainty-Aware Retrieval-Augmented Repository-Level Code Generation**

## Overview

Repository-level code generation must satisfy a target requirement while
remaining compatible with project APIs, surrounding code, and repository
conventions. Retrieved evidence can be noisy, incomplete, redundant, or
mutually incompatible. OpenCoder treats this setting as reasoning under
uncertainty: it retrieves heterogeneous evidence, estimates source and
generation uncertainty, validates candidate implementations, and uses
diagnostics to guide bounded repair.

This repository contains the initial public implementation. It does not bundle
third-party benchmarks, paid model outputs, private experiment records, or API
credentials.

## OpenCoder Framework

<p align="center">
  <img src="assets/opencoder_framework.png"
       alt="OpenCoder uncertainty-aware repository-level code generation framework"
       width="100%">
</p>

OpenCoder has five conceptual stages: repository knowledge and uncertainty
profiling; query uncertainty decomposition; uncertainty-aware multi-source
retrieval; uncertainty-guided code generation; and executable validation with
uncertainty mitigation.

## Key Capabilities

- Python repository indexing with target-code sanitization for repository runs
- Project-API, repository-context, and semantically similar-code retrieval
- Source-specific knowledge and query uncertainty estimation
- Uncertainty-aware evidence ranking, filtering, and fusion
- Target-aware API-name refinement utilities
- Multi-candidate generation with self-consistency and semantic variance
- Static checks and executable task validation
- Deterministic candidate selection and validation-guided repair

## Repository Structure

```text
.
├── assets/                  # Framework figure
├── configs/                 # Offline, OpenAI, and Gemini configurations
├── docs/                    # Architecture and benchmark-manifest notes
├── examples/                # Credential-free pipeline example
├── opencoder/               # Core Python package
│   ├── data/                # Normalized benchmark loaders
│   ├── baselines/           # Clean-room comparative policy adapters
│   ├── embeddings/          # UniXcoder or deterministic fallback encoder
│   ├── evaluation/          # Pass@k and correctness metrics
│   ├── llm/                 # Offline and provider clients
│   ├── phase1_repo_knowledge/
│   ├── phase2_query/
│   ├── phase3_retrieval/
│   ├── phase4_generation/
│   ├── phase5_verify/
│   └── uncertainty/
├── scripts/                 # Source and component ablation drivers
└── tests/                   # Lightweight, provider-free smoke tests
```

## Installation

OpenCoder requires Python 3.9 or later and is tested with Python 3.11 on a
POSIX environment.

```bash
git clone https://github.com/Rocky5502/OpenCoder_V1.git
cd OpenCoder_V1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[analysis,dev]"
python -m pytest -q
```

The optional `torch` extra enables UniXcoder-based embeddings:

```bash
python -m pip install -e ".[torch]"
```

Without that extra, OpenCoder uses a deterministic hashing encoder.

## Configuration

Copy the environment template and add only credentials for providers you
intend to use:

```bash
cp .env.example .env
```

`OPENAI_API_KEY` is used by the `openai` backend and `GEMINI_API_KEY` by the
`gemini` backend. No credentials are included in this repository. The default
configuration uses the offline backend and makes no network requests. If
`OPENCODER_LLM_BASE_URL` is set, use only an endpoint you trust because the
selected provider credential is sent to that endpoint.

The main runtime settings are in `configs/default.yaml`,
`configs/openai.yaml`, and `configs/gemini.yaml`. Environment variables
`OPENCODER_LLM_BACKEND` and `OPENCODER_LLM_MODEL` override their corresponding
configuration values.

## Quick Start

Run the credential-free example:

```bash
python -m examples.offline_demo
```

Inspect the available CLI without starting generation:

```bash
python -m opencoder.cli --help
python -m opencoder.cli run --help
```

The offline backend is intended to verify pipeline plumbing, not generation
quality.

## Benchmark Setup

OpenCoder supports normalized manifests derived from these public benchmarks:

- [RepoExec](https://huggingface.co/datasets/Fsoft-AIC/RepoExec) supports
  executable repository-level generation with repository dependencies and
  tests.
- [CoderEval](https://github.com/CoderEval/CoderEval) provides pragmatic
  Python and Java generation tasks derived from open-source projects.
- [ExecRepoBench](https://execrepobench.github.io/) provides AST-guided
  repository code-completion tasks; selected records can be adapted to
  function-level experiments.

Users are responsible for obtaining the benchmarks from their official
sources and complying with all benchmark and source-repository licenses.
OpenCoder does not claim ownership of these datasets. The accepted normalized
fields are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Running OpenCoder

Set `OPENCODER_MANIFEST` to a normalized JSONL file prepared from an official
benchmark source. A local, provider-free plumbing run is:

```bash
python -m opencoder.cli run \
  --config configs/default.yaml \
  --dataset repoexec \
  --dataset-path "$OPENCODER_MANIFEST" \
  --limit 1 \
  --out outputs/repoexec_offline.json
```

Live generation may incur provider charges. After configuring the appropriate
credential, select a live configuration explicitly:

```bash
python -m opencoder.cli run \
  --config configs/openai.yaml \
  --dataset repoexec \
  --dataset-path "$OPENCODER_MANIFEST" \
  --limit 1 \
  --out outputs/repoexec_openai.json
```

Use `configs/gemini.yaml` for Gemini. OpenCoder never starts a paid run during
installation or testing.

## Validation and Repair

OpenCoder generates an ordered candidate set. When executable correctness is
available, it validates candidates in generation order and returns the
earliest candidate that passes every required check. If none passes, the
earliest member of the largest normalized self-consistency group is used as
the repair seed.

The repair loop receives static and executable diagnostics, generates one
revised candidate at temperature 0.2, and revalidates it. The default maximum
is two rounds. Retrieval is not repeated inside this final repair loop, and
candidate selection does not optimize a weighted uncertainty objective.

## Reproducing Analyses

The included analysis drivers expose their verified command-line interfaces:

```bash
python scripts/ablation_rq1.py --help
python scripts/ablation_rq2.py --help
```

They operate on user-prepared normalized benchmark manifests and write JSON
records and summaries. The full frozen experiment records and paid model
responses are not part of this initial release, so the repository does not
claim bit-for-bit reproduction of unpublished campaigns.

## Current Release Scope

This repository contains the initial public implementation of OpenCoder V1.
Additional archival materials, extended results, and citation metadata will be
added with the corresponding preprint release.

## Responsible Use

Generated code may contain functional defects, insecure behavior, incorrect
API usage, licensing concerns, or assumptions that are incompatible with the
target repository. Before deployment, developers should review generated code,
run executable tests and static analysis, perform a security review, and check
the licenses of retrieved and generated material. Keep credentials out of
manifests, logs, caches, and committed configuration files.

## Citation

@misc{sah2026whatretrieveuncertaintyretrievalaugmented,
      title={Beyond "What to Retrieve": Uncertainty in Retrieval-Augmented Code Generation}, 
      author={Chandan Kumar Sah and Li Zhang and Xiaoli Lian},
      year={2026},
      eprint={2607.24884},
      archivePrefix={arXiv},
      primaryClass={cs.SE},
      url={https://arxiv.org/abs/2607.24884}, 
}

## License

OpenCoder V1 is released under the MIT License. See [LICENSE](LICENSE).

## Acknowledgements

OpenCoder builds on public research benchmarks including RepoExec, CoderEval,
and ExecRepoBench, and on open-source Python packages including NumPy, SciPy,
PyYAML, Requests, PyTorch, Transformers, and pytest.
Please cite and follow the licenses of the original benchmarks and
dependencies when using them.
