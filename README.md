<div align="center">

<img src="docs/images/banner.svg" alt="CaseCite: every suggestion, backed by published cases" width="100%">

[![CI](https://github.com/tinvietle/CaseCite/actions/workflows/ci.yml/badge.svg)](https://github.com/tinvietle/CaseCite/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-hybrid%20search-DC244C)
![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/code-MIT-green)

[Demo](#-demo) · [Features](#-features) · [How it works](#-how-it-works) · [Quick start](#-quick-start) · [Results](#-results) · [Limitations](#-limitations)

</div>

Give CaseCite a structured patient record. It retrieves similar **published case reports**, ranks **five candidate
diseases**, and shows the cases behind each one. Small open models then explain, and argue about, those candidates,
with every quote checked against the record.

> [!WARNING]
> CaseCite is a research demo. It is **not** a medical diagnosis tool. Do not enter real patient information.

## 🎬 Demo

https://github.com/user-attachments/assets/44b06ed0-c4f4-44e2-810b-25592fa6be02

## ✨ Features

| | |
|---|---|
| 🔎 **Hybrid retrieval** | Dense (`qwen3-embedding:0.6b`) and sparse (BM25) search in Qdrant, merged by weighted reciprocal rank fusion |
| 🧾 **Evidence, not verdicts** | Five diseases, each with supporting cases, links and licences |
| ✅ **Checked quotes** | A quote is shown only if it appears in the patient record |
| 🤖 **Investigating agent** | A LangGraph loop with two tools, `read_case` and `finish`; every message is visible |
| 👥 **Multi-agent team** | One specialist per candidate, in parallel, then a reporter that keeps three |
| 📥 **Case library** | Drop in `.txt` case reports; a model turns each into a structured, diagnosis-hidden case and indexes it |
| 🗺️ **Embedding map** | 2D and 3D view of all indexed cases, with your record placed among them |
| 🖥️ **Runs locally** | Open models through Ollama and llama.cpp (vLLM for batch runs); no paid API needed |
| 📦 **Shipped** | Docker Compose, health checks, CI with an end-to-end test, deployed once on AWS EC2 |

## 🧠 How it works

```mermaid
flowchart LR
    R([Patient record]) --> D[Dense search<br/>qwen3-embedding]
    R --> S[Sparse search<br/>BM25]
    D --> F{{Rank fusion<br/>0.6 dense}}
    S --> F
    F --> G[Top 5 diseases<br/>+ their cases]
    G --> E[Explain<br/>checked quotes]
    G --> A[Single agent<br/>read_case / finish]
    G --> M1[Specialist 1]
    G --> M2[Specialist ...]
    G --> M5[Specialist 5]
    M1 --> P[Reporter<br/>keeps three]
    M2 --> P
    M5 --> P
```

- **One case is one point.** Only its diagnosis-blind `structured_fields` are embedded and searched; labels, titles
  and links are stored beside it.
- **Code decides what counts.** Retrieval picks the five diseases. Models can explain them or narrow them to three, but
  cannot add one.
- **Guardrails are code too:** step limits, a JSON schema for every tool call, quote checking, and removal of
  sentences that state a diagnosis as fact.

## 📸 Screenshots

| Search | Embedding map |
|---|---|
| <img src="docs/images/search.png" alt="Five candidate diseases with checked quotes"> | <img src="docs/images/map.png" alt="Map of case embeddings"> |
| **Single agent** | **Multi-agent** |
| <img src="docs/images/agent.png" alt="Agent turns shown left to right"> | <img src="docs/images/multi-agent.png" alt="Five specialists and a reporter"> |

**Case library:** upload case reports, convert them, and check each fact against the original.

<img src="docs/images/library.png" alt="Uploaded case report with its structured fields" width="100%">

## 🚀 Quick start

**Try the pipeline without any data or models.** The end-to-end test builds the image and runs it on invented cases
with stand-in model servers (needs Docker and Python):

```bash
docker build -t casecite-app . && python3 tests/e2e/e2e.py
```

**Run it with real models.** The case data is not part of this repository (see [Data](#-data)). Put it in
`../split_rag_v5`, or point `CASECITE_CASES` at it, then:

```bash
docker compose --profile models up        # database, app, embedding model and Qwen3.5-0.8B
```

Open http://127.0.0.1:8000. The first start downloads the models and indexes the cases, which is slow without a GPU.

<details>
<summary><b>Development setup, and using your own model servers</b></summary>

Needs Docker, [uv](https://docs.astral.sh/uv/), Ollama with `qwen3-embedding:0.6b`, and `llama serve`.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
docker compose up -d qdrant
./scripts/run_local.sh                    # starts llama serve, builds the index, serves the app
.venv/bin/python -m pytest -q
```

Settings are environment variables, listed in [`.env.example`](.env.example). `CASECITE_LLM_URL` accepts any
OpenAI-compatible server that supports JSON-schema output, such as vLLM.
</details>

<details>
<summary><b>Deploying on a server</b></summary>

The app was deployed once on an AWS EC2 `c7i.xlarge`; the steps and measured timings are in
[`deploy/aws.md`](deploy/aws.md).
</details>

## 📊 Results

**Retrieval** on 687 held-out cases. Settings were chosen on the training set, and the test set was scored once.
Hit@k in %, exact label match.

| Method | Disease @1 | @5 | @10 | Group @1 | @5 | @10 |
|---|---|---|---|---|---|---|
| BM25 | 33.6 | 61.4 | 71.9 | 49.3 | 78.6 | 89.4 |
| Dense | 35.7 | 65.5 | 75.7 | 50.1 | 80.9 | 89.4 |
| **Hybrid** | **39.0** | **66.8** | **79.5** | **54.9** | **82.7** | **92.0** |

*Disease: 253 specific labels. Group: 49 broad groups.*

**Do the agents beat retrieval?** Not measurably. Right disease among three, on the same 100 random training cases
with each case's own paper hidden, Qwen3.5-4B:

| Retrieval's first three | Single agent | Agent team |
|---|---|---|
| 41 | 40 | 44 |

The true disease was among retrieval's five in 56 cases, so that was the most an agent could get. None of the
differences is significant (exact McNemar, p ≥ 0.45).

**What the experiments showed**

- **Position bias.** The reporter picked a candidate in 90% of calls when it was listed last (E) and 24% when listed
  second (B), against 60% expected. Telling it the list was not ranked did not fix this.
- **More candidates did not help.** With ten instead of five, the true disease was listed more often (65 against 56)
  but the team got fewer right (40 against 43).
- **Order noise is large.** The same reporter on the same reports scored between 41 and 49 across five shuffles.

Every experiment, including the ones that failed, is in [`docs/experiments.md`](docs/experiments.md).

## ⚠️ Limitations

- The reasons the models write are **not verified** and are sometimes medically wrong. Only the quotes are checked.
- A third of test cases do not have the right disease in the top five, so no later step can recover it.
- Labels come from published case reports, which over-represent unusual presentations.
- Some source records say testing was negative where the paper reports a positive result (17 of the 687 test cases).
- It has not been evaluated by clinicians.

## 📚 Data

The app indexes one folder, `data/library` (`CASECITE_LIBRARY`): `inputs/` holds uploaded text, `cases/` one structured
JSON per case. On the first start it is filled once from a dataset's train cases, if there is one. The **Library** tab
adds to it: the model reads the diagnosis, then rewrites the report into ten fields that must not reveal it. Small
models get this wrong sometimes, so check each case against its original. The upload and delete buttons have no login;
do not expose them publicly. Uploaded cases appear on the map only after `python scripts/build.py --force`.

The evaluations read the dataset directly and use their own index, so uploads do not change any reported number.

The index is built from published case reports, which are **not** redistributed here. Each case is one JSON file at
`<root>/<split>/<group>/<case_id>.json`, where `<split>` is `train` (indexed) or `test`:

```json
{
  "case_id": "...", "pmcid": "...", "title": "...",
  "article": {"link": "https://...", "license": "CC BY"},
  "structured_fields": {"chief_complaint": "...", "lab_findings": "..."},
  "predicted_disease": {"class_key": "...", "specific_label_for_encoder": "...", "group_disease": "..."}
}
```

Each article keeps its own licence. `CASECITE_SHOW_LICENSES="CC BY,CC0"` limits which case text is shown.

## 🗂️ Project layout

```text
src/casecite/   retrieval, explanations, agents, API and the web page
scripts/        index building, evaluations, demo recording
tests/          unit tests and the end-to-end test
results/        result summaries
deploy/         EC2 deployment notes
```

## 📄 License

The code is released under the [MIT License](LICENSE). This does not cover the case reports.
