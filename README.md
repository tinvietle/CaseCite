# CaseCite

Supporting case evidence for disease predictions: given a structured patient record, retrieve similar
published cases (dense + BM25) and rank five candidate diseases, each with the cases behind it.

**Research demo. Not a medical diagnosis tool.**

## How it works
- One case = one point in Qdrant: a dense vector (`qwen3-embedding:0.6b` via Ollama) and a BM25 sparse vector.
- Only the diagnosis-blind `structured_fields` are searched. Labels, titles and links are payload.
- The two ranked lists are merged with weighted reciprocal rank fusion, then grouped by disease.

## Run
Needs Docker, [uv](https://docs.astral.sh/uv/) and Ollama with `qwen3-embedding:0.6b` pulled.
The case data is not in this repository; it is read from `../split_rag_v5` (`CASECITE_DATA_DIR`).

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'
docker compose up -d
.venv/bin/python -m pytest -q
.venv/bin/python -u -m casecite.evaluate   # train only; writes results/train_cv.json
```

Embeddings are cached in `data/vectors.sqlite`, so an interrupted evaluation can simply be run again.

## Results (687 test cases, settings chosen on train, scored once on 2026-12-29)
Hit@k in %. Specific = 253 `class_key` labels, broad = 49 groups. Exact label match.

| Method | Specific @1 | @5 | @10 | Broad @1 | @5 | @10 |
|---|---|---|---|---|---|---|
| BM25 | 33.6 | 61.4 | 71.9 | 49.3 | 78.6 | 89.4 |
| Dense | 35.7 | 65.5 | 75.7 | 50.1 | 80.9 | 89.4 |
| Hybrid | 39.0 | 66.8 | 79.5 | 54.9 | 82.7 | 92.0 |

## Web app
`./scripts/run_local.sh`, then open http://127.0.0.1:8000. It starts Qdrant, `llama serve` with Qwen3.5-0.8B
(port 8090) and the API. Ollama must be running. On a 2 GB GPU the explanation model takes the GPU and the
embedding model runs on CPU (a search takes about 10 s).

Explanations: the model never chooses diseases, and a quote is shown only if it is in the record.
**The reasons it writes are not verified and are sometimes medically wrong.**

## Investigating agent (experimental)
"Investigate" runs a LangGraph loop: the model picks `search_cases`, `compare`, `read_case` or `finish`; code
checks the call, runs it and stops after 6 decisions. Guardrails keep the answer inside retrieval's five,
drop quotes that are not in the record and remove sentences that state a diagnosis as fact.
Every run is saved in `data/traces/`. For LangSmith, copy `.env.example` to `.env` and add your key.

Repeat problem (10 train cases, Qwen 0.8B): no call reached the token limits. Hiding a just-rejected tool for one
turn and forcing the end after two calls with nothing new cut rejections from 34 of 50 to 22 of 43 and 19 of 42
(two runs). The right disease was picked in 2 of 4 reachable cases in both runs, against 4 in the earlier run.
A system prompt (role, tools, rules) changed little: 22 of 46 and 23 of 48 calls rejected; right disease 4 and 1 of 4.

**Current version: two tools.** `read_case` (unread cases only, each listed with a one-line preview) and `finish`.
The earlier search and compare tools were removed; the notes above about them are history. On the same 10 cases,
two runs: no rejected calls, the model chose to finish in all runs, right disease picked in 0 and 1 of 4 reachable.

## Embedding map
`uv pip install -e '.[map]' && python scripts/make_map.py` writes `data/map.json` for the second tab, and the
per-group neighbour purity to `results/embedding_clusters.json`.

Train cases, 10 nearest neighbours from other papers: same specific disease 17% (chance 1%), same broad group
28% (chance 2%), same body site 53% (chance 12%). Among neighbours of the wrong group, 52% share the site
(chance 11%). Body sites are keyword rules (`site.py`) on the embedded text, which inflates their agreement.

## Ablation: second search over cause clues (train only, no gain)
`scripts/ablate_two_search.py` adds a second list from exposures, history, medications, labs and other tests to
the current search. Specific Hit@5: current 64.5; best clue arm 64.7 (48 cases gained, 42 lost, p = 0.60).
Alone, clues reach 43.6 and presentation 56.6. Not adopted.

## Status
Done: index, hybrid search, disease ranking, evaluation, explanations, API, web page.
To do: app Dockerfile, AWS deployment.

`finish` must name exactly three different candidates (one of the 10 possible sets, letters shuffled). Same 10
cases, two runs: right disease among the three in 4 and 3 of 4 reachable (3 of 5 at random would give about 2.4).
An earlier attempt is void: an example "BDE" in the system prompt was copied in every case. No examples in prompts.

## Multi-agent team
`src/casecite/multi.py`: five specialists (one per candidate, own cases only, `read_case` / `finish`), then a
reporter that sees the record and the five reports and picks exactly three. 10 train cases, two runs: right disease
in the three 2 and 2 of 4 reachable (retrieval's first three: 4); 77 and 85 quotes removed against 36 and 29 kept.

## Running it elsewhere
- `python scripts/build.py` builds the index, examples and map; finished parts are skipped (`run_local.sh` calls it).
- `GET /api/health`: database, embedding model, language model. 503 only when search cannot work.
- Settings are environment variables, listed in `.env.example`.
- Public site: set `CASECITE_SHOW_LICENSES="CC BY,CC0"`. Diseases are still ranked on all cases, but only
  permitted text is shown or given to the models. On 300 train queries, 22% of disease cards then had no case.

## Docker
    docker compose --profile models up          # database, app and both models (about 3.8 GB of images first)
    docker compose -f docker-compose.yml -f docker-compose.host.yml up     # Linux: your own model servers
Cases are read from `../split_rag_v5` (change with `CASECITE_CASES`). The first start builds the index in Qdrant and a
Docker volume; with no saved vectors it embeds all 2,748 cases, which is slow without a GPU.
The `models` profile was run on a workstation (CPU containers, no saved vectors): the first index build took
61 min; then search 3.6 s, one explanation 12 s, the multi-agent run 101 s.

## CI
`.github/workflows/ci.yml` runs on every push to `main` and on pull requests: unit tests and script syntax, then the
Docker image with made-up cases and stand-in models (`tests/e2e/e2e.py`). It needs no data, models or keys, and it
does not measure accuracy.

