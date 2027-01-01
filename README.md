# ClaimCheck

ClaimCheck retrieves scientific abstracts and checks claims against the original sentences in the SciFact corpus. Sentence indices are zero-based and preserve the dataset's order. See the [implementation blueprint](IMPLEMENTATION_BLUEPRINT.md) for the design and acceptance criteria.

## Results at a glance

On **300 SciFact development claims**, ClaimCheck used Gemini to check the five highest-ranked papers per claim. Label + evidence F1 rewards a correct stance backed by a complete set of annotated sentences.

| Retrieval | Recall@5 | Label F1 | Label + evidence F1 | P95 latency | Est. USD per 1,000 claims |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense top 5 | 77.53% | 62.04% | 56.94% | 3.59 s | 1.94 |
| Hybrid rerank top 5 | 75.77% | 64.06% | 58.06% | 3.78 s | 1.98 |

Dense retrieval is the default. Reranking improved evidence F1 by 1.12 points in this run, with a paired 95% interval of −2.03 to +4.32 points. Both modes returned verdicts for 280 claims. [Full results and error analysis](#gemini-verification-on-all-300-scifact-development-claims)

![ClaimCheck showing a saved gene editing claim, ranked papers and a highlighted evidence sentence](docs/claimcheck.png)

## Use the web interface

**Try it without a provider key.** On a fresh checkout, copy [.env.example](.env.example) to `.env`, set `LLM_PROVIDER=mock` and leave `LLM_API_KEY` empty. Follow the setup steps below. The mock provider exercises the pipeline with a fixed response. Saved examples show the original Gemini predictions.

Start the service using [the setup instructions below](#run-the-service) and open [ClaimCheck](http://127.0.0.1:8000/). FastAPI serves the page and its assets directly. The [interactive API reference](http://127.0.0.1:8000/docs) remains available.

The five examples replay saved Gemini responses from the SciFact development evaluation. Select a paper, then choose **View abstract** to inspect highlighted sentences in context. Switch retrieval methods or enable **Compare modes** to inspect both saved results for the same claim. The examples and their abstracts are bundled locally. Exploring them makes zero model requests.

For live verification, enter a statement in English and select **Verify claim**. Dense retrieval returns five papers. Hybrid retrieval fuses lexical and vector results, then reranks 20 candidates and returns five. **Verify both** submits one request per mode. Each uncached paper check can incur model charges. The application keeps the provider key on the server. Submitted claims enter the verification log.

**Insufficient evidence** means the selected papers did not establish a verdict. **Verification failed** means one or more checks failed and the result may be incomplete. For **Conflicting evidence**, inspect the highlighted sources to check whether they address the same question.

## Run the local BM25 baseline

Use Python 3.11 or later and run these commands from the project root. This path reads JSONL directly and requires only the base dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m scripts.ingest_scifact --download-only
python -m eval.run_eval --local-bm25
python -m eval.run_eval --local-bm25 --full
```

The downloader extracts `corpus.jsonl` and `claims_dev.jsonl` from [AllenAI SciFact](https://github.com/allenai/scifact). It preserves existing files. Run `python -m scripts.ingest_scifact --audit-only` to validate document IDs and evidence coordinates.

## Run the service

Use Docker Compose v2.24 or later. If a local `.env` already exists, edit it in place. For a new installation, copy [.env.example](.env.example) to `.env` for local configuration. Compose caches model weights in the models volume.

```sh
docker compose up -d --wait postgres redis
docker compose build api
docker compose run --rm api python -m scripts.ingest_scifact --download
docker compose up -d api
curl -fsS http://localhost:8000/v1/health
```

To run the API on the host, start the two database services, install `python -m pip install -e '.[models]'`, run `python -m scripts.ingest_scifact --download`, then start `uvicorn app.main:app`. Restart the API after ingestion to refresh the in-memory BM25 index. The host setup and Docker Compose use different model caches.

Ingestion batches titles and abstracts, stages the data, upserts by document ID, and verifies the full-text index, 384-dimensional unit vectors and sentence arrays in one transaction. Extra documents cause a rollback. The logs record the truncation rate and corpus version.

```sh
curl -fsS http://localhost:8000/v1/documents/4983
curl -fsS http://localhost:8000/v1/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"claim":"Air pollution increases asthma risk.","mode":"hybrid_rerank","top_k":5}'
```

Retrieval modes are `fts`, `bm25`, `dense`, `hybrid` and `hybrid_rerank`. The service defaults to `dense`. It tied the exact scan for the best Recall@5 and MRR@5 on the full development set and had the lowest measured P95 latency.

## Retrieval evaluation

The tuning subset contains 90 development claims stratified by evidence label with seed 42. The full development set includes all 300 claims, including the tuning subset. For each claim, Recall@5 measures the fraction of cited papers found in the first five results. MRR@5 uses the reciprocal rank of the first hit. Hit@5 counts claims with at least one hit. All three scores use macro averages over claims with cited documents.

| Method and split | Recall@5 | MRR@5 | Hit@5 |
| --- | ---: | ---: | ---: |
| Local BM25, 90 claims | 71.52% | 0.5883 | 74.44% |
| Local BM25, 300 claims | 70.51% | 0.5976 | 73.00% |
| PostgreSQL FTS, 300 claims | 44.19% | 0.3167 | 46.33% |

The local BM25 run uses BM25Okapi over abstracts ordered by document ID. Its latency covers query scoring and sorting. The isolated PostgreSQL 16 run used the service's English OR query and `ts_rank_cd` with title weight A and abstract weight B. All 5,183 documents had nonempty text vectors.

The corpus contains 45,952 sentences. All 366 development evidence references resolved. The BGE tokenizer measured 459 papers above the 512-token limit (8.86%).

Run the database-backed experiments after ingestion. Results go to `eval/results/`.

```sh
python -m eval.run_eval --modes dense dense_exact
python -m eval.run_eval --full
```

## Tests

```sh
python -m pytest -q
ruff check app scripts eval tests
RUN_INTEGRATION=1 python -m pytest -q -m integration
HF_HUB_OFFLINE=1 RUN_INTEGRATION=1 RUN_MODELS=1 python -m pytest -q
```

Integration tests require PostgreSQL with pgvector and Redis. They use a temporary schema and deterministic unit vectors to exercise repeat ingestion, OR queries, cosine search and sentence coordinates. The final command additionally requires the model dependencies and cached BGE and MiniLM weights. It tests concurrent inference across eight queries.

## Verify claims

### Credentials and billing

Keep your provider key in the server environment or a private `.env`. Each installation uses its own provider credentials. The browser posts to the same host at `/v1/verify`. Anyone who can reach this endpoint can trigger requests billed to the configured project. For a public portfolio demo, serve only the saved examples or run the backend with `LLM_PROVIDER=mock` and an empty key. Protect live endpoints with authentication and usage limits.

The verifier retries connection failures, timeouts, HTTP 429 and 5xx responses with exponential backoff up to `LLM_MAX_RETRIES`. A timeout can occur after a provider has accepted a request, so retries may incur charges. Set `LLM_MAX_RETRIES=0` and `MAX_GUARDRAIL_RETRIES=0` for a single attempt per paper.

### Gemini setup

Create a project key in [Google AI Studio](https://aistudio.google.com/apikey). Edit the existing `.env` in the project root. Keep the database and image settings. Replace the values of the following variables, then restart the API. The service reads `LLM_API_KEY` from the environment at startup.

```dotenv
LLM_PROVIDER=gemini
LLM_MODEL=gemini-3.5-flash-lite
LLM_API_KEY=
LLM_BASE_URL=
LLM_MAX_CONCURRENCY=2
LLM_TIMEOUT_SEC=30
LLM_INPUT_USD_PER_MILLION=0.30
LLM_OUTPUT_USD_PER_MILLION=2.50
```

The optional rates above use [standard text pricing](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite#pricing). Estimates include reasoning tokens and assume standard paid traffic. Check the rates and project quota before a full run. The service sends the claim, one paper's title and its numbered abstract sentences to the configured verifier for each prediction.

For a single-paper connection test, send `{"claim":"Air pollution increases asthma risk.","mode":"dense","top_k":1,"bypass_cache":true}` to `POST /v1/verify`. Confirm that `metadata.llm_provider` is `gemini`, the response status is `ok`, and the selected sentences match the source document. The guardrail can retry an invalid prediction once. The `/v1/retrieve` endpoint runs locally and needs no verification key.

### Verification API

`POST /v1/verify` retrieves papers, checks each one against the claim, and returns the original sentences selected as evidence. An evidence ID belongs to a specific paper. Use `GET /v1/documents/{doc_id}` to inspect that paper's ordered sentences. The service retains the full paper for verification even when the embedding model truncates it.

Set `LLM_PROVIDER`, `LLM_MODEL` and `LLM_API_KEY` in a local `.env` before starting the service. The available providers are `openai`, `openai_compatible`, `gemini` and `mock`. Set `LLM_BASE_URL` to the API root including its version for an OpenAI-compatible server. Supply both token rates from [.env.example](.env.example) to enable cost estimates. Missing rates produce a null estimate.

For an offline smoke test, start the API with `LLM_PROVIDER=mock uvicorn app.main:app`. The mock provider always returns the insufficient-information fixture. Its output tests the HTTP contract, citations, logging and caching. The response metadata identifies the provider and model.

```sh
curl -fsS http://localhost:8000/v1/verify \
  -H 'Content-Type: application/json' \
  -d '{"claim":"Air pollution increases asthma risk.","mode":"bm25","top_k":3}'
```

The service validates the paper ID and sentence bounds, retries invalid predictions once with the exact validation error, and hydrates evidence text from PostgreSQL. Supporting and contradicting papers together produce `MIXED`. The structured citations guarantee valid coordinates. The model supplies the free-text rationale.

| Response | Meaning |
| --- | --- |
| HTTP 200, `ok` | Verification completed. Check the claim verdict and per-document evidence. |
| HTTP 200, `partial_fallback` | One or more papers failed validation or verification. Inspect each affected document's `failure` and null label. |
| HTTP 503, `error` | The provider failed for every candidate. The claim verdict is null. |
| HTTP 422 | The input violates the schema or exceeds the reranker budget. |

Redis caches successful responses for 24 hours by default. The key covers the normalized claim, retrieval settings, corpus fingerprint, provider, model and prompt version. Each hit gets a fresh UUID, zero incremental token usage and its own PostgreSQL log. Use `"bypass_cache": true` to skip both the cache read and write. Restart the service after changing model or prompt settings.

## Verification evaluation and load tests

For projects with a small daily quota, use one mode and a claim limit. Confirm the project's tier in [AI Studio](https://aistudio.google.com/api-keys) before starting inference. The local limit controls the number of new claims, while the provider determines the billing tier. Each retrieved paper requires a separate request.

```sh
LLM_MAX_CONCURRENCY=1 LLM_MAX_RETRIES=0 MAX_GUARDRAIL_RETRIES=0 python -m eval.run_eval --gold --limit 1 --resume
LLM_MAX_CONCURRENCY=1 LLM_MAX_RETRIES=0 python -m eval.run_eval --verify --modes dense --limit 3 --resume
```

Evaluation saves completed predictions under `eval/results/checkpoints/`. A provider failure pauses the run after the current claim. Repeat the command with `--resume` to retry that claim and skip completed claims. Keep the same mode, split, provider, model, prompt version and retrieval settings. Final summaries are written once the entire split is complete.

To recompute metrics from existing checkpoints without making new model requests, use `--resume --limit 0`. The local service still needs the corpus and its version. Scoring stops if any matching prediction is missing. The summary counts all saved input and output tokens, including reasoning tokens reported by Gemini. The cost covers the entire split, including reused predictions. Missing prices leave both cost fields null.

Use `--verify` to compare verification on retrieved papers and `--gold` for the cited-paper experiment. These commands use the configured provider. Each claim can trigger multiple provider calls. For an offline integration run, prefix the command with `LLM_PROVIDER=mock`.

```sh
python -m eval.run_eval --verify --full --modes dense hybrid_rerank
python -m eval.run_eval --gold --full
python -m eval.dense_benchmark
python -m eval.load_test --mode bm25 --requests 100 --concurrency 4
```

The evaluator writes per-claim predictions, candidate IDs, per-document error causes and aggregate scores under `eval/results/`. Error categories cover retrieval, reranking, sentence selection, stance, guardrails and system failures. The cited-paper experiment uses the same verifier with the annotated document IDs supplied directly. The scoring rules follow the [SciFact reference evaluator](https://github.com/allenai/scifact/blob/master/verisci/evaluate/lib/metrics.py). Sentence credit requires a complete annotated evidence set. Abstract evidence scoring uses the first three predicted sentences. Cost estimates use the reported token counts and configured rates.

The dense benchmark alternates exact and HNSW queries over the same embeddings, checks query plans, and records PostgreSQL execution times. The load test records concurrency, throughput, host details and latency percentiles. Use `--cached-verify` for a warm-cache run after populating the same claims and retrieval settings.

## Measured results

All experiments below ran against the same 5,183 papers. The host was an Apple M5 with 24 GiB RAM, macOS arm64 and Metal inference. Docker had 10 logical CPUs and about 7.75 GiB of memory. PostgreSQL 16.15 used pgvector 0.8.1 and Redis 7. The local deployment uses a PostgreSQL 16 image with the PGDG pgvector package. Set `PGVECTOR_IMAGE` to select that image in Compose. The portable default is `pgvector/pgvector:pg16`.

### Index validation

The live database contained 5,183 distinct IDs, 45,952 ordered sentences and 5,183 nonempty text vectors. All embeddings had 384 dimensions. The maximum absolute deviation from unit length was 1.07e-7. The complete upload truncated 459 title and abstract pairs at 512 tokens. The source sentence arrays retained all text.

### Retrieval on 300 development claims

Each row uses one worker, a cutoff of five and the same API retrieval code. Times cover query processing, paper loading and reranking. Model startup is outside the timed region.

| Mode | Recall@5 | MRR@5 | Hit@5 | P50 ms | P95 ms | P99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FTS | 44.19% | 0.3167 | 46.33% | 17.41 | 43.17 | 65.21 |
| BM25 | 70.51% | 0.5976 | 73.00% | 9.93 | 16.88 | 28.35 |
| Dense, HNSW | 77.53% | 0.6808 | 79.33% | 10.06 | 16.52 | 116.21 |
| Dense, exact | 77.53% | 0.6808 | 79.33% | 19.45 | 23.00 | 26.15 |
| FTS + dense, RRF | 68.06% | 0.5631 | 70.33% | 19.26 | 42.39 | 62.78 |
| RRF + cross-encoder | 75.77% | 0.6590 | 77.67% | 144.11 | 181.59 | 203.54 |

The development results favor `dense` with HNSW. It found at least one cited paper for 238 of 300 claims. The reranker improved the fused ranking by 7.71 recall points. The dense configuration still led it by 1.76 points, and one percent of dense requests took over 116 ms in the sequential run. These figures reflect the development set used to select the default.

With query encoding excluded, HNSW and exact search shared 99.87% of their top-five IDs. The index comparison used 300 paired queries and a single connection. PostgreSQL execution times were 0.51 / 0.78 / 0.89 ms at P50 / P95 / P99 with HNSW and 9.29 / 11.03 / 12.10 ms with exact scans. Both plans achieved 77.53% Recall@5.

### HTTP load test

The loopback benchmark used Uvicorn, four clients, 36 warm-up claims per mode and 108 measured requests per row. Every measured request completed successfully. The server recorded stage latencies and the client measured throughput. Cold verification bypassed Redis. Warm verification required a cache hit. Retrieval and reranking used the actual model weights. The offline fixture handled the verification call.

| Mode | Endpoint and cache state | Requests/s | P50 ms | P95 ms | P99 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Dense | Retrieve | 117.73 | 28.79 | 34.19 | 106.16 |
| Dense | Verify, cold | 84.35 | 33.88 | 73.50 | 100.03 |
| Dense | Verify, warm | 534.49 | 3.26 | 4.05 | 4.37 |
| Hybrid rerank | Retrieve, lexical and dense stage | 8.19 | 147.42 | 204.22 | 217.06 |
| Hybrid rerank | Verify, cold | 8.54 | 459.77 | 484.28 | 501.41 |
| Hybrid rerank | Verify, warm | 457.69 | 3.67 | 4.89 | 5.18 |

For retrieval, the table uses the retrieval stage latency. For cold verification it uses service total time through verdict assembly. The request logger runs afterward. For warm verification it uses the cache-hit path including the corpus version lookup. Throughput includes HTTP and logging.

### Verification coverage

The offline fixture completed all 300 claims in each of four paths: BM25, dense, hybrid with reranking and cited papers. Fixture-only outputs are labeled with `fixture_run` in evaluation reports and `metadata.llm_provider` in API responses. A separate integration test exercised validated support citations against PostgreSQL and replayed them through Redis. It checked distinct request IDs, the original sentence and both log rows.

| Mode | Recall@5 | Fixture verification P95, one client | Live label + evidence F1 | Live USD per 1,000 claims |
| --- | ---: | ---: | ---: | ---: |
| Dense | 77.53% | 15.49 ms | 56.94% | 1.94 |
| Hybrid rerank | 75.77% | 176.78 ms | 58.06% | 1.98 |

### Coverage of annotated evidence papers

SciFact includes 209 claim and paper pairs with stance and evidence annotations. The table counts which of these pairs reached the verifier. Recall@5 above uses every cited paper, including citations without stance annotations. This table counts individual annotated pairs.

| Mode | Reached verification | Outside the candidate pool | Dropped at reranking |
| --- | ---: | ---: | ---: |
| BM25 | 172 | 37 | 0 |
| Dense | 186 | 23 | 0 |
| Hybrid rerank | 187 | 8 | 14 |
| Cited papers | 209 | 0 | 0 |

The retrieval counts come from the actual candidate lists. Each paper enters exactly one column. A reranking miss requires membership in the fused pool before the cross-encoder ran.

### Gemini verification on all 300 SciFact development claims

**Dense retrieval remains the default.** Hybrid retrieval with reranking scored 1.12 percentage points higher on abstract F1 with evidence. Its P95 latency was 186 ms higher and its estimated token cost was 2.0% higher. A paired bootstrap with 10,000 whole-claim resamples (seed 42) put the 95% interval for the F1 difference at -2.03 to +4.32 points. The observed advantage is too small to establish a consistent winner on this split.

| Mode | Cited-paper Recall@5 | Abstract label F1 | Label + evidence F1 | Sentence selection F1 | Sentence + label F1 | P95 total | USD per 1,000 claims |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cited papers | N/A | 77.54% | 70.05% | 53.13% | 51.10% | 1.92 s | 0.45 |
| Dense top 5 | 77.53% | 62.04% | 56.94% | 43.68% | 41.95% | 3.59 s | 1.94 |
| Hybrid rerank top 5 | 75.77% | 64.06% | 58.06% | 44.07% | 42.94% | 3.78 s | 1.98 |

The primary score credits a claim-paper pair when the stance matches and the first three predicted sentences include a complete annotated set. Dense returned 123 correct pairs among 223 positive predictions. Hybrid returned 126 among 225. Both runs used the same 209 reference pairs. The cited-paper run skips retrieval and supplies only the cited paper IDs. It provides a diagnostic reference for the verifier. The full split includes the 90 pilot claims. On the other 210 claims, dense scored 56.05% and hybrid scored 57.41% on the same measure.

**Why recall and verification differ.** Recall@5 averages over claims and covers every citation. The evidence annotations cover a smaller set of claim-paper pairs. Both modes selected 178 annotated pairs, with eight more unique to dense, nine unique to hybrid and 14 missed by both. Hybrid retained 187 of the 209 annotated pairs after reranking the top 20 fused candidates. Dense retained 186. The two modes made independent requests on 826 shared pairs. Their labels differed on 43, including 35 where only one run failed validation. The comparison therefore includes model variation alongside retrieval differences.

#### Verification details

| Mode | Abstract label + evidence precision | Recall | Raw citations valid | Final citations valid | Claims with any failed paper | Claims without a verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cited papers | 79.39% | 62.68% | 225/225 | 225/225 | 23 | 20 |
| Dense | 55.16% | 58.85% | 330/330 | 330/330 | 43 | 20 |
| Hybrid rerank | 56.00% | 60.29% | 342/342 | 342/342 | 35 | 20 |

All 900 mode-claim results entered scoring. Failed paper predictions have a null label and no citations. This explains how valid source coordinates can coexist with incomplete verdicts. Each mode returned a verdict for 280 claims. The split contains 339 unique cited pairs because claim 1245 lists the same paper twice. Cited-paper scoring counts it once.

| Cited-paper stance | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Support | 96.08% | 71.01% | 81.67% |
| Contradict | 74.60% | 66.20% | 70.15% |
| Insufficient information | 75.84% | 86.92% | 81.00% |

#### Error analysis and conflict review

Each row counts claim-paper errors. A single claim can contribute multiple errors. A paper outside the candidate pool counts as a retrieval miss. A paper in the pool that falls below rank five after rescoring counts as a reranking miss. The evaluator assigns stance errors to wrong labels on complete evidence and positive predictions on unannotated papers. SciFact annotations may omit other relevant papers.

| Mode | Retrieval | Reranking | Evidence | Stance | Guardrail | System |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cited papers | 0 | 0 | 53 | 17 | 25 | 0 |
| Dense | 23 | 0 | 42 | 85 | 49 | 0 |
| Hybrid rerank | 8 | 14 | 42 | 83 | 39 | 0 |

A manual review required opposing evidence about the same population, intervention and outcome. All six mixed alerts across five claims failed that check. Observed precision was 0/4 for dense and 0/2 for hybrid. These small counts limit generalization. The cited-paper run raised no alerts.

| Claim ID | Mode | Reason the apparent conflict failed review |
| --- | --- | --- |
| 100 | Both | Unequal division of cell properties does not establish nonrandom chromosome segregation. |
| 179 | Hybrid rerank | A study of maternal risk after two pregnancies addressed a different exposure and outcome population. |
| 839 | Dense | Membrane-coated polymeric particles show an alternative mechanism compatible with aptamer targeting. |
| 1150 | Dense | The apparent contradiction concerns TSPAN7 and myeloma. The claim concerns TSPAN3 and acute myelogenous leukemia. |
| 1379 | Dense | The paper measured the mother's risk after delivery. The claim concerns the child's later risk. |

#### Measured latency and Gemini usage

| Mode | Retrieval P50/P95/P99 ms | Reranking P50/P95/P99 ms | Gemini P50/P95/P99 ms | Total P50/P95/P99 ms |
| --- | ---: | ---: | ---: | ---: |
| Cited papers | 0 / 0 / 0 | 0 / 0 / 0 | 981 / 1,918 / 2,383 | 984 / 1,923 / 2,387 |
| Dense | 27 / 95 / 164 | 0 / 0 / 0 | 2,896 / 3,571 / 4,292 | 2,939 / 3,594 / 4,725 |
| Hybrid rerank | 43 / 112 / 220 | 141 / 243 / 271 | 2,901 / 3,558 / 4,239 | 3,098 / 3,780 / 4,754 |

The verifier used Gemini 3.5 Flash-Lite, one paper per prompt, two concurrent requests per claim, a 35-second timeout, a 1,024-token output cap and zero automatic retries. The completion run used up to seven concurrent claims across modes, then six after a connection interruption. The original 90 claims in the cited and dense runs used one claim at a time. These percentiles describe the combined runs. The separate HTTP test above measures steady-state throughput.

| Mode | Saved paper predictions | Input tokens | Output tokens | Estimated USD |
| --- | ---: | ---: | ---: | ---: |
| Cited papers | 339 | 180,332 | 31,873 | 0.13378 |
| Dense | 1,500 | 793,193 | 137,399 | 0.58146 |
| Hybrid rerank | 1,500 | 831,349 | 137,478 | 0.59310 |

The three completed runs account for $1.30834 of estimated usage. They include 180 saved claim results covering 555 paper predictions worth $0.22031. The completion run logged 2,802 successful responses, including 18 from incomplete claims that were replayed after a connection interruption. These extra responses added $0.00729. The new usage estimate is $1.09532 and the combined estimate is $1.31563. These estimates use reported tokens and the configured rates. Provider billing may include additional adjustments.

Checkpoints and raw predictions stay local under the ignored `eval/results/` directory. To recompute the reports from all saved checkpoints, use the matching Gemini configuration and local corpus. The zero limit prevents further provider requests. The comparison reads the saved JSONL files and uses claim-level paired resampling.

```sh
export MAX_GUARDRAIL_RETRIES=0
python -m eval.run_eval --full --gold --resume --limit 0
python -m eval.run_eval --full --verify --modes dense --resume --limit 0
python -m eval.run_eval --full --verify --modes hybrid_rerank --resume --limit 0
python -m eval.compare
```

## Reproduce the measured runs

From the host virtual environment, use the cached weights to work offline. The ingestion, service and evaluation commands share the same configuration. Each API process loads its own models.

```sh
docker compose up -d --wait postgres redis
HF_HUB_OFFLINE=1 LLM_PROVIDER=mock .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, run the following commands from the project root. The benchmark cycles over 36 distinct inputs. The initial verification pass populates Redis before timing starts.

```sh
source .venv/bin/activate
for mode in dense hybrid_rerank
do
  python -m eval.load_test --mode "$mode" --requests 108 --working-set 36 --concurrency 4 --cached-verify --prime
  python -m eval.load_test --mode "$mode" --requests 108 --working-set 36 --concurrency 4
  python -m eval.load_test --mode "$mode" --requests 108 --working-set 36 --concurrency 4 --cold-verify
done
```

To reproduce the four offline verification paths, run the following after the load test. The full run writes a summary and a line-delimited prediction file for every mode. Offline summaries leave quality, provider error counts and dollar estimates null. Each summary includes measured retrieval coverage and timings.

```sh
HF_HUB_OFFLINE=1 LLM_PROVIDER=mock python -m eval.run_eval --full --gold
HF_HUB_OFFLINE=1 LLM_PROVIDER=mock python -m eval.run_eval --full --verify --modes bm25 dense hybrid_rerank
```

The host installation stores the two model snapshots in the Hugging Face cache. A fresh environment downloads the models on its first online run. Docker maintains a separate cache. PostgreSQL and Redis listen only on the local loopback interface.
