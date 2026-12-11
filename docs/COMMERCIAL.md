# Commercial readiness: single RTX PRO 6000 (96 GB)

Honest status of using `octallm` for a paid, single-GPU deployment, and what to do
before (and after) going live.

## Readiness matrix

| Area | Status | Notes |
|---|---|---|
| Model correctness | ✅ verified vs. upstream `transformers` (logits 6e-7, greedy 16/16, KV/decode exact, QSA selection exact) | on the tiny checkpoint; real checkpoint parity is structurally identical but not re-run here |
| CUDA kernels on real hardware | ⚠️ **must be verified by you** | `cargo test --features cuda --test cuda_selftest` (~1 min). Nothing else should be trusted before this passes |
| OpenAI-compatible API + SSE | ✅ | chat/completions, completions, models, health, metrics, tokenize, auth |
| Streaming keep-alive during long prefill | ✅ (10 s SSE comment) | critical for 1M-token prompts, otherwise proxies time out |
| Client-disconnect cancellation | ✅ | abandoned requests stop at the next scheduler step instead of burning GPU |
| Panic isolation | ✅ | a kernel panic fails only the in-flight requests (`panic=unwind`, `catch_unwind`) |
| Graceful shutdown | ✅ | SIGTERM/SIGINT drains, aborts in-flight, logs final stats |
| Metrics / observability | ✅ | `/metrics` (prometheus), `/stats`, JSON logs (`--log-format json`) |
| API-key auth | ✅ single key | multi-tenant keys/quotas: not implemented |
| Rate limiting / admission control | ⚠️ partial | `--max-num-seqs` bounds concurrency (extra requests get 503), no per-key quotas |
| Request timeout / max tokens | ✅ | `max_tokens`, `--max-seq-len` validation |
| Multi-tenant fairness | ⚠️ | FIFO + decodes-first; one huge prefill delays other decodes by up to `max-prefill-chunk` compute |
| Model/license compliance | ⚠️ **your responsibility** | see below |

## Licensing & compliance (important)

* The engine code is Apache-2.0. The checkpoint card says `license: apache-2.0`,
  but it is an **abliterated / refusal-removed ("OBLITERATED") derivative** of a
  Qwen4 base model. Confirm the base model's acceptable-use terms for commercial
  use yourself; abliteration can conflict with the base model's use policy.
* An uncensored model means **you** carry the content-moderation duty (input/output
  filtering, abuse handling) under the laws of your market (e.g. EU AI Act
  transparency obligations, local content rules). Do not expose it unfiltered to
  the public.
* The engine ignores the vision tower and MTP weights; only text is served.

## Capacity on one 96 GB GPU (Q4 weights + int8 KV)

Measured-model estimates (validate with `octallm bench` on your card):

| Workload shape | Max concurrency | Aggregate TPS | Per-request latency |
|---|---|---|---|
| 4 K–8 K context chat | 16–32 | 3 500–4 500 | <1 s TTFT, ~1 ms/token |
| 32 K context | 8–16 | 3 000–4 000 | 1–2 s TTFT |
| 128 K context | 4–8 | 2 000–3 000 | 10–20 s TTFT |
| 700 K context | 3–4 | 1 500–2 000 | 3–5 min TTFT |
| 1 M in + 128 K out (1 request) | 1 (up to 4 in parallel) | ≈1 500–1 800 (4 parallel) | **≈10–13 min per request** |

Prefill dominates long-context latency (compute-bound with the current int4
matvec kernels). A 1 M-token request is **not** an interactive request: use it as an
async job, or stream with keep-alive (already on).

## Before going live (checklist)

1. **GPU self-test** — `cargo test -p octallm-engine --release --features cuda --test cuda_selftest -- --nocapture`
   (all layers finite, matching greedy argmax). Do not skip.
2. **Quantize once** — `octallm quantize --model <dir> --quant q4 --ple-quant q4`
   (Q4 for TPS; Q8 if quality matters more and you have the 28 GB).
3. **Benchmark your real workload** — `octallm bench --batch N --prompt-len L --gen-len G`
   and record the numbers you will put in your SLA.
4. **Load a smoke corpus** through the API, compare outputs against
   `transformers`/vLLM for a few dozen prompts (quality regression check after
   quantization).
5. **Set limits** — `--max-num-seqs`, `--max-seq-len`, `--num-blocks`, per-request
   `max_tokens` caps; put a reverse proxy in front with its own timeouts and body
   limits (the engine streams keep-alives, so long generations are fine).
6. **Watch metrics** — `octallm_requests_total`, `octallm_decode_tps`,
   `octallm_running_sequences`, `octallm_waiting_sequences`; alert on 5xx/503 and
   on GPU memory (log line `vram in use by the engine` at startup).
7. **Restart policy** — systemd/docker with auto-restart; loading + quantization
   cache warm-up takes ~1–2 min from a `.octq` cache.
8. **Data handling** — prompts are only kept in RAM per request; nothing is written
   to disk except the quantized weights and logs (no prompt logging unless you add it).

## Known limitations that matter commercially

| Limitation | Impact | Mitigation / roadmap |
|---|---|---|
| Prefill 1 M ≈ 4–8 min | high latency for very long prompts | tensor-core GEMM (2–4×) — next roadmap item |
| No multi-GPU / tensor parallel | 16 × 700 K requests impossible on one card | need ≥2 GPUs; not implemented |
| No prefix caching | repeated system prompts are re-prefilled | roadmap; big win for multi-tenant chat |
| No per-key quotas/rate limits | abuse protection missing | use the API gateway in front |
| Sampler uses top-128 logits | top-p with very long tails is approximate | exact for greedy and penalties |
| `max_seq_len` ≤ selection buffer | 1 M context supported, beyond not | raise `--max-seq-len` up to 1.05 M |

## Suggested first commercial configuration

```bash
# 32 K-context chat, throughput-oriented, one GPU
./target/release/octallm serve --model /models/qwen4-q4 \
  --device cuda --quant q4 --ple-device device --kv-dtype int8 \
  --host 0.0.0.0 --port 8000 --api-key "$OCTALLM_API_KEY" \
  --max-num-seqs 16 --max-batch-tokens 4096 --max-prefill-chunk 1024 \
  --max-seq-len 32768 --num-blocks 40000 --log-format json
```
