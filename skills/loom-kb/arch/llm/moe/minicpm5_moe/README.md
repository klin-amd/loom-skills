# Family: minicpm5_moe

Use the text starter for MiniCPM5-15B-A2.5B Q4_K_M. The 2048-wide router selects 16 of 160 experts by the biased sigmoid score and normalizes the selected unbiased weights. When the GGUF omits routing metadata, use sigmoid gating and normalized weights. Explicit metadata wins. The selection bias has a large common offset. Check the cutoff margin on the unit sigmoid scale and exclude ordered winners that can tie at f32 precision.

Keep the quoted function and parameter tags in decoded text. The MiniCPM controller converts complete tool calls to the runtime XML grammar and renders prior calls in the checkpoint's own syntax. Select thinking mode explicitly when comparing a rendered request against the template.

## Reproduce the R9700 text package

Set `LOOM_ROOT` to the Linux SDK installation and `WORK` to an empty model work directory. Use `tokenizers==0.22.2` in the benchmark tools environment for this recipe. The 1.0.0 Python class lacks the `Tokenizer.encode` method used by `bench_common.Package.ids`. The port reads the tokenizer and template from the model sources.

```bash
SPEC=off VISION=0 CONTEXT_LENGTH=4096 STOP_AFTER=build \
  bash skills/loom-port-llm/port.sh \
  openbmb/MiniCPM5-15B-A2.5B-GGUF:MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  "$WORK" 18552 32 minicpm5-15b
```

Serve $WORK/pkg/model.json with the memory budget printed by the build. Use the same GGUF for the llama.cpp reference in the full loom-benchmark gates. This Q4_K_M recipe keeps the default MoE prefill capacity. Size prefill and the KV pool separately for other weight formats.

## BF16 prefill sizing and output checks on R9700

The BF16 routed-expert path also needs BF16 expert loads in the starter. Use the same
MiniCPM5-15B-A2.5B BF16 GGUF, tokenizer and chat template for both builds. With SDK 0.3.0
on Linux, one R9700 32 GB, no drafter and a 4096-token text context, compare
`--pool 8192 --rows 4 --memory-gib 32 --prefill 256` against the same build with
`--prefill 2304`. Check the execution descriptor and the generated program separately.
Only `prefill_capacity` changed in model.json and the two llm.loom files were byte-identical.

Check inputs on both sides of the chunk boundary. A 2189-token request needs at least nine
chunks at 256 and one at 2304. At 2436 tokens even the larger capacity needs two.
The larger build estimates 6.8 GiB of workspace versus 3.3 GiB and recommends a
38,000,000,000-byte server budget versus 34,000,000,000. The larger recommendation exceeds
the card's VRAM. A successful short request does not establish four-stream capacity.

| Input tokens | 256 prompt_ms | 2304 prompt_ms |
|---:|---:|---:|
| 41 | 56.19 | 56.09 |
| 1030 | 310.02 | 130.08 |
| 2056 | 584.17 | 207.00 |
| 2189 | 630.79 | 214.68 |
| 2436 | 701.17 | 296.08 |
| 3386 | 979.41 | 369.74 |

These are diagnostic medians of the server's prompt time, ten requests per cell in two
warmed sessions per build, ABBA order, four workers, one stream, zero cached tokens,
temperature zero and a one-token limit. Both services used 34,000,000,000 bytes.
One of 60 paired first responses differed. Do not infer client TTFT, completed-response
speed or a safe preset from these numbers.

Before timing longer generations, repeat this 38-token request twice on a fresh service at
temperature zero with thinking off and a 64-token limit.

> A. Write an extensive 600 word technical essay about how operating systems manage memory. Include concrete examples and discuss trade-offs.

Inspect the returned text as well as the token count.
Both capacities could report 64 completion tokens while returning only `#` on a repeat.
The 256 build also failed same-path greedy consistency. Keep both paths under investigation
until repeated single-stream and concurrent outputs, full gates and memory fit are verified.
