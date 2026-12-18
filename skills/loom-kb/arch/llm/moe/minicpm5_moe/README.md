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

## BF16 on Radeon AI PRO R9700

Use the BF16 expert loader and a config inspected from MiniCPM5-15B-A2.5B BF16.
Reserve the slug below for the BF16 checkpoint with F32 auxiliary tensors.
The quant selector checks for the presence of BF16, so give mixed quantizations their own slug.
Run from the model work directory with the starter path in `KIT` and the tools Python in `T`.

```bash
"$T" -I "$KIT/build.py" cfg.json pkg --tokenizer tok/tokenizer.json \
  --model-id minicpm5-15b --draft none --context 4096 --pool 8192 --prefill 256 --memory-gib 32 \
  --devices radeon-r9700 --slug minicpm5-15b-a2.5b-bf16-r9700
```

This selects `decode.attn.mask_values` so masked V entries cannot propagate NaNs through zero-weight products.
Check the resolved choice in `pkg/llm_config.json`. Repeat short and long prompts and inspect visible replies even when the token count matches.
