# verify-quant

Prove that a quantized LLM checkpoint really comes from the original weights it claims, before you run it.

Community quantizations (NVFP4, FP8, ...) are usually taken on trust. `verify-quant` checks one against the
original, tensor by tensor:

1. **`plan`**: reads only the safetensors headers of both checkpoints and accounts for every tensor in the
   quantized one: kept unchanged, re-derivable from an original tensor, or *unverified*. It also compares
   `config.json` and every non-weight file, and flags code files (`*.py`, `*.jinja`) that differ, since those run
   under `trust_remote_code`.
2. **`bytes`**: streams the original's bytes for every tensor claimed unchanged and compares them byte for byte.
3. **`requant`**: re-derives each quantized tensor from the original weights with an independent implementation of
   the format, and checks that the stored codes are exactly what the original weights round to.

The original is read from the Hugging Face Hub with HTTP range requests, so only the tensors being checked are
downloaded, never the whole repo. The quantized checkpoint is usually the local copy you are about to run. No GPU
rental needed: a single machine with enough memory for one tensor at a time is enough.

## Usage

No install needed for `plan` and `bytes` (standard library only):

```bash
git clone https://github.com/sdenev/verify-quant && cd verify-quant
python3 -m verify_quant plan  Qwen/Qwen4-35B-A3B@849378c8 ~/models/qwen4-nvfp4
python3 -m verify_quant bytes Qwen/Qwen4-35B-A3B@849378c8 ~/models/qwen4-nvfp4
```

`requant` needs PyTorch. Either install with the extra (`uv tool install "git+https://github.com/sdenev/verify-quant[requant]"`)
or run it in any container that already has torch, e.g. the vLLM image you serve with:

```bash
docker run --rm --gpus all --entrypoint python3 \
  -v $PWD:/vq:ro -v ~/models/qwen4-nvfp4:/q:ro -w /vq vllm/vllm-openai:latest \
  -m verify_quant requant Qwen/Qwen4-35B-A3B@849378c8 /q
```

Both arguments take a local directory or a Hub repo as `org/name[@revision]`. **Pin the original's revision**: the
report records the exact commit it checked against. `HF_TOKEN` is used for gated repos; it is sent to
huggingface.co only, not to the CDN that serves the files.

Useful options: `--include REGEX` limits a run to matching tensor names (try one layer first), `--json FILE` writes
the full per-tensor report, `--device cpu` runs `requant` without a GPU.

Exit codes: `0` pass, `1` a tensor failed, `2` (`requant`) some quantized tensors had no original to check against.

## What `requant` proves, and what it can't

Quantization scales are often picked by a calibration search (e.g. ModelOpt `local_hessian`, `mse`) that cannot be
reproduced without the calibration data. So the verdict does not require matching scales. For each tensor it checks:

- **Codes**: rounding the original weights with the checkpoint's *own* stored scales must give exactly the stored
  codes. A differing code is tolerated only as a **tie**: one level apart, with the original value on the rounding
  boundary between them (`--tie-tol`), where two correct implementations may round differently. Any other
  difference is a real mismatch and fails the tensor.
- **Error**: the dequantized tensor must stay close to the original (`--max-rel-err`, default 0.2; NVFP4 typically
  lands near 0.1, FP8 near 0.03). This catches scales chosen to hide changes, e.g. huge scales that round
  everything to zero.

How the scales compare with plain max calibration is printed for information. Activation scales (`input_scale`)
come purely from calibration and are not checked.

Supported formats:

| Format | Stored as |
|---|---|
| NVFP4 (ModelOpt) | `weight` U8, packed E2M1, low nibble first; `weight_scale` FP8 E4M3 per 16 values; `weight_scale_2` F32 |
| FP8 E4M3 | `weight` F8_E4M3; `weight_scale` F32, per tensor, per row, or shared by sibling tensors |

Mixture-of-experts layers are matched whether the original stores experts per expert or fused 3-D
(`experts.gate_up_proj` / `experts.down_proj`, gate in the first half). Not supported yet: block-scaled FP8
(`weight_scale_inv`), MXFP4, GPTQ/AWQ integer formats, GGUF. Tensors in those formats show up in `plan` as
unverified rather than being skipped silently.

It does not make the model safe by itself. It proves the weights are the original's, quantized. Code that ships
with a checkpoint still needs reading, which is why `plan` lists every code file that differs.

## Tested

Qwen4-35B-A3B (BF16) against [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
on an NVIDIA DGX Spark (GB10): results below. A deliberately tampered copy (one flipped byte, one changed code, one
zeroed tensor with inflated scales) fails all three ways.

Original revision `849378c8`, quant revision `7d83fac3`:

- `plan`: full coverage. 1,258 tensors identical by name and shape, 30,720 NVFP4 expert tensors, 128 FP8
  n-gram shards; nothing unmatched or unused. Config identical apart from `quantization_config`; no code differs.
- Unchanged tensors: all 1,258 (8.26 GB) byte-identical.
- NVFP4 experts, all 40 layers: every 4-bit code reproduced from the BF16 weights with the checkpoint's own
  scales, except 7.26M exact-boundary ties (about 0.02%), all to the adjacent level and at most 2.4e-7 from the
  boundary. `weight_scale_2` matches the gate/up amax exactly; block scales differ from plain max calibration,
  as expected for `local_hessian`.
- FP8 n-gram table, all 128 shards (41 GB of originals, 20.5G codes): bit-exact, 0 ties, worst relative error
  0.026; the shared scale equals plain max calibration.

The full byte and expert runs were done with the one-off scripts this tool grew out of; the tool itself was
run on layer 3 (both checks), the whole n-gram table and the tampered copy, with matching results.

## License

Apache-2.0
