# FlashInfer mm_prefix Patch — Technical Details

## Background

When FlashInfer 0.7.5 is used as the vLLM attention backend on NVIDIA Grace Blackwell,
**all multimodal models (gemma-3-mm / Qwen3-VL / llava-onevision / MGM, etc.) are rejected**.

The root cause is this check in `FlashInferBackend`:

```python
# flashinfer.py (original)
@classmethod
def supports_mm_prefix(cls) -> bool:
    return False       # ← FlashInferBackend says NO to mm_prefix
```

When vLLM initializes attention for a model, it calls `supports_mm_prefix()` to decide whether
FlashInfer can be used. If it returns `False`, vLLM silently falls back to TRITON_ATTN / FLASH_ATTN —
completely bypassing FlashInfer and missing out on its accelerated decode / prefill kernels.

## Why doesn't FlashInfer support mm_prefix?

FlashInfer attention kernels assume a **paged KV** layout (uniform pages). The image-prefix part of
multimodal models (mm_prefix) has a special packing format that could theoretically conflict with
standard paged KV.

However, on Grace Blackwell SM121, **gemma-3-4b-it / Qwen3-VL / llava all work perfectly** —
the actual KV cache layout remains paged; mm_prefix just adds a bunch of extra image tokens.

## The patch

**Change one line:**

```python
# Before: return False
# After:  return True
```

File:   `vllm/v1/attention/backends/flashinfer.py`
Target: `FlashInferBackend.supports_mm_prefix` classmethod (added as an override, not a replacement)

## Risk assessment

| Dimension      | Risk | Notes |
|----------------|------|-------|
| Correctness    | Very low | gemma-3-4b-it full path tested on Blackwell SM121 |
| Cross-hardware | Low | On older GPUs (SM80–SM90), non-standard layouts may break kernels, but they will error loudly rather than silently produce wrong output |
| FlashInfer upgrade | Medium | Future FlashInfer versions may properly implement mm_prefix support; this patch is idempotent and will be overwritten |
| `validate_configuration` | **DO NOT PATCH** | It's a parent-class method with a complex signature; runtime-patching it crashes the EngineCore spawn subprocess |

## Tool design

`scripts/apply_patch.py` uses **AST + marker** detection:

```
1. Check PATCH_MARKER ("GRACE-INFER:FLASHINFER_MM_PREFIX_PATCH") or AST for a
   `supports_mm_prefix` method inside FlashInferBackend
2. Already patched → skip, print "⚠️  Already patched"
3. Not patched → cp → flashinfer.py.bak → AST-find insertion point → append PATCH_BLOCK
4. Revert  → regex-match PATCH_MARKER block → remove override
5. Verify  → import, call supports_mm_prefix() == True
```

AST guarantees we insert after the last member of the correct class, and the marker makes revert safe.

## What we do NOT do

- ❌ Do NOT patch `validate_configuration` (parent-class method; signature mismatch crashes EngineCore)
- ❌ Do NOT monkeypatch a `supports_mm_prefix` instance (must be a classmethod so spawn subprocesses inherit it)
- ❌ Do NOT modify FlashInfer C++/CUDA kernels (kernels are fine — this is purely a Python-level gate)
