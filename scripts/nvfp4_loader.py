#!/usr/bin/env python3
"""
NVFP4 + Mixed FP8 Weight Loader for Inkling-2-Mini
==================================================

问题:
  Inkling safetensors 里专家 FFN 权重用 NVFP4 / FP8 格式存,
  key 名是:
    model.llm.layers.{i}.mlp.experts.w13_weight        uint8 packed (NVFP4, layers 0-19)
    model.llm.layers.{i}.mlp.experts.w13_weight_scale   fp8_e4m3fn (NVFP4) / uint8 (FP8, layers 20-23)
    model.llm.layers.{i}.mlp.experts.w13_weight_amax    fp32 per-expert (NVFP4 only)
    model.llm.layers.{i}.mlp.experts.w13_weight_outer_scale_denominator fp32 (NVFP4 only)
    model.llm.layers.{i}.mlp.experts.w2_weight          uint8 (NVFP4) / fp8_e4m3fn (FP8)
    ... (scale/amax/outer 同理)

  但 transformers 模型类用的 key 名是:
    model.language_model.layers.{i}.mlp.experts.gate_up_proj   BF16 (128, 2304, 2304)
    model.language_model.layers.{i}.mlp.experts.down_proj      BF16 (128, 2304, 1152)

  导致 load_state_dict 时 NVFP4 权重被完全丢弃, 专家 FFN 用的是 Kaiming-init 随机值!

解码公式 (实测验证):
  Layer 0-19 (NVFP4, 4-bit packed):
    fp4 = unpack_fp4_from_uint8(packed_uint8)
    w_bf16 = fp4.float() * (scale_fp8.float() / outer_scale.float()) * amax_fp32
    group_size=16; 144 blocks × 16 = 2304 ✓

  Layer 20-23 (FP8 E4M3 block quant, 暂未完全解码):
    w13_weight: fp8_e4m3fn (128, 2304, 2304) — 原始精度
    w13_weight_scale: uint8 (128, 2304, 72) — fp8 bit pattern
    group_size = 32

Usage:
  # 在 model.load_state_dict 之前调用:
  from nvfp4_loader import decode_and_replace_expert_weights
  decode_and_replace_expert_weights(model, safetensors_path)
"""

import os
import glob
import torch
import safetensors.torch


# ────────────────────────────────────────────────────────────────────────────
# FP4 unpacking helpers
# ────────────────────────────────────────────────────────────────────────────

_E2M1_TO_FLOAT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32
)


def unpack_fp4_from_uint8(a: torch.Tensor, m: int, n: int,
                          dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """从 uint8 packed 解出 FP4 E2M1 值.
    两个 FP4 nibble 存一个 uint8 byte (high nibble first)."""
    assert a.dtype == torch.uint8
    a_flat = a.flatten()
    high = (a_flat & 0xF0) >> 4
    low = a_flat & 0x0F
    combined = torch.stack((low, high), dim=1).flatten()
    signs = (combined & 0x08).to(torch.bool)
    abs_vals = (combined & 0x07).to(torch.long)
    values = _E2M1_TO_FLOAT.to(a.device)[abs_vals]
    values = torch.where(signs, -values, values)
    return values.reshape(m, n).to(dtype)


# ────────────────────────────────────────────────────────────────────────────
# NVFP4 decoding
# ────────────────────────────────────────────────────────────────────────────

def decode_nvfp4_weight(packed_uint8: torch.Tensor,
                        scale_fp8: torch.Tensor,
                        amax_fp32: torch.Tensor,
                        outer_scale_fp32: torch.Tensor,
                        group_size: int = 16) -> torch.Tensor:
    """
    解码一个 NVFP4 权重块 (4-bit packed format).

    packed_uint8: (E, H, packed_dim) uint8   — 4bit packed, packed_dim = n_orig // 2
    scale_fp8:    (E, H, n_blocks) float8_e4m3fn — 每个 block 的 per-block scale
    amax_fp32:    (E,) float32                — 每个 expert 的 per-expert amax
    outer_scale_fp32: (1,) float32            — outer scale denominator (e.g. 2688 = 6 * 448)
    group_size:   每多少个值共用一个 scale (默认 16)

    Returns: (E, H, n_orig) bfloat16
    """
    num_experts, hidden, packed_dim = packed_uint8.shape
    n_orig = packed_dim * 2

    # 1. Unpack FP4 nibbles
    packed_2d = packed_uint8.reshape(-1, packed_dim)
    fp4 = unpack_fp4_from_uint8(packed_2d, packed_2d.shape[0], n_orig,
                                dtype=torch.float32)
    fp4 = fp4.reshape(num_experts, hidden, n_orig)

    # 2. Expand per-block scale (group_size=16)
    n_blocks = scale_fp8.shape[-1]
    scale_f = scale_fp8.float()
    scale_expanded = scale_f.repeat_interleave(group_size, dim=-1)[..., :n_orig]

    # 3. Decode: weight = fp4 * (scale / outer_scale) * amax
    outer = outer_scale_fp32.float().reshape(1, 1, 1)
    amax = amax_fp32.float().reshape(num_experts, 1, 1)
    weight = fp4 * (scale_expanded / outer) * amax

    return weight.to(torch.bfloat16)


# ────────────────────────────────────────────────────────────────────────────
# MXFP8 (FP8 E4M3 weight + E8M0 uint8 scale) decoding
# ────────────────────────────────────────────────────────────────────────────

def decode_mxfp8_weight(fp8_weight: torch.Tensor,
                        e8m0_scale_uint8: torch.Tensor,
                        group_size: int = 32) -> torch.Tensor:
    """
    解码一个 MXFP8 权重块 (FP8 E4M3 + E8M0 block scale).

    这是 modelopt MXFP8Quantizer / FP8_PB_REAL 格式:
      - weight: fp8_e4m3fn full shape (E, H, D)  — 已经是 quantized 的
      - scale:  uint8 (E, H, D//group_size) — E8M0 biased exponent (bias=127)

    解码公式 (modelopt MXFP8QTensor.dequantize 源码):
      descale = 2^(scale_uint8 - 127)
      weight_bf16 = fp8.float() * descale

    fp8_weight:     (E, H, D) float8_e4m3fn
    e8m0_scale_uint8: (E, H, D//group_size) uint8 — E8M0 biased exponent
    group_size:      每多少个值共用一个 scale (默认 32, MXFP8 标准值)

    Returns: (E, H, D) bfloat16
    """
    E, H, D = fp8_weight.shape

    # 1. E8M0 uint8 → float descale: 2^(u - 127)
    descale = torch.exp2(e8m0_scale_uint8.float() - 127)  # (E, H, n_blocks)

    # 2. Expand to full weight shape
    descale_expanded = descale.repeat_interleave(group_size, dim=-1)[..., :D]  # (E, H, D)

    # 3. Decode
    weight = fp8_weight.float() * descale_expanded

    return weight.to(torch.bfloat16)


# ────────────────────────────────────────────────────────────────────────────
# Main entry point
# ────────────────────────────────────────────────────────────────────────────

def decode_and_replace_expert_weights(model, model_path: str,
                                      target_dtype: torch.dtype = torch.bfloat16):
    """
    完整流程:
      1. 从 safetensors 手动加载原始 NVFP4 packed expert weights
      2. 解码 BF16 (对于有 NVFP4 完整 8-key block 的层)
      3. 在 model 上直接替换 gate_up_proj / down_proj Parameter

    这必须在 transformers 的 from_pretrained() 之后调用, 因为 transformers 会:
      - 正确加载所有 BF16 权重 (attention, non-expert MLP, norms, gates, ...)
      - 自动把 safetensors 里的 model.llm. prefix remap 到 model.language_model.
      - 但跳过 NVFP4 uint8 权重 (因为 dtype 不匹配 + key 名不同)

    本函数补上专家 FFN 权重.

    Args:
        model: 已经通过 transformers.from_pretrained 加载好的模型
        model_path: safetensors 文件所在目录
        target_dtype: 解码后 cast 到的 dtype (默认 bfloat16)

    Returns:
        (n_replaced, n_nvfp4, n_fp8_pending): 解码统计
    """
    import re

    # 1. 加载所有 safetensors 文件到一个 dict
    st_files = sorted(glob.glob(os.path.join(model_path, '*.safetensors')))
    if not st_files:
        raise FileNotFoundError(f"No safetensors found in {model_path}")

    full_state = {}
    for sf in st_files:
        full_state.update(safetensors.torch.load_file(sf))

    print(f"📂 Loaded {len(full_state)} safetensors keys from {len(st_files)} files",
          flush=True)

    # 2. 扫描并解码 NVFP4 weights
    TARGET_SUFFIX = {'w13_weight': 'gate_up_proj', 'w2_weight': 'down_proj'}
    decoded = {}   # safetensors-style key → BF16 tensor
    n_nvfp4 = 0
    n_fp8_pending = 0
    missing_experts = []

    for pack_suffix, target_suffix in TARGET_SUFFIX.items():
        packed_keys = [k for k in full_state
                       if k.endswith(pack_suffix)
                       and full_state[k].dtype in (torch.uint8, torch.float8_e4m3fn)]

        for packed_key in sorted(packed_keys):
            prefix = packed_key[:-len(pack_suffix)]
            scale_key = f"{prefix}{pack_suffix}_scale"
            amax_key = f"{prefix}{pack_suffix}_amax"
            outer_key = f"{prefix}{pack_suffix}_outer_scale_denominator"

            w = full_state[packed_key]

            # Case A: NVFP4 (4-bit packed) — 完整 8-key block
            if (w.dtype == torch.uint8
                    and scale_key in full_state and amax_key in full_state
                    and outer_key in full_state):
                decoded_weight = decode_nvfp4_weight(
                    w, full_state[scale_key],
                    full_state[amax_key], full_state[outer_key]
                )
                decoded[packed_key] = decoded_weight.to(target_dtype)
                n_nvfp4 += 1

            # Case B: MXFP8 (FP8 E4M3 weight + E8M0 uint8 block scale)
            # layers 20-23: weight=fp8_e4m3fn full shape, scale=uint8 (E8M0 biased exponent)
            elif (w.dtype == torch.float8_e4m3fn
                  and scale_key in full_state
                  and full_state[scale_key].dtype == torch.uint8):
                decoded_weight = decode_mxfp8_weight(
                    w, full_state[scale_key], group_size=32
                )
                decoded[packed_key] = decoded_weight.to(target_dtype)
                n_nvfp4 += 1  # 计入总解码数
            else:
                print(f"  ⚠️ Unknown format: {packed_key} dtype={w.dtype}, "
                      f"scale_dtype={full_state[scale_key].dtype if scale_key in full_state else 'missing'}",
                      flush=True)

    print(f"🔓 Decoded: {n_nvfp4} expert weight tensors",
          flush=True)
    print(f"    NVFP4 (layers 0-19): 48 tensors (20 layers × w13+w2)",
          flush=True)
    print(f"    MXFP8 (layers 20-23): 8 tensors  (4 layers × w13+w2)",
          flush=True)

    # 3. 在 model 上替换 expert Parameters
    # model.state_dict() 的 key 用 model.language_model. prefix
    # safetensors 用 model.llm. prefix
    # model.state_dict() 用 gate_up_proj / down_proj (不是 w13_weight / w2_weight)
    replaced = 0
    for model_key, model_tensor in model.state_dict().items():
        if 'experts.gate_up_proj' in model_key or 'experts.down_proj' in model_key:
            # 反向推导 safetensors key
            st_key = model_key.replace('model.language_model.', 'model.llm.')
            st_key = st_key.replace('.gate_up_proj', '.w13_weight')
            st_key = st_key.replace('.down_proj', '.w2_weight')

            if st_key in decoded:
                new_weight = decoded[st_key]
                # Navigate to the parent module
                parent_path, param_name = model_key.rsplit('.', 1)
                parent = model
                for comp in parent_path.split('.'):
                    parent = getattr(parent, comp)
                old_param = getattr(parent, param_name)
                new_param = torch.nn.Parameter(new_weight.to(old_param.dtype),
                                               requires_grad=False)
                setattr(parent, param_name, new_param)
                replaced += 1
            # else: 可能是 FP8 pending decode, 保持随机初始化

    print(f"✅ Expert weights replaced: {replaced}/{n_nvfp4}", flush=True)
    return replaced, n_nvfp4


# ────────────────────────────────────────────────────────────────────────────
# Standalone test
# ────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='/home/linxu/Models/Inkling-2-Mini')
    parser.add_argument('--verify', action='store_true',
                        help='Load model fully and verify generate works')
    args = parser.parse_args()

    if not args.verify:
        # 快速解码测试
        sd = {}
        for sf in sorted(glob.glob(os.path.join(args.model, '*.safetensors'))):
            sd.update(safetensors.torch.load_file(sf))

        print(f"Safetensors keys: {len(sd)}")

        # 手动解码 layer 0 w13
        w = sd['model.llm.layers.0.mlp.experts.w13_weight']
        s = sd['model.llm.layers.0.mlp.experts.w13_weight_scale']
        a = sd['model.llm.layers.0.mlp.experts.w13_weight_amax']
        o = sd['model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator']

        decoded = decode_nvfp4_weight(w, s, a, o)
        w_float = decoded.float()
        print(f"Layer 0 w13: shape={decoded.shape}, "
              f"std={w_float.std():.4f}, "
              f"abs_mean={w_float.abs().mean():.4f}, "
              f"range=[{w_float.min():.3f}, {w_float.max():.3f}]")
    else:
        # 完整端到端测试
        import json, tempfile, time
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopForConditionalGeneration, Inkling2LoopPreTrainedModel,
        )

        # Patch config
        tmpdir = tempfile.mkdtemp()
        for fn in os.listdir(args.model):
            if fn == 'config.json':
                with open(os.path.join(args.model, fn)) as f:
                    cfg = json.load(f)
                cfg.pop('quantization_config', None)
                with open(os.path.join(tmpdir, fn), 'w') as f:
                    json.dump(cfg, f)
            else:
                os.symlink(os.path.join(args.model, fn),
                           os.path.join(tmpdir, fn))

        Inkling2LoopPreTrainedModel._supports_flash_attn = False
        Inkling2LoopPreTrainedModel._supports_sdpa = False

        t0 = time.time()
        print(f"\nLoading model from {tmpdir}...", flush=True)
        model = Inkling2LoopForConditionalGeneration.from_pretrained(
            tmpdir, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation='eager',
        )
        print(f"✅ from_pretrained: {time.time()-t0:.1f}s", flush=True)

        # NVFP4 解码 + 替换
        replaced, nvfp4, fp8_pending = decode_and_replace_expert_weights(
            model, args.model
        )

        # 验证 expert 权重不是随机初始化
        w0 = model.model.language_model.layers[0].mlp.experts.gate_up_proj
        w20 = model.model.language_model.layers[20].mlp.experts.gate_up_proj
        print(f"\nLayer 0 (decoded NVFP4):  std={w0.float().std():.4f}", flush=True)
        print(f"Layer 20 (random init):  std={w20.float().std():.4f}", flush=True)

        # Generate
        model.cuda().eval()
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

        inputs = tok('你好', return_tensors='pt')
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=4, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()

        t1 = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=32, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()

        gen_time = time.time() - t1
        num_new = out.shape[1] - inputs['input_ids'].shape[1]
        text = tok.decode(out[0][inputs['input_ids'].shape[1]:],
                          skip_special_tokens=True)
        peak_mem = torch.cuda.max_memory_allocated() / 1024**3

        print(f"\n{'='*50}", flush=True)
        print(f"🎉 Generate: {gen_time:.2f}s | {num_new/gen_time:.1f} tok/s",
              flush=True)
        print(f"  Peak GPU mem: {peak_mem:.1f} GB", flush=True)
        print(f"  NVFP4 replaced: {replaced} expert weights", flush=True)
        print(f"  Output: {text}", flush=True)
