# -*- coding: utf-8 -*-
# 算 Qwen1.5-MoE-A2.7B 各 kernel 的真实 FLOP / Byte / 算术强度
# 和 roofline.py 里的估值对比

# 模型维度（已确认）
HIDDEN = 2048
INTERMEDIATE = 5632
VOCAB = 151936
NUM_EXPERTS = 60
TOP_K = 4
NUM_LAYERS = 24

# 单个 expert FFN：gate_proj + up_proj + down_proj 三个 GEMM
def gemm_ai(M, K, N, wbytes=2):
    """单个 GEMM Y[M,N] = X[M,K] × W[K,N]，权重加载一次"""
    flop = 2 * M * N * K
    bytes_x = M * K * wbytes
    bytes_w = K * N * wbytes
    bytes_y = M * N * wbytes
    total_bytes = bytes_x + bytes_w + bytes_y
    ai = flop / total_bytes
    return flop, total_bytes, ai

def gemm_ai_large_batch(K, N, wbytes=2):
    """当 batch→∞ 时的稳态算术强度（权重被摊销）"""
    return K * N / (K + N)

print("=" * 72)
print(f"Qwen1.5-MoE-A2.7B  kernel 算术强度验证  (FP16, wbytes=2)")
print("=" * 72)
print(f"{'Kernel':<22} {'FLOP/token':>14} {'Bytes/token':>13} {'AI(实算)':>10} {'AI(估)':>8}")
print("-" * 72)

# 1. Expert FFN 单个 GEMM (gate_proj / up_proj 同维度)
for name, K, N in [('expert gate_proj', HIDDEN, INTERMEDIATE),
                    ('expert up_proj',   HIDDEN, INTERMEDIATE),
                    ('expert down_proj', INTERMEDIATE, HIDDEN)]:
    flop, b, ai = gemm_ai(1, K, N)
    ai_inf = gemm_ai_large_batch(K, N)
    print(f"{name:<22} {flop:>14,} {b:>13,} {ai:>10.3f} {ai_inf:>8.1f}")

print()

# 2. 三层合计（single expert）
total_flop, total_b, _ = gemm_ai(1, HIDDEN, INTERMEDIATE)
f2, b2, _ = gemm_ai(1, HIDDEN, INTERMEDIATE)
f3, b3, _ = gemm_ai(1, INTERMEDIATE, HIDDEN)
sum_f = total_flop + f2 + f3
sum_b = total_b + b2 + b3
print(f"{'expert FFN 3层合计':<22} {sum_f:>14,} {sum_b:>13,} {sum_f/sum_b:>10.3f}")

# 3. QKV projection (HIDDEN → 3×HIDDEN)
qkv_f, qkv_b, qkv_ai = gemm_ai(1, HIDDEN, 3*HIDDEN)
qkv_inf = gemm_ai_large_batch(HIDDEN, 3*HIDDEN)
print(f"{'QKV projection':<22} {qkv_f:>14,} {qkv_b:>13,} {qkv_ai:>10.3f} {qkv_inf:>8.1f}")

# 4. QK^T (1 token decode)
qk_flop = 2 * HIDDEN * HIDDEN  # 1×H @ H×H → 1×H
qk_bytes = 2 * (HIDDEN + HIDDEN*HIDDEN + HIDDEN)  # Q + K + out
print(f"{'QK^T (decode)':<22} {qk_flop:>14,} {qk_bytes:>13,} {qk_flop/qk_bytes:>10.3f}")

# 5. QK^T (prefill, seq=512)
seq = 512
qk_pf_flop = 2 * seq * HIDDEN * HIDDEN
qk_pf_bytes = 2 * (seq*HIDDEN + HIDDEN*HIDDEN + seq*HIDDEN)
print(f"{'QK^T (prefill 512)':<22} {qk_pf_flop:>14,} {qk_pf_bytes:>13,} {qk_pf_flop/qk_pf_bytes:>10.3f}")

# 6. LayerNorm: 逐元素
ln_flop = 5 * HIDDEN       # 2 add + mul + div + mul per element ≈ 5
ln_bytes = 2 * (2 * HIDDEN)  # read input + write output (γ,β 小忽略)
print(f"{'LayerNorm':<22} {ln_flop:>14,} {ln_bytes:>13,} {ln_flop/ln_bytes:>10.3f}")

# 7. Routing gate (hidden → num_experts)
gate_f, gate_b, gate_ai = gemm_ai(1, HIDDEN, NUM_EXPERTS)
print(f"{'routing gate':<22} {gate_f:>14,} {gate_b:>13,} {gate_ai:>10.3f}")

# 8. INT4 dequant (假设 1:8 分组，dequant 权重)
# dequant: 读 int4 weight + 读 per-channel scale → 算 fp16 weight
# 每 8 个 weight 共用 1 个 scale
dequant_flop = 3 * HIDDEN * INTERMEDIATE  # 解包 + 乘 scale
dequant_bytes = (0.5 * HIDDEN * INTERMEDIATE) + (2 * HIDDEN * INTERMEDIATE)
print(f"{'INT4 dequant (per-token分摊)':<22} {dequant_flop:>14,} {dequant_bytes:>13,} {dequant_flop/dequant_bytes:>10.3f}")

print()
print("结论: roofline 里算力受限点的 ~1500/1024 是 prefill 稳态(权重摊销到无限 batch)")
print("      decode(batch=1) 的真实 AI 在 1-3 之间，落在带宽墙区。")