# Onboard Roofline

> 星载低功耗 roofline 基准 + MoE kernel 瓶颈定位（阶段 4 地基）。

## 平台设定

| 参数 | 值 | 来源 |
| ------ | ----- | ------ |
| 功率 | 100 W | 大卫星级（LEO 500 km） |
| 峰值算力 | 50 TOPS (INT8) | — |
| 候选带宽 | 50 / 100 / 200 GB/s | DDR3 量级 |

## Roofline 图

![roofline](./roofline.png)

- **算力受限（飙车）**：GEMM 类（FFN/QKV AI≈1500、QK^T prefill AI≈1024）→ 落在算力墙；
- **带宽受限（堵车）**：LayerNorm / routing gate / INT4 dequant / QK^T decode（AI 0.5–3.0）→ 落在带宽墙。

## 结论

MoE 推理瓶颈在**逐元素/调度**，不在 GEMM。与 ExpertForge-R1 实测（routing 占 89.5%）吻合。

## 用法

```bash
python roofline.py   # 生成 ./roofline.png
```

## License

Apache-2.0


