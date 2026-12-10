# satellite-moe

> 星载 MoE 轻量化与容错推理（阶段 4 总仓库）。

## 平台设定

| 参数 | 值 |
| ------ | ----- |
| 功率 | 100 W（大卫星级，LEO 500 km） |
| 峰值算力 | 50 TOPS (INT8) |
| 候选带宽 | 50 / 100 / 200 GB/s |

![roofline](https://ghfast.top/https://raw.githubusercontent.com/brookdach86-stack/satellite-moe/main/roofline/roofline.png)

## 模块

| 模块 | 状态 | 说明 |
| ------ | ----- | ----- |
| [roofline](./roofline/) | ✅ 完成 | 低功耗 roofline 基准尺 + MoE kernel 算术强度实算 |
| moe-lite | 待开工 | MoE 轻量化（expert 融合 / INT4 压缩） |
| seu-kernel | 待开工 | SEU 容错 kernel（故障注入 + 冗余策略） |

## 核心结论（roofline）

Decode（星载实时推理）下 **所有 MoE kernel 的算术强度 AI ≈ 1.0**，全部落在带宽墙区，包括 expert FFN/QKV；只有 prefill（seq=512）的 QK^T 才爬到算力墙（AI=341）。瓶颈在逐元素与调度，与 ExpertForge-R1 实测（CPU routing 占 89.5%）吻合。

## License

Apache-2.0
