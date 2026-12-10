# -*- coding: utf-8 -*-
# 星载低功耗 roofline：实算算术强度 + decode/prefill 双模式
# 平台：大卫星级 100 W / 50 TOPS INT8 / LEO 500 km
# 核心发现：decode（单 token 实时推理）所有 kernel 都是带宽受限！

import numpy as np
import matplotlib.pyplot as plt

PEAK_TOPS = 50.0
BANDWIDTHS = [50, 100, 200]

AI = np.logspace(-1, 4, 400)

fig, ax = plt.subplots(figsize=(12, 4.8))
fig.subplots_adjust(right=0.90)

# 算力墙
ax.plot(AI, np.full_like(AI, PEAK_TOPS), color='black', lw=2.5,
        label=f'Compute roof: {PEAK_TOPS:.0f} TOPS (INT8)')

# 带宽墙 + 转折点（AI* 写进图例，避免图面拥挤）
colors = ['#e41a1c', '#377eb8', '#4daf4a']
for b, c in zip(BANDWIDTHS, colors):
    perf = np.minimum(b * AI / 1000.0, PEAK_TOPS)
    ridge = PEAK_TOPS * 1000.0 / b
    ax.plot(AI, perf, color=c, lw=2.5,
            label=f'β={b} GB/s  (AI*={ridge:.0f})')
    ax.scatter([ridge], [PEAK_TOPS], marker='X', color=c, s=90, zorder=7,
               edgecolors='white', linewidths=1.2)

# ---- decode cluster ----
# 所有 kernel AI ≈ 0.98–1.25，带宽墙区
x1, x2 = 0.85, 1.4
y1, y2 = 0.05, 0.28
rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                      facecolor='#ff7f00', edgecolor='#cc5500',
                      alpha=0.12, lw=1.5, ls='--', zorder=3)
ax.add_patch(rect)

# 标签贴近方框右上方，用标准实心箭头指向方框
txt = ('Decode (real-time), AI ≈ 1.0\n'
       'expert FFN / QKV · LayerNorm\n'
       'routing gate · QK^T · INT4 dequant')
ax.annotate(txt, xy=(x2, (y1 + y2) / 2), xytext=(2.2, 0.14),
            fontsize=9, color='#cc5500', va='center', ha='left',
            linespacing=1.6,
            arrowprops=dict(arrowstyle='-|>', color='#cc5500', lw=1.2,
                            shrinkA=8, shrinkB=3),
            bbox=dict(facecolor='#fff3e0', edgecolor='#cc5500',
                      boxstyle='round,pad=0.45'))

# ---- prefill 单点 ----
ax.scatter([341], [PEAK_TOPS], marker='^', s=220, color='#6a3d9a', zorder=9,
           edgecolors='white', linewidths=1.6, label='Prefill point (AI=341)')
ax.annotate('Prefill (seq=512)', (341, PEAK_TOPS),
            textcoords='data', xytext=(500, 13),
            fontsize=9, ha='left', va='center', color='#6a3d9a',
            arrowprops=dict(arrowstyle='-|>', color='#6a3d9a', lw=1.2,
                            shrinkA=4, shrinkB=8),
            bbox=dict(facecolor='white', edgecolor='#6a3d9a',
                      boxstyle='round,pad=0.4'))

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Arithmetic Intensity (FLOP / Byte)', fontsize=11)
ax.set_ylabel('Performance (TOPS)', fontsize=11)
ax.set_title('Onboard Roofline (100 W / 50 TOPS INT8)\n'
             'Qwen1.5-MoE-A2.7B — Decode (real-time) vs Prefill',
             fontsize=12, pad=14)
ax.legend(loc='upper left', fontsize=9.5, framealpha=0.9)
ax.grid(True, which='both', ls=':', alpha=0.4)
plt.savefig('roofline.png', dpi=200, bbox_inches='tight')
print('saved roofline.png v5 (decode cluster + prefill dot)')