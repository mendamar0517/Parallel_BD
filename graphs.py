import matplotlib.pyplot as plt
import numpy as np

# ── Data ──────────────────────────────────────────────────────
sizes   = ['10K', '100K', '1M']
seq_ms  = [0.585, 4.792, 64.306]
h2d_ms  = [0.053, 0.240,  1.666]
kern_ms = [0.060, 0.107,  0.575]
sort_ms = [0.162, 2.988, 43.645]
d2h_ms  = [0.034, 0.222,  1.866]
tot_ms  = [0.309, 3.556, 47.752]
speedup = [1.90,  1.35,   1.35]

x = np.arange(len(sizes))
width = 0.35

# ── Graph 1: Execution Time Comparison ───────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - width/2, seq_ms, width, label='Sequential', color='steelblue')
ax.bar(x + width/2, tot_ms, width, label='CUDA Total',  color='tomato')
ax.set_title('Execution Time: Sequential vs CUDA')
ax.set_xlabel('Input Size')
ax.set_ylabel('Time (ms)')
ax.set_xticks(x); ax.set_xticklabels(sizes)
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('graph1_exec_time.png', dpi=150)
plt.show()

# ── Graph 2: SpeedUp Bar Chart ────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(sizes, speedup, color=['#2ecc71','#e67e22','#e74c3c'], width=0.4)
ax.axhline(1.0, color='gray', linestyle='--', linewidth=1, label='Baseline (1x)')
for bar, val in zip(bars, speedup):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
            f'{val}x', ha='center', fontweight='bold')
ax.set_title('CUDA SpeedUp over Sequential')
ax.set_xlabel('Input Size')
ax.set_ylabel('SpeedUp (x)')
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('graph2_speedup.png', dpi=150)
plt.show()

# ── Graph 3: Stacked Time Breakdown ──────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(sizes, h2d_ms,  label='H2D Transfer', color='#3498db')
ax.bar(sizes, kern_ms, bottom=h2d_ms, label='Kernel', color='#9b59b6')
ax.bar(sizes, sort_ms, bottom=np.array(h2d_ms)+kern_ms, label='CPU Sort', color='#e67e22')
ax.bar(sizes, d2h_ms,  bottom=np.array(h2d_ms)+kern_ms+sort_ms, label='D2H Transfer', color='#1abc9c')
ax.set_title('CUDA Time Breakdown per Stage')
ax.set_xlabel('Input Size')
ax.set_ylabel('Time (ms)')
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('graph3_breakdown.png', dpi=150)
plt.show()