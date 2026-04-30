import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

fig, ax = plt.subplots(figsize=(6.5, 13))
ax.set_xlim(0, 10)
ax.set_ylim(0, 26)
ax.axis('off')
fig.patch.set_facecolor('white')

def box(cx, y, w, h, text, fs=8.8):
    rect = FancyBboxPatch((cx-w/2, y), w, h,
                          boxstyle='round,pad=0.15',
                          facecolor='white', edgecolor='black',
                          linewidth=0.9, zorder=3)
    ax.add_patch(rect)
    ax.text(cx, y+h/2, text, ha='center', va='center',
            fontsize=fs, color='black', zorder=4,
            multialignment='center', fontfamily='DejaVu Sans')

def darrow(cx, y1, y2):
    ax.annotate('', xy=(cx, y2), xytext=(cx, y1),
                arrowprops=dict(arrowstyle='->', color='black',
                                lw=0.9, mutation_scale=11), zorder=2)

def hline(y, x1, x2):
    ax.plot([x1, x2], [y, y], color='black', lw=0.9, zorder=2)

def vline(x, y1, y2):
    ax.plot([x, x], [y1, y2], color='black', lw=0.9, zorder=2)

CX = 5.0
BW = 5.8
BH = 0.62

# ── Start dot ──────────────────────────────────────────
ax.plot(CX, 25.3, 'o', color='black', ms=9, zorder=5)
darrow(CX, 25.18, 24.75)

# ── Top sequential blocks ──────────────────────────────
tops = [
    (24.1,  'Оролтын массив A уншина'),
    (23.05, 'nb = floor(sqrt(N))  \u2014  bucket тоо'),
    (22.0,  'thread_count тодорхойлно'),
    (20.95, 'Thread бүрт chunk хуваарилна'),
]
for y, txt in tops:
    box(CX, y, BW, BH, txt)

for y in [24.1, 23.05, 22.0]:
    darrow(CX, y, y - 0.38)

# ── Parallel fork ──────────────────────────────────────
fork_y = 20.95   # bottom of "chunk" box = fork_y
darrow(CX, fork_y, fork_y - 0.35)
hl_y = fork_y - 0.35
hline(hl_y, 1.1, 8.9)

bxs   = [2.0, 5.0, 8.0]
BH2   = 0.95
bot_b = hl_y - 0.3 - BH2   # bottom y of branch boxes

for bx in bxs:
    vline(bx, hl_y, hl_y - 0.3)

labels = [
    'Thread 1 өөрийн\nхэсгийг private\nbucket-д ангилна',
    'Thread 2 өөрийн\nхэсгийг private\nbucket-д ангилна',
    'Thread T өөрийн\nхэсгийг private\nbucket-д ангилна',
]
for bx, lbl in zip(bxs, labels):
    box(bx, hl_y - 0.3 - BH2, 2.55, BH2, lbl, fs=7.5)

# ── Join ───────────────────────────────────────────────
join_y = bot_b - 0.35
for bx in bxs:
    vline(bx, bot_b, join_y)
hline(join_y, 1.1, 8.9)
darrow(CX, join_y, join_y - 0.35)

# ── Bottom sequential blocks ───────────────────────────
cur_top = join_y - 0.35

rest = [
    ('Prefix sum: bucket_start[i] тооцно',            BH),
    ('Local bucket-уудыг нэгтгэж\nglobal bucket болгоно', BH+0.28),
    ('#pragma omp parallel for schedule(dynamic):\nbucket бүрийг parallel sort хийнэ', BH+0.28),
    ('Bucket-уудыг дарааллан нэгтгэнэ',               BH),
    ('Үндсэн массив A-д буцаан бичнэ',                BH),
]

for txt, h in rest:
    fs = 8.0 if '\n' in txt else 8.8
    by = cur_top - h
    box(CX, by, BW, h, txt, fs=fs)
    darrow(CX, cur_top, by + h)
    cur_top = by

# ── End double circle ──────────────────────────────────
end_y = cur_top - 0.5
darrow(CX, cur_top, end_y + 0.13)
ax.plot(CX, end_y, 'o', color='black', ms=5,
        markerfacecolor='black', zorder=5)
ax.plot(CX, end_y, 'o', color='black', ms=11,
        markerfacecolor='none', markeredgewidth=1.2, zorder=4)

plt.tight_layout(pad=0.3)
plt.savefig('/home/claude/flow_diagram.png', dpi=180,
            bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print("saved")