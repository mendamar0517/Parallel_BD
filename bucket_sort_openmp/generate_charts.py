#!/usr/bin/env python3
"""
generate_charts.py  —  OpenMP Bucket Sort
Цагаан дэвсгэртэй, LaTeX тайланд тохирсон графикууд
Run:  python3 generate_charts.py
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import os

os.makedirs('charts', exist_ok=True)

# ── Бодит өгөгдөл ────────────────────────────────────────
EXEC = {
    ('Sequential', 10000):    0.448,  ('OpenMP_v1', 10000):   14.819, ('OpenMP_v2', 10000):    0.317,
    ('Sequential', 100000):   2.511,  ('OpenMP_v1', 100000):  65.991, ('OpenMP_v2', 100000):   0.888,
    ('Sequential', 1000000): 21.851,  ('OpenMP_v1', 1000000):618.959, ('OpenMP_v2', 1000000):  6.617,
}
BENCH = {
    (1,10000):0.480,(2,10000):0.496,(4,10000):0.511,(8,10000):0.826,
    (1,100000):4.621,(2,100000):2.245,(4,100000):1.483,(8,100000):1.153,
    (1,1000000):24.410,(2,1000000):13.158,(4,1000000):7.523,(8,1000000):5.803,
}
SIZES=[10_000,100_000,1_000_000]; SL=['10k','100k','1M']; TH=[1,2,4,8]

def su(n,th): return BENCH[(1,n)]/BENCH[(th,n)]

# ── Цагаан стиль ─────────────────────────────────────────
plt.rcParams.update({
    'font.family':'serif','font.size':10,
    'figure.facecolor':'white','axes.facecolor':'white',
    'axes.edgecolor':'#333333','axes.labelcolor':'#222222',
    'xtick.color':'#222222','ytick.color':'#222222','text.color':'#111111',
    'grid.color':'#cccccc','grid.linewidth':0.6,'grid.linestyle':'--',
    'axes.grid':True,'axes.spines.top':False,'axes.spines.right':False,
    'legend.framealpha':0.9,'legend.edgecolor':'#aaaaaa',
})
C10='#1f77b4'; C100='#ff7f0e'; C1M='#2ca02c'
CS='#555555'; CV1='#d62728'; CV2='#1f77b4'

def save(name):
    plt.savefig(f'charts/{name}',dpi=150,bbox_inches='tight',facecolor='white',edgecolor='none')
    plt.close(); print(f'  saved: charts/{name}')

print('Графикуудыг үүсгэж байна...')

# 1. Execution Time
fig,ax=plt.subplots(figsize=(7,4.5))
ax.plot(TH,[BENCH[(th,10000)]for th in TH],'o-',color=C10,lw=1.6,ms=5,label='10,000 elements')
ax.plot(TH,[BENCH[(th,100000)]for th in TH],'s-',color=C100,lw=1.6,ms=5,label='100,000 elements')
ax.plot(TH,[BENCH[(th,1000000)]for th in TH],'^-',color=C1M,lw=1.6,ms=5,label='1,000,000 elements')
ax.set_xlabel('Threads');ax.set_ylabel('Execution time (ms)')
ax.set_title('Bucket Sort (OpenMP): Execution Time')
ax.set_xticks(TH);ax.legend();plt.tight_layout();save('01_execution_time.png')

# 2. Speedup
fig,ax=plt.subplots(figsize=(7,4.5))
ax.plot(TH,[su(10000,th)for th in TH],'o-',color=C10,lw=1.6,ms=5,label='10,000 elements')
ax.plot(TH,[su(100000,th)for th in TH],'s-',color=C100,lw=1.6,ms=5,label='100,000 elements')
ax.plot(TH,[su(1000000,th)for th in TH],'^-',color=C1M,lw=1.6,ms=5,label='1,000,000 elements')
for th in TH:
    ax.annotate(f'{su(1000000,th):.2f}x',(th,su(1000000,th)),
                textcoords='offset points',xytext=(5,4),fontsize=8,color=C1M)
ax.set_xlabel('Threads');ax.set_ylabel('Speedup')
ax.set_title('Bucket Sort (OpenMP): Speedup')
ax.set_xticks(TH);ax.legend();plt.tight_layout();save('02_speedup.png')

# 3. Efficiency
fig,ax=plt.subplots(figsize=(7,4.5))
for n,col,mk,lb in[(10000,C10,'o','10,000 elements'),(100000,C100,'s','100,000 elements'),(1000000,C1M,'^','1,000,000 elements')]:
    ax.plot(TH,[su(n,th)/th for th in TH],f'{mk}-',color=col,lw=1.6,ms=5,label=lb)
ax.axhline(1.0,color='gray',ls='--',lw=1,alpha=0.6)
ax.set_xlabel('Threads');ax.set_ylabel('Efficiency')
ax.set_title('Bucket Sort (OpenMP): Efficiency')
ax.set_xticks(TH);ax.set_ylim(0,1.2);ax.legend();plt.tight_layout();save('03_efficiency.png')

# 4. SpeedUp vs Data Size
fig,ax=plt.subplots(figsize=(7,4.5))
x=np.arange(len(SIZES));w=0.25
for i,(th,col) in enumerate([(2,'#1f77b4'),(4,'#9467bd'),(8,'#d62728')]):
    vals=[su(n,th)for n in SIZES]
    bars=ax.bar(x+(i-1)*w,vals,w,label=f'{th} thread',color=col,alpha=0.85,edgecolor='white',lw=0.5)
    for bar,v in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.04,f'{v:.2f}x',ha='center',va='bottom',fontsize=7.5,color='#333')
ax.axhline(1.0,color='gray',ls='--',lw=1,alpha=0.6)
ax.set_xticks(x);ax.set_xticklabels(SL)
ax.set_xlabel('Өгөгдлийн хэмжээ');ax.set_ylabel('SpeedUp')
ax.set_title('Bucket Sort (OpenMP): SpeedUp vs Data Size')
ax.legend();plt.tight_layout();save('04_speedup_vs_size.png')

# 5. Amdahl's Law
fig,ax=plt.subplots(figsize=(7,4.5))
p=0.90; th_r=np.linspace(1,16,300)
ax.plot(th_r,1/((1-p)+p/th_r),color='#1f77b4',lw=2,label=f"Amdahl's Law (p={p})")
ax.plot(th_r,th_r,ls='--',color='#aaaaaa',lw=1.2,label='Ideal linear')
act=[(th,su(1000000,th))for th in TH]
ax.scatter([t for t,_ in act],[s for _,s in act],color='#d62728',s=60,zorder=5,label='Бодит хэмжилт')
for t,s in act:
    ax.annotate(f'{s:.2f}x',(t,s),textcoords='offset points',xytext=(6,4),fontsize=9,color='#d62728')
ax.set_xlabel('Thread тоо');ax.set_ylabel('SpeedUp')
ax.set_title("Amdahl's Law — Онолын vs Бодит SpeedUp (n=1M)")
ax.set_xlim(1,16);ax.set_ylim(0.5,11)
ax.legend();plt.tight_layout();save('05_amdahl.png')

# 6. v1 vs v2 Overhead
fig,ax=plt.subplots(figsize=(7,4.5))
labels=['Sequential\n(baseline)','OpenMP v1\n(critical section)','OpenMP v2\n(thread-private)']
vals=[EXEC[('Sequential',1000000)],EXEC[('OpenMP_v1',1000000)],EXEC[('OpenMP_v2',1000000)]]
bars=ax.bar(labels,vals,color=[CS,CV1,CV2],width=0.5,edgecolor='white',lw=0.8)
for bar,v in zip(bars,vals):
    ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+max(vals)*0.008,
            f'{v:.2f}ms',ha='center',va='bottom',fontsize=10,color='#333')
sv=vals[0]
for bar,v in zip(bars[1:],vals[1:]):
    ratio=sv/v; lbl=f'{ratio:.2f}x faster' if ratio>1 else f'{1/ratio:.1f}x SLOWER'
    ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()/2,lbl,
            ha='center',va='center',fontsize=9,color='white',fontweight='bold')
ax.set_ylabel('Execution Time (ms)')
ax.set_title('Critical Section vs Thread-Private (n=1,000,000 | 8 thread)')
plt.tight_layout();save('06_overhead.png')

# 7. Computation Time
fig,ax=plt.subplots(figsize=(7,4.5))
ax.plot(TH,[BENCH[(th,10000)]for th in TH],'o-',color=C10,lw=1.6,ms=5,label='10,000 elements')
ax.plot(TH,[BENCH[(th,100000)]for th in TH],'s-',color=C100,lw=1.6,ms=5,label='100,000 elements')
ax.plot(TH,[BENCH[(th,1000000)]for th in TH],'^-',color=C1M,lw=1.6,ms=5,label='1,000,000 elements')
ax.set_xlabel('Threads');ax.set_ylabel('Computation time (ms)')
ax.set_title('Bucket Sort (OpenMP): Computation Time')
ax.set_xticks(TH);ax.legend();plt.tight_layout();save('07_computation_time.png')

# 8. Data Transfer
def dtmb(n,th): return(n*8+n*8+int(n**0.5)*th*8*8)/1e6
fig,ax=plt.subplots(figsize=(7,4.5))
x=np.arange(len(SIZES));w=0.2
for i,(th,col) in enumerate([(1,'#555'),(2,'#1f77b4'),(4,'#9467bd'),(8,'#d62728')]):
    vals=[dtmb(n,th)for n in SIZES]
    bars=ax.bar(x+(i-1.5)*w,vals,w,label=f'{th} thread',color=col,alpha=0.85,edgecolor='white',lw=0.5)
    for bar,v in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.05,f'{v:.1f}',
                ha='center',va='bottom',fontsize=7,color='#333')
ax.set_xticks(x);ax.set_xticklabels(SL)
ax.set_xlabel('Өгөгдлийн хэмжээ');ax.set_ylabel('Data transferred (MB)')
ax.set_title('Bucket Sort (OpenMP): Amount of Data Transferred')
ax.legend();plt.tight_layout();save('08_data_transfer.png')

# 9. Achievable Performance
fig,ax=plt.subplots(figsize=(7,4.5))
for n,col,mk,lb in[(10000,C10,'o','10,000 elements'),(100000,C100,'s','100,000 elements'),(1000000,C1M,'^','1,000,000 elements')]:
    vals=[n/(BENCH[(th,n)]/1000)/1e6 for th in TH]
    ax.plot(TH,vals,f'{mk}-',color=col,lw=1.6,ms=5,label=lb)
    for th,v in zip(TH,vals):
        ax.annotate(f'{v:.0f}',(th,v),textcoords='offset points',xytext=(4,4),fontsize=7,color=col)
ax.set_xlabel('Threads');ax.set_ylabel('Throughput (M elements/sec)')
ax.set_title('Bucket Sort (OpenMP): Achievable Performance')
ax.set_xticks(TH);ax.legend();plt.tight_layout();save('09_achievable_perf.png')

# ════════════════════════════════════════════════════════
# 10. АЖИЛЛАГААНЫ ЕРӨНХИЙ ДАРААЛАЛ
#     std::thread загвартай ижил цагаан стиль
# ════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6.5, 10))
ax.set_xlim(0, 10); ax.set_ylim(0, 22)
ax.axis('off')
fig.patch.set_facecolor('white')

BW, BH, CX = 5.6, 0.62, 5.0

def fbox(cx, y, text, w=None, h=None, fs=8.3):
    w = w or BW; h = h or BH
    r = FancyBboxPatch((cx-w/2,y), w, h, boxstyle='round,pad=0.12',
                       facecolor='white', edgecolor='#333333', lw=0.9, zorder=3)
    ax.add_patch(r)
    ax.text(cx, y+h/2, text, ha='center', va='center', fontsize=fs,
            color='#111111', zorder=4, multialignment='center')

def farr(x, y1, y2):
    ax.annotate('', xy=(x,y2), xytext=(x,y1),
                arrowprops=dict(arrowstyle='->', color='#444444', lw=1.0, mutation_scale=12), zorder=2)

def hln(y, x1, x2): ax.plot([x1,x2],[y,y], color='#444', lw=0.8, zorder=2)
def vln(x, y1, y2): ax.plot([x,x],[y1,y2], color='#444', lw=0.8, zorder=2)

# Эхлэх цэг
ax.plot(CX, 21.3, 'o', color='black', ms=7, zorder=5)
farr(CX, 21.3, 20.9)

# Үндсэн блокууд
main_steps = [
    (20.9, 'Оролтын массив A уншина'),
    (19.7, 'nb = floor(sqrt(N))  —  bucket тоо'),
    (18.5, 'thread_count тодорхойлно'),
    (17.3, 'Thread бүрт chunk хуваарилна'),
]
for y, txt in main_steps:
    fbox(CX, y, txt)
    farr(CX, y, y-0.4) if y > 17.3 else None

farr(CX, 17.3, 16.9)

# Parallel салбарлалт
hln(16.7, 1.4, 8.6)
bxs = [2.0, 5.0, 8.0]
btxts = [
    'Thread 1 өөрийн\nхэсгийг private\nbucket-д ангилна',
    'Thread 2 өөрийн\nхэсгийг private\nbucket-д ангилна',
    'Thread T өөрийн\nхэсгийг private\nbucket-д ангилна',
]
for bx in bxs: vln(bx, 16.9, 16.7)
ax.text(6.5, 15.65, '...', ha='center', va='center', fontsize=12, color='#444')
for bx, bt in zip(bxs, btxts):
    fbox(bx, 14.8, bt, w=2.7, h=0.85, fs=7.5)
    farr(bx, 16.7, 15.65)

# Join
for bx in bxs: vln(bx, 14.8, 14.4)
hln(14.4, 1.4, 8.6)
farr(CX, 14.4, 14.0)

# Үргэлжлэх алхмууд
cont_steps = [
    (14.0, 'Prefix sum: bucket_start[i] тооцно'),
    (12.8, 'Local bucket-уудыг нэгтгэж\nglobal bucket болгоно'),
    (11.4, '#pragma omp parallel for schedule(dynamic):\nbucket бүрийг parallel sort хийнэ'),
    (10.2, 'Bucket-уудыг дарааллан нэгтгэнэ'),
    ( 9.0, 'Үндсэн массив A-д буцаан бичнэ'),
]
for y, txt in cont_steps:
    h = 0.85 if '\n' in txt else BH
    fbox(CX, y, txt, h=h, fs=7.9 if '\n' in txt else 8.3)
    farr(CX, y, y-0.4)

# Дуусах цэг
ax.plot(CX, 8.45, 'o', color='black', ms=5, markerfacecolor='black', zorder=5)
ax.plot(CX, 8.45, 'o', color='black', ms=9, markerfacecolor='none', markeredgewidth=1.2, zorder=4)

plt.tight_layout(pad=0.3)
save('10_flow_diagram.png')

# ════════════════════════════════════════════════════════
# 11. АРХИТЕКТУРЫН ЗУРАГЛАЛ
#     std::thread загвартай ижил стиль
# ════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_xlim(0, 10); ax.set_ylim(0, 8)
ax.axis('off')
fig.patch.set_facecolor('white')

def abox(x, y, w, h, text, fc='white', ec='#333333', fs=8.5, bold=False):
    r = FancyBboxPatch((x,y), w, h, boxstyle='round,pad=0.08',
                       facecolor=fc, edgecolor=ec, lw=1.0, zorder=3)
    ax.add_patch(r)
    ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', color='#111111',
            zorder=4, multialignment='center')

def aarr(x1, y1, x2, y2, style='arc3,rad=0'):
    ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
                arrowprops=dict(arrowstyle='->', color='#333333', lw=0.9,
                                mutation_scale=10,
                                connectionstyle=style), zorder=2)

# CPU outer
cpu = FancyBboxPatch((0.2,3.2), 9.2, 4.5, boxstyle='round,pad=0.1',
                     facecolor='#f8f8f8', edgecolor='#333333', lw=1.2, zorder=1)
ax.add_patch(cpu)
ax.text(4.8, 7.55, 'CPU', ha='center', fontsize=10, fontweight='bold', color='#111111')

# Cores
core_info = [(0.45,5.3,'Core 1','Thread 1','Private\nBuckets 1'),
             (2.7, 5.3,'Core 2','Thread 2','Private\nBuckets 2'),
             (4.95,5.3,'Core 3','...', None),
             (7.0, 5.3,'Core T','Thread T','Private\nBuckets T')]

for cx,cy,cl,tl,bl in core_info:
    abox(cx, cy, 2.1, 1.85, '', fc='white', ec='#555555')
    ax.text(cx+1.05, cy+1.75, cl, ha='center', va='top', fontsize=8, fontweight='bold', color='#111')
    abox(cx+0.3, cy+0.85, 1.5, 0.65, tl, fs=8)
    if bl:
        aarr(cx+1.05, cy, cx+1.05, cy-0.85)

# Local buckets (below cores)
for cx, lbl in [(0.45,'Private\nBuckets 1'),(2.7,'Private\nBuckets 2'),(7.0,'Private\nBuckets T')]:
    abox(cx, 3.25, 2.1, 0.7, lbl, fs=8)

# Main Memory
mm = FancyBboxPatch((2.8,0.15), 4.8, 2.7, boxstyle='round,pad=0.08',
                    facecolor='#f0f4ff', edgecolor='#3333aa', lw=1.0, zorder=2)
ax.add_patch(mm)
ax.text(5.2, 2.72, 'Main Memory', ha='center', fontsize=9, fontweight='bold', color='#3333aa')

abox(3.0, 1.2, 2.1, 0.75, 'Global Buckets', fc='#e0e8ff', fs=8)
abox(5.4, 1.2, 1.9, 0.75, 'Input Array A', fc='#e0e8ff', fs=8)
abox(3.5, 0.28, 3.2, 0.6,  'Output Array A', fc='#e0ffe0', fs=8)

# Arrows: local → global
for cx in [0.45, 2.7, 7.0]:
    aarr(cx+1.05, 3.25, 4.05, 1.95)

# Global → output
aarr(4.05, 1.2, 5.1, 0.88)

# Input ← curved arrow from Thread T area
aarr(6.35, 1.2, 8.05, 3.2, style='arc3,rad=-0.3')

plt.tight_layout(pad=0.3)
save('11_architecture.png')

print('\nДуусав:')
for f in sorted(os.listdir('charts')): print(f'  charts/{f}')