"""Task 8 — Pipeline flowchart (two-lane, B&W printable)."""
import os, sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import ROOT

OUT = os.path.join(ROOT, 'plots', 'revision'); os.makedirs(OUT, exist_ok=True)

fig, ax = plt.subplots(figsize=(11, 7.5))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')

def box(x, y, w, h, text, fc='white', fontsize=10):
    p = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle='round,pad=0.08',
                       linewidth=1.3, edgecolor='black', facecolor=fc)
    ax.add_patch(p)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, wrap=True)

def arrow(x1, y1, x2, y2, label=None, style='-|>'):
    ax.add_patch(FancyArrowPatch((x1,y1), (x2,y2), arrowstyle=style,
                                  linewidth=1.2, color='black', mutation_scale=15))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.12, label, ha='center', va='bottom', fontsize=8, style='italic')

# Lane titles
ax.text(2.5, 9.6, 'Stage 1 — Clustering', fontsize=13, fontweight='bold', ha='center')
ax.text(7.5, 9.6, 'Stage 2 — Classification', fontsize=13, fontweight='bold', ha='center')
ax.axvline(5.0, color='grey', linestyle=':', linewidth=1)

# Stage 1 boxes
box(2.5, 8.6, 4.2, 0.7, 'Periodic manual measurements\n(SWP, SC — monthly)')
box(2.5, 7.4, 4.2, 0.7, 'Weekly trajectories\n(weeks 1–15 / 5–14)')
box(2.5, 6.2, 4.2, 0.7, 'Interpolation + outlier screening\n(interp limit=2, IQR Q3+1·IQR)')
box(2.5, 5.0, 4.2, 0.7, 'Fuzzy C-Means\n(m=2, seed=42)')
box(2.5, 3.8, 4.2, 0.8, 'Physiological profile label\nper vine-season (k=3)', fc='#eeeeee')
box(2.5, 2.3, 4.2, 0.9, 'Association tests\n(cracking, firmness, yield)\nANOVA / KW / Tukey / effect sizes')

# Stage 2 boxes
box(7.5, 8.6, 4.2, 0.7, 'Daily sensors\n(dendrometer, SM 20 cm, SM 40 cm)')
box(7.5, 7.4, 4.2, 0.7, 'Stage-level features (24)\nFruitSet / Veraison / Harvest')
box(7.5, 6.2, 4.2, 0.7, '[+] Monthly summaries (4)\nin sensor+manual variant')
box(7.5, 5.0, 4.2, 0.7, 'Classifiers\n(LR, RF, GB, XGBoost)')
box(7.5, 3.8, 4.2, 0.8, 'Predicted profile label\n(on withheld season)', fc='#eeeeee')
box(7.5, 2.3, 4.2, 0.9, 'Evaluation\n(acc, F1, log-loss, Brier,\nbootstrap CI; LOSO)')

# Arrows down each lane
for (y1, y2) in [(8.25, 7.75), (7.05, 6.55), (5.85, 5.35), (4.65, 4.2), (3.4, 2.75)]:
    arrow(2.5, y1, 2.5, y2); arrow(7.5, y1, 7.5, y2)

# Cross-lane arrow: profile label -> classification target
arrow(4.7, 3.8, 5.3, 3.8, label='profile label ⇢ target')

ax.text(5.0, 0.8, 'Outcomes enter only in Stage 1 association tests.\n'
                   'Daily-sensor features never see the outcome variables.',
        ha='center', fontsize=9, style='italic')

fig.tight_layout()
fig.savefig(os.path.join(OUT, 'pipeline_flowchart.png'), dpi=300, bbox_inches='tight')
fig.savefig(os.path.join(OUT, 'pipeline_flowchart.svg'), bbox_inches='tight')
plt.close(fig)

with open(os.path.join(ROOT, 'results', 'revision', 'REVISION_RESULTS.md'), 'a', encoding='utf-8') as f:
    f.write('\n---\n\n## Task 8 — Pipeline flowchart\n\n')
    f.write('- `plots/revision/pipeline_flowchart.png` (300 dpi)\n')
    f.write('- `plots/revision/pipeline_flowchart.svg` (editable)\n\n')
print('Task 8 done.')
