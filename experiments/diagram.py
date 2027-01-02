"""Architecture diagram of Syn2Pre (report/figures/architecture.png)."""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
if os.environ.get('FIG_LANG'):
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import figlang; figlang.install(os.environ['FIG_LANG'])

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'report', 'figures')
BLUE, BLUE_L, GREY, INK, ORANGE = '#257de0', '#e8f1fc', '#8a8a8a', '#191919', '#f47230'

fig, ax = plt.subplots(figsize=(13, 7.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 7.2); ax.axis('off')


def box(x, y, w, h, title, body, fc=BLUE_L, ec=BLUE, tsize=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h - 0.22, title, ha='center', va='top', fontsize=tsize, weight='bold', color=INK)
    ax.text(x + w / 2, y + h - 0.62, body, ha='center', va='top', fontsize=8.6, color='#333333', linespacing=1.45)


def arrow(x0, y0, x1, y1, text=None, color=INK, dx=0, dy=0.12, ls='-', rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=14, lw=1.4, color=color,
                                 linestyle=ls, connectionstyle=f'arc3,rad={rad}'))
    if text: ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, ha='center', va='bottom', fontsize=8.4, color=color, style='italic')


# lane labels
ax.text(0.15, 6.95, 'LEARNING   ( :learn — one pass, online )', fontsize=10, weight='bold', color=GREY, va='top')
ax.text(0.15, 3.05, 'INFERENCE   ( :freeze + ? — partial observation )', fontsize=10, weight='bold', color=GREY, va='top')
ax.plot([0.15, 12.85], [3.35, 3.35], color='#dddddd', lw=1)

# learning lane
box(0.2, 4.55, 2.3, 2.0, 'Complete obs.', 'typed row, e.g. a window\nx(t−k)…x(t) → x(t+1)\nr → scalar\ns → one-hot block', fc='#f6f6f6', ec=GREY)
box(3.6, 4.0, 4.0, 2.75, 'B1 field  (witness table)', 'one row per DISTINCT observation\nY_b = [ minus_b | plus_b ]\nmass m_b   (count)\ncontrast h_bj   (per witness × coordinate)\n\nN distinct rows  →  O(N²·d) training')
box(8.6, 4.0, 4.1, 2.75, 'B2 field  (transitions)', 'sparse counts m_uv of\nwitness u → witness v\nbetween consecutive events\nof one episode\n\n(+ 2 contrast coefficients per\n transition for distributed states)')
arrow(2.5, 5.55, 3.6, 5.55); ax.text(3.05, 5.38, 'φ: new row\nor m_b += 1', ha='center', va='top', fontsize=8.2, color=INK, style='italic')
ax.text(5.6, 4.2, 'ψ: h_bj += (target − predicted) / (1+m_b) · gate', ha='center', fontsize=8.2, color=ORANGE, style='italic')
arrow(7.6, 5.0, 8.6, 5.0, 'φ: m_uv += 1', dy=0.15)

# inference lane
box(0.2, 0.55, 2.5, 2.1, 'Partial observation', 'some coordinates = ?\n(next token, past token,\nany interior gap)', fc='#f6f6f6', ec=GREY)
box(3.6, 0.35, 4.0, 2.45, 'Reflect  →  realise', 'ℓ_b = Σ_obs j [ h_bj − ½ e^(−h_bj/2) r_bj² / ρ ]\na_b ∝ m_b · exp(ℓ_b)   (softmax)\nhard mode: only exact matches admitted\n\nŷ = Σ_b a_b Y_b   (weighted mean)')
box(8.6, 0.35, 4.1, 2.45, 'Live actuality  (dyad)', 'previous actuality a_prev over witnesses\n  × B2 conditional m_uv / Σ_w m_uw\n  × current evidence\n→ replaces a  (one extra step of context)\n\nindependent mode / :test: B2 not used')
arrow(2.7, 1.6, 3.6, 1.6)
arrow(5.6, 4.0, 5.6, 2.8, 'reads rows, masses,\ncontrasts', dx=0.85, dy=-0.25, color=BLUE)
arrow(10.65, 4.0, 10.65, 2.8, 'reads m_uv', dx=0.5, dy=-0.1, color=BLUE)
arrow(7.6, 1.25, 8.6, 1.25, 'a', dy=0.08)
arrow(8.6, 2.05, 7.6, 2.05, 'a (live)', dy=0.08)
ax.text(5.6, 0.12, 'output: completed coordinates (real) or a distribution over symbols (one-hot block of ŷ)', ha='center', fontsize=8.6, color=INK)
fig.savefig(os.path.join(FIG, 'architecture.png'), dpi=170, bbox_inches='tight'); print('ok')
