"""Generate vector PDF and SVG figures for the final report."""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from common import load, first_visit
from gaitpdb_validation import load_gaitpdb
from classifier_boundaries import prepare_representations, fit_slice_models_full, mask_groups, TEST_FROM

RES_DIR = os.path.join(ROOT, 'results')
OUT_DIR = os.path.join(ROOT, 'report', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

BLUE = '#1f77b4'
GREEN = '#2ca02c'
RED = '#d62728'
PURPLE = '#9467bd'
BROWN = '#8c564b'
CYAN = '#17becf'
GRAY = '#7f7f7f'
LIGHT_GRAY = '#9a9a9a'
INK = '#111111'
MUTED = '#555555'
GRID = '#e0e0e0'

plt.rcParams.update({
    'font.family': 'Arial',
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
    'mathtext.default': 'regular',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'font.size': 12.0,
    'axes.titlesize': 12.6,
    'axes.labelsize': 11.6,
    'xtick.labelsize': 10.6,
    'ytick.labelsize': 10.6,
    'legend.fontsize': 9.8,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.9,
})


def style_ax(ax, grid_axis='both'):
    for sp in ['top', 'right', 'left', 'bottom']:
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color('#333333')
        ax.spines[sp].set_linewidth(0.9)
    if grid_axis == 'y':
        ax.yaxis.grid(True, color=GRID, lw=0.75)
        ax.xaxis.grid(False)
    elif grid_axis == 'x':
        ax.xaxis.grid(True, color=GRID, lw=0.75)
        ax.yaxis.grid(False)
    else:
        ax.grid(True, color=GRID, lw=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK, direction='out', length=4.0, width=0.85)


def boot_ci(vals, seed=0, B=3000):
    rng = np.random.default_rng(seed)
    a = np.asarray(vals, float)
    b = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(B)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def save_vec(fig, stem):
    pdf_p = os.path.join(OUT_DIR, stem + '.pdf')
    svg_p = os.path.join(OUT_DIR, stem + '.svg')
    fig.savefig(pdf_p, bbox_inches='tight')
    fig.savefig(svg_p, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {stem}.pdf ({os.path.getsize(pdf_p)/1024:.1f} KB) & .svg ({os.path.getsize(svg_p)/1024:.1f} KB)')


def make_fig1():
    strat = pd.read_csv(os.path.join(RES_DIR, 'rq2_extended_stratification.csv'))
    all78 = strat[strat.subgroup == 'All first-visit (78)'].set_index('feature')
    icc_data = {}
    with open(os.path.join(RES_DIR, 'heterogeneity_output.txt')) as f:
        for line in f:
            if 'baseline ICC(A,1)' in line:
                for feat, lab in [('stride_mean', 'Stride time (s)'),
                                  ('log_stride_cv', 'Stride CV (log)'),
                                  ('stance_pct', 'Stance %')]:
                    if line.startswith(lab):
                        parts = line.split('|')
                        b_seg, r_seg = parts[0], parts[1]
                        b_val = float(b_seg.split('ICC(A,1)')[1].strip().split()[0])
                        b_ci = b_seg.split('[')[1].split(']')[0].split(',')
                        r_val = float(r_seg.split('ICC(A,1)')[1].strip().split()[0])
                        r_ci = r_seg.split('[')[1].split(']')[0].split(',')
                        icc_data[feat] = (b_val, float(b_ci[0]), float(b_ci[1]),
                                          r_val, float(r_ci[0]), float(r_ci[1]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    feats = ['stride_mean', 'log_stride_cv', 'stance_pct']
    labels = ['Stride time\n(s)', 'Stride CV\n(log)', 'Stance %\n(%)']
    x = np.arange(len(feats))
    w = 0.35

    base_ratio = [all78.loc[f, 'sd_u0'] / abs(all78.loc[f, 'b1']) for f in feats]
    resp_ratio = [all78.loc[f, 'sd_u1'] / abs(all78.loc[f, 'b1']) for f in feats]
    b1 = ax1.bar(x - w / 2, base_ratio, width=w, color=BLUE, label=r'Baseline SD / $|\beta_1|$ ($u_0$)', zorder=3)
    b2 = ax1.bar(x + w / 2, resp_ratio, width=w, color=GREEN, label=r'Response SD / $|\beta_1|$ ($u_1$)', zorder=3)
    ax1.axhline(1.0, color=MUTED, ls='--', lw=1.0, zorder=2)
    ax1.text(2.40, 1.05, r'SD = $|\beta_1|$', ha='left', va='bottom', color=MUTED, fontsize=9.8)
    for rect in b1:
        h = rect.get_height()
        if 0.80 <= h < 0.92:
            ax1.text(rect.get_x() + rect.get_width() / 2, h - 0.07, f'{h:.2f}',
                     ha='center', va='top', color='white', fontsize=10.0, fontweight='bold')
        elif 0.92 <= h < 1.02:
            ax1.text(rect.get_x() + rect.get_width() / 2, 1.05, f'{h:.2f}',
                     ha='center', va='bottom', color=INK, fontsize=10.0, fontweight='bold')
        else:
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.08, f'{h:.2f}',
                     ha='center', va='bottom', color=INK, fontsize=10.0, fontweight='bold')
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.08, f'{h:.2f}',
                 ha='center', va='bottom', color=GREEN, fontsize=10.0, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=INK)
    ax1.set_xlim(-0.55, 2.98)
    ax1.set_ylim(0, 3.88)
    ax1.set_ylabel(r'Heterogeneity SD relative to $|\beta_1|$', color=INK)
    ax1.set_title('A. Between-person spread at Visit 1 (n = 78)', loc='left', fontweight='bold', pad=8)
    ax1.legend(frameon=False, loc='upper left')
    style_ax(ax1, 'y')

    b_vals = [icc_data[f][0] for f in feats]
    b_lo = [max(0.0, icc_data[f][0] - icc_data[f][1]) for f in feats]
    b_hi = [max(0.0, icc_data[f][2] - icc_data[f][0]) for f in feats]
    r_vals = [icc_data[f][3] for f in feats]
    r_lo = [max(0.0, icc_data[f][3] - icc_data[f][4]) for f in feats]
    r_hi = [max(0.0, icc_data[f][5] - icc_data[f][3]) for f in feats]
    ax2.bar(x - w / 2, b_vals, width=w, color=BLUE, label='Baseline ICC(A,1)', zorder=3)
    ax2.errorbar(x - w / 2, b_vals, yerr=[b_lo, b_hi], fmt='none', ecolor=INK, elinewidth=1.2, capsize=3.8, zorder=4)
    ax2.bar(x + w / 2, r_vals, width=w, color=GREEN, label='Response ICC(A,1)', zorder=3)
    ax2.errorbar(x + w / 2, r_vals, yerr=[r_lo, r_hi], fmt='none', ecolor=INK, elinewidth=1.2, capsize=3.8, zorder=4)
    ax2.axhline(0.0, color=MUTED, lw=0.9, zorder=2)
    for i in range(len(feats)):
        ax2.text(x[i] - w / 2, icc_data[feats[i]][2] + 0.04, f'{b_vals[i]:.2f}',
                 ha='center', va='bottom', color=INK, fontsize=10.0, fontweight='bold')
        ax2.text(x[i] + w / 2, icc_data[feats[i]][5] + 0.04, f'{r_vals[i]:.2f}',
                 ha='center', va='bottom', color=GREEN, fontsize=10.0, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, color=INK)
    ax2.set_ylim(-0.20, 1.18)
    ax2.set_ylabel('Test-retest ICC(A,1) across 3 visits', color=INK)
    ax2.set_title('B. 6-month reliability (24 controls × 3 visits)', loc='left', fontweight='bold', pad=8)
    ax2.legend(frameon=False, loc='upper right', ncol=2, bbox_to_anchor=(1.0, 1.02), fontsize=9.4)
    style_ax(ax2, 'y')

    plt.tight_layout(w_pad=2.0)
    save_vec(fig, 'fig1_rq1')


def make_fig2():
    df = pd.read_csv(os.path.join(RES_DIR, 'rq2_extended_complexity.csv'))
    pp = pd.read_csv(os.path.join(RES_DIR, 'rq2_extended_per_person.csv'))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    subA = df[df.regime == 'PartA_person_z']
    orderA = [
        ('pooled (linear LR)', 'Raw\nPooled'),
        ('person z + linear LR', 'Linear\nLR'),
        ('person z + quadratic LR', 'Quad\nLR'),
        ('person z + k-NN (k=15)', '15-NN'),
        ('person z + Linear SVM', 'Linear\nSVM'),
        ('person z + RBF-SVM', 'RBF\nSVM'),
        ('person z + Random Forest', 'Random\nForest'),
    ]
    xA = np.arange(len(orderA))
    for idx, (m_key, _) in enumerate(orderA):
        vals = subA[subA.model == m_key].bacc.values
        mu = vals.mean(); lo, hi = boot_ci(vals); nf = int((vals <= 0.5).sum())
        col = GRAY if m_key.startswith('pooled') else BLUE
        ax1.bar(xA[idx], mu, width=0.58, color=col, alpha=0.88, zorder=3)
        ax1.errorbar(xA[idx], mu, yerr=[[mu - lo], [hi - mu]], fmt='none', ecolor=INK, elinewidth=1.15, capsize=3.2, zorder=4)
        ax1.text(xA[idx], hi + 0.014, f'{mu:.3f}\n({nf}/78)', ha='center', va='bottom',
                 fontsize=8.6, color=RED if nf >= 20 else INK)
    ax1.axhline(0.5, color=MUTED, ls=':', lw=1.0, zorder=2)
    ax1.set_xticks(xA)
    ax1.set_xticklabels([o[1] for o in orderA], fontsize=9.6)
    ax1.set_ylim(0.45, 1.05)
    ax1.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_xlabel('Classifier (failures ≤ 0.5 in parentheses)', color=MUTED, fontsize=10.0)
    ax1.set_ylabel('Mean balanced accuracy (95% CI)', color=INK)
    ax1.set_title('A. Raw pooled vs. Person z-score (n = 78)', loc='left', fontweight='bold', pad=8, fontsize=11.6)
    style_ax(ax1, 'y')

    subB = df[df.regime == 'PartB_ST_center_k4']
    lasso_vals = pp[(pp.strategy == 'lasso partial pooling') & (pp.k == 4)].bacc.values
    orderB = [
        ('ST center (k=4) + linear LR', 'Linear\nLR'),
        ('ST center (k=4) + quadratic LR', 'Quad\nLR'),
        ('ST center (k=4) + k-NN (k=15)', '15-NN'),
        ('ST center (k=4) + Linear SVM', 'Linear\nSVM'),
        ('ST center (k=4) + RBF-SVM', 'RBF\nSVM'),
        ('ST center (k=4) + Random Forest', 'Random\nForest'),
    ]
    xB = np.array([0, 1, 2, 3, 4, 5, 6.35])
    for idx, (m_key, _) in enumerate(orderB):
        vals = subB[subB.model == m_key].bacc.values
        mu = vals.mean(); lo, hi = boot_ci(vals); nf = int((vals <= 0.5).sum())
        ax2.bar(xB[idx], mu, width=0.58, color=BLUE, alpha=0.88, zorder=3,
                label='ST centering only' if idx == 0 else None)
        ax2.errorbar(xB[idx], mu, yerr=[[mu - lo], [hi - mu]], fmt='none', ecolor=INK, elinewidth=1.15, capsize=3.2, zorder=4)
        ax2.text(xB[idx], hi + 0.014, f'{mu:.3f}\n({nf}/76)', ha='center', va='bottom', fontsize=8.6, color=INK)

    l_m = lasso_vals.mean(); l_lo, l_hi = boot_ci(lasso_vals); l_f = int((lasso_vals <= 0.5).sum())
    ax2.axvline(5.68, color='#cccccc', ls='--', lw=1.0, zorder=2)
    ax2.bar(xB[-1], l_m, width=0.62, color=GREEN, alpha=0.90, zorder=3, label='ST centering + Lasso')
    ax2.errorbar(xB[-1], l_m, yerr=[[l_m - l_lo], [l_hi - l_m]], fmt='none', ecolor=INK, elinewidth=1.15, capsize=3.2, zorder=4)
    ax2.text(xB[-1], l_hi + 0.014, f'{l_m:.3f}\n({l_f}/76)', ha='center', va='bottom',
             fontsize=8.8, color=GREEN, fontweight='bold')
    ax2.axhline(0.5, color=MUTED, ls=':', lw=1.0, zorder=2)
    ax2.set_xticks(xB)
    ax2.set_xticklabels([o[1] for o in orderB] + ['Linear LR\n+ Lasso'], fontsize=9.6)
    ax2.set_xlim(-0.55, 7.00)
    ax2.set_ylim(0.45, 1.08)
    ax2.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_xlabel('Classifier (failures ≤ 0.5 in parentheses)', color=MUTED, fontsize=10.0)
    ax2.set_ylabel('Mean balanced accuracy (95% CI)', color=INK)
    ax2.set_title('B. ST centering vs. partial pooling (k = 4, n = 76)', loc='left', fontweight='bold', pad=8, fontsize=11.6)
    ax2.legend(frameon=False, loc='upper left', ncol=2, fontsize=9.2)
    style_ax(ax2, 'y')

    plt.tight_layout(w_pad=1.8)
    save_vec(fig, 'fig2_complexity')


def make_fig3():
    d_all = load(os.path.join(ROOT, 'data/window_features.csv'), os.path.join(ROOT, 'data/TCPCHA_Subjects.csv'))
    d_v1 = first_visit(d_all).sort_values(['subject', 'task', 'win']).reset_index(drop=True)
    ok = [s for s in d_v1.subject.unique() if (d_v1[d_v1.subject == s].groupby('task').win.max() >= TEST_FROM).all()]
    d_ok, _, meta_te, reps, _ = prepare_representations(d_v1, ok)
    slice_models = fit_slice_models_full(d_ok)

    X_st4 = reps['ST-centered (k=4)']
    ms = mask_groups(meta_te)
    x_s, y_s = X_st4[:, 0], X_st4[:, 2]
    xlim_b = (-0.08, 0.28)
    ylim_b = (-4.5, 5.5)
    gx = np.linspace(xlim_b[0], xlim_b[1], 180)
    gy = np.linspace(ylim_b[0], ylim_b[1], 180)
    XX, YY = np.meshgrid(gx, gy)
    grid_3d = np.column_stack([XX.ravel(), np.zeros(XX.size), YY.ravel()])
    cmap_prob = LinearSegmentedColormap.from_list('st_dt_prob', ['#f1f2f4', '#ffffff', '#d7e8f7'])

    legend_handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=LIGHT_GRAY, alpha=0.65, markersize=7.0, label='ST windows'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=BLUE, markersize=7.2, label='DT: Positive (Δ > 0.027 s)'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor=PURPLE, markersize=6.6, label='DT: Near-zero (0 ≤ Δ ≤ 0.027 s)'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor=RED, markersize=7.8, label='DT: Sign-reversed (Δ < 0 s)'),
        Line2D([0], [0], color=INK, lw=2.0, label='Boundary P(DT | x) = 0.5'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.8))
    for col, (mname, ttl) in enumerate([
        ('Linear LR', 'A. Linear LR (Δ log CV = 0)'),
        ('RBF-SVM', 'B. RBF-SVM (Δ log CV = 0)'),
        ('Random Forest', 'C. Random Forest (Δ log CV = 0)'),
    ]):
        ax = axes[col]
        Z = slice_models[mname].predict_proba(grid_3d)[:, 1].reshape(XX.shape)
        ax.contourf(XX, YY, Z, levels=np.linspace(0.0, 1.0, 11), cmap=cmap_prob, alpha=0.85, zorder=0)
        ax.contour(XX, YY, Z, levels=[0.5], colors=[INK], linewidths=2.0, zorder=4)
        ax.axvline(0.0, color=MUTED, ls=':', lw=0.9, zorder=1)
        ax.axhline(0.0, color=MUTED, ls=':', lw=0.9, zorder=1)
        ax.scatter(x_s[ms['ST']], y_s[ms['ST']], s=18, c=LIGHT_GRAY, alpha=0.45, edgecolors='none', zorder=2)
        ax.scatter(x_s[ms['Pos']], y_s[ms['Pos']], s=24, c=BLUE, alpha=0.72, edgecolors='white', lw=0.35, zorder=3)
        ax.scatter(x_s[ms['NZ']], y_s[ms['NZ']], s=36, c=PURPLE, marker='D', alpha=0.92, edgecolors='white', lw=0.4, zorder=5)
        ax.scatter(x_s[ms['Rev']], y_s[ms['Rev']], s=48, c=RED, marker='^', alpha=0.98, edgecolors='white', lw=0.45, zorder=6)
        ax.set_xlim(*xlim_b)
        ax.set_ylim(*ylim_b)
        ax.set_xlabel('Δ Stride time (s)', color=INK, fontsize=11.8)
        if col == 0:
            ax.set_ylabel('Δ Stance %', color=INK, fontsize=11.8)
        ax.set_title(ttl, loc='left', fontweight='bold', color=INK, pad=7, fontsize=12.0)
        style_ax(ax, 'both')

    fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 1.05),
               ncol=3, frameon=False, fontsize=10.2, handletextpad=0.35, columnspacing=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    save_vec(fig, 'fig3_boundaries')


def make_fig4():
    R = pd.read_csv(os.path.join(RES_DIR, 'rq2_extended_per_person.csv'))
    P = pd.read_csv(os.path.join(RES_DIR, 'rq2_extended_lambda_path.csv'))
    strats = [
        ('ST centering', r'ST center ($\lambda \to \infty$)', GRAY, '--', 'o'),
        ('intercept-only', 'Intercept-only', CYAN, '-.', 's'),
        ('ridge partial pooling', 'Standard Ridge', BLUE, '-', 'o'),
        ('lasso partial pooling', 'Lasso', RED, '-', '^'),
        ('elastic net partial pooling', 'Elastic Net', PURPLE, ':', 'D'),
        ('variance-informed ridge', 'Var-weighted Ridge', GREEN, '-', 'P'),
        ('personal (pooled scaler, CV C)', 'Personal (CV C)', BROWN, '--', 'x'),
    ]
    ks = [1, 2, 4]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.95))

    pooled_bacc = R[(R.strategy == 'pooled') & (R.k == 0)].bacc.mean()
    z_bacc = R[(R.strategy == 'person z-score (all windows)') & (R.k == 0)].bacc.mean()
    for st, lab, col, ls, mk in strats:
        ys = [R[(R.strategy == st) & (R.k == k)].bacc.mean() for k in ks]
        lw = 2.3 if st in ('ridge partial pooling', 'lasso partial pooling', 'variance-informed ridge') else 1.4
        ax1.plot(ks, ys, label=lab, color=col, ls=ls, marker=mk, lw=lw, ms=6.2, zorder=4)
    ax1.axhline(pooled_bacc, color=GRAY, ls=':', lw=1.05)
    ax1.text(0.85, pooled_bacc + 0.006, f'Pooled ({pooled_bacc:.2f})', va='bottom', ha='left', fontsize=8.8, color=MUTED)
    ax1.axhline(z_bacc, color=INK, ls=':', lw=1.0, alpha=0.65)
    ax1.text(0.85, z_bacc + 0.006, f'Optimistic z ({z_bacc:.2f})', va='bottom', ha='left', fontsize=8.8, color=INK)
    ax1.set_xticks(ks)
    ax1.set_xticklabels(['k = 1', 'k = 2', 'k = 4'])
    ax1.set_xlim(0.75, 4.45)
    ax1.set_ylim(0.62, 0.915)
    ax1.set_ylabel('Mean balanced accuracy (n = 76)', color=INK)
    ax1.set_title('A. Balanced accuracy vs. k', loc='left', fontweight='bold', pad=8, fontsize=11.3)
    ax1.legend(frameon=True, facecolor='white', framealpha=0.92, edgecolor='none',
               loc='lower right', bbox_to_anchor=(1.0, 0.12), fontsize=8.2)
    style_ax(ax1, 'both')

    pooled_ll = R[(R.strategy == 'pooled') & (R.k == 0)].ll.mean()
    z_ll = R[(R.strategy == 'person z-score (all windows)') & (R.k == 0)].ll.mean()
    for st, lab, col, ls, mk in strats:
        ys = [R[(R.strategy == st) & (R.k == k)].ll.mean() for k in ks]
        lw = 2.3 if st in ('ridge partial pooling', 'lasso partial pooling', 'variance-informed ridge') else 1.4
        ax2.plot(ks, ys, label=lab, color=col, ls=ls, marker=mk, lw=lw, ms=6.2, zorder=4)
    ax2.axhline(pooled_ll, color=GRAY, ls=':', lw=1.05)
    ax2.text(4.06, pooled_ll, f'Pooled\n({pooled_ll:.2f})', va='center', ha='left', fontsize=8.4, color=MUTED,
             bbox=dict(facecolor='white', edgecolor='none', pad=1.2, alpha=0.92), zorder=6)
    ax2.axhline(z_ll, color=INK, ls=':', lw=1.0, alpha=0.65)
    ax2.text(4.06, z_ll, f'Opt. z\n({z_ll:.2f})', va='center', ha='left', fontsize=8.4, color=INK,
             bbox=dict(facecolor='white', edgecolor='none', pad=1.2, alpha=0.92), zorder=6)
    ax2.set_xticks(ks)
    ax2.set_xticklabels(['k = 1', 'k = 2', 'k = 4'])
    ax2.set_xlim(0.75, 5.05)
    ax2.set_ylim(0.26, 0.66)
    ax2.set_ylabel('Mean log-loss (lower is better)', color=INK)
    ax2.set_title('B. Log-loss vs. k', loc='left', fontweight='bold', pad=8, fontsize=11.3)
    style_ax(ax2, 'both')

    cv_cols = [c for c in P.columns if c.startswith('cv_ll_')]
    df_cols = [c for c in P.columns if c.startswith('df_')]
    for k, col, lab in [(1, PURPLE, 'k = 1'), (2, BLUE, 'k = 2'), (4, RED, 'k = 4')]:
        pk = P[P.k == k]
        dfs = [pk[c].mean() for c in df_cols[1:]]
        lls = [pk[c].mean() for c in cv_cols[1:]]
        bi = int(np.argmin(lls))
        lam_val = float(cv_cols[1 + bi][6:])
        ax3.plot(dfs, lls, '-o', color=col, lw=2.1, ms=5.0,
                 label=f'{lab} (df={dfs[bi]:.2f}, λ={lam_val:.2g})', zorder=4)
        ax3.scatter([dfs[bi]], [lls[bi]], s=96, facecolor='white', edgecolor=col, lw=2.2, zorder=6)
    ax3.axvline(0.0, color=MUTED, ls='--', lw=1.0, label='df = 0 (ST centering)')
    ax3.set_xlabel('Effective personal df(λ)', color=INK)
    ax3.set_ylabel('Inner nested-CV log-loss', color=INK)
    ax3.set_xlim(-0.08, 2.65)
    ax3.set_ylim(0.28, 0.83)
    ax3.set_title('C. Bias-variance path, df(λ)', loc='left', fontweight='bold', pad=8, fontsize=11.3)
    ax3.legend(frameon=True, facecolor='white', framealpha=0.92, edgecolor='none', loc='upper right', fontsize=8.2)
    style_ax(ax3, 'both')

    plt.tight_layout(w_pad=1.5)
    save_vec(fig, 'fig4_rq2_curves')


def make_fig5():
    df_fail = pd.read_csv(os.path.join(RES_DIR, 'failure_analysis_per_person.csv'))
    abl = pd.read_csv(os.path.join(RES_DIR, 'feature_ablation.csv'))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.15))

    ax1.axvspan(-0.027, 0.027, color='#eeeeee', zorder=1, label='Noise band (±0.027 s)')
    ax1.axvline(0.0, color=MUTED, ls=':', lw=0.95, zorder=2)
    ax1.axhline(0.5, color=MUTED, ls='--', lw=0.95, zorder=2)
    rescued = df_fail[(df_fail.st_bacc <= 0.5) & (df_fail.lasso_bacc > 0.5)]
    rem_fail = df_fail[df_fail.lasso_bacc <= 0.5]
    ok_both = df_fail[(df_fail.st_bacc > 0.5) & (df_fail.lasso_bacc > 0.5)]
    for _, r in df_fail.iterrows():
        if abs(r.lasso_bacc - r.st_bacc) > 1e-4:
            col_l = GREEN if r.lasso_bacc > r.st_bacc else '#bbbbbb'
            lw_l = 1.5 if (r.st_bacc <= 0.5 and r.lasso_bacc > 0.5) else 0.85
            ax1.plot([r.delta_stride, r.delta_stride], [r.st_bacc, r.lasso_bacc], color=col_l, lw=lw_l, alpha=0.82, zorder=3)
    changed = df_fail[np.abs(df_fail.lasso_bacc - df_fail.st_bacc) > 1e-4]
    ax1.scatter(changed.delta_stride, changed.st_bacc, s=34, facecolor='white', edgecolor=GRAY, lw=1.2, zorder=4, label='ST centering (before)')
    ax1.scatter(ok_both.delta_stride, ok_both.lasso_bacc, s=38, color=BLUE, edgecolor='white', lw=0.5, alpha=0.85, zorder=5, label='Lasso: > 0.5 (both)')
    ax1.scatter(rescued.delta_stride, rescued.lasso_bacc, s=52, color=GREEN, marker='^', edgecolor='white', lw=0.5, zorder=6, label=f'Rescued from ≤ 0.5 ({len(rescued)}/16)')
    ax1.scatter(rem_fail.delta_stride, rem_fail.lasso_bacc, s=54, color=RED, marker='s', edgecolor='white', lw=0.5, zorder=7, label=f'Remaining ≤ 0.5 ({len(rem_fail)}/76)')
    ax1.set_xlabel('Individual stride-time shift, Δ stride time (s)', color=INK)
    ax1.set_ylabel('Per-subject balanced accuracy (k = 4)', color=INK)
    ax1.set_xlim(-0.055, 0.315)
    ax1.set_ylim(0.32, 1.05)
    ax1.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_title('A. Per-subject rescue vs. stride shift (n = 76)', loc='left', fontweight='bold', pad=8, fontsize=11.6)
    ax1.legend(frameon=True, facecolor='white', framealpha=0.92, edgecolor='none', loc='lower right', fontsize=8.8)
    style_ax(ax1, 'both')

    subsets = ['Stride time only (1D)', 'CV + Stance % only (2D)', 'All 3 features (3D)']
    strats = [
        ('Pooled', 0, GRAY, 'Pooled'),
        ('ST centering', 4, BLUE, 'ST centering'),
        ('Ridge', 4, PURPLE, 'Standard Ridge'),
        ('Lasso', 4, GREEN, 'Lasso'),
    ]
    x = np.arange(len(subsets))
    bw = 0.195
    offsets = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]
    for (st, k, col, lab), off in zip(strats, offsets):
        means, los, his = [], [], []
        for sub in subsets:
            vals = abl[(abl.subset == sub) & (abl.strategy == st) & (abl.k == k)].bacc.values
            m = vals.mean(); lo, hi = boot_ci(vals, B=3000)
            means.append(m); los.append(m - lo); his.append(hi - m)
        ax2.bar(x + off, means, width=bw, color=col, alpha=0.88, label=lab, zorder=3)
        ax2.errorbar(x + off, means, yerr=[los, his], fmt='none', ecolor=INK, elinewidth=1.05, capsize=2.8, zorder=4)
        for xi, m, he in zip(x + off, means, his):
            dx = -0.025 if st == 'Ridge' else (0.025 if st == 'Lasso' else 0.0)
            ax2.text(xi + dx, m + he + 0.013, f'{m:.3f}', ha='center', va='bottom', fontsize=7.9,
                     color=col if st == 'Lasso' else INK, fontweight='bold' if st == 'Lasso' else 'normal')
    ax2.axhline(0.5, color=MUTED, ls=':', lw=1.0, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Stride time\nonly (1D)', 'CV + Stance %\nonly (2D)', 'All 3 features\n(3D)'])
    ax2.set_ylim(0.45, 1.05)
    ax2.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_ylabel('Mean balanced accuracy at k = 4 (95% CI)', color=INK)
    ax2.set_title('B. Feature-subset ablation (n = 76)', loc='left', fontweight='bold', pad=8, fontsize=11.6)
    ax2.legend(frameon=False, loc='upper right', ncol=2, fontsize=9.0)
    style_ax(ax2, 'y')

    plt.tight_layout(w_pad=1.8)
    save_vec(fig, 'fig5_rescue_ablation')


def make_fig6():
    R = pd.read_csv(os.path.join(RES_DIR, 'cross_visit_per_person.csv'))
    order = [
        ('pooled (raw)', 'Pooled\n(raw)'),
        ('ST centering', 'ST\ncenter'),
        ('ridge partial pooling (V1)', 'Ridge\n(V1)'),
        ('elastic net partial pooling (V1)', 'Elastic\nNet (V1)'),
        ('lasso partial pooling (V1)', 'Lasso\n(V1)'),
        ('personal (V1, pooled scaler)', 'Personal\n(V1)'),
    ]
    protA = 'Disjoint same-visit ST re-zeroing (k_st=2) + V1 personal slopes'
    protB = 'V1-only calibration (no V2/V3 re-zeroing)'
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    x = np.arange(len(order))
    w = 0.36

    subA = R[R.protocol == protA]
    v2_m, v2_lo, v2_hi, v3_m, v3_lo, v3_hi = [], [], [], [], [], []
    for st, _ in order:
        a2 = subA[(subA.strategy == st) & (subA.visit == 'V2')].bacc.values
        a3 = subA[(subA.strategy == st) & (subA.visit == 'V3')].bacc.values
        lo2, hi2 = boot_ci(a2); lo3, hi3 = boot_ci(a3)
        v2_m.append(a2.mean()); v2_lo.append(a2.mean() - lo2); v2_hi.append(hi2 - a2.mean())
        v3_m.append(a3.mean()); v3_lo.append(a3.mean() - lo3); v3_hi.append(hi3 - a3.mean())
    ax1.bar(x - w / 2, v2_m, width=w, color=BLUE, alpha=0.88, label='V2 (3 months)', zorder=3)
    ax1.errorbar(x - w / 2, v2_m, yerr=[v2_lo, v2_hi], fmt='none', ecolor=INK, lw=1.15, capsize=3.2, zorder=4)
    ax1.bar(x + w / 2, v3_m, width=w, color=GREEN, alpha=0.84, label='V3 (6 months)', zorder=3)
    ax1.errorbar(x + w / 2, v3_m, yerr=[v3_lo, v3_hi], fmt='none', ecolor=INK, lw=1.15, capsize=3.2, zorder=4)
    for i in range(len(order)):
        ax1.text(x[i] - w / 2 - 0.03, v2_m[i] + v2_hi[i] + 0.015, f'{v2_m[i]:.3f}', ha='center', fontsize=8.4, color=BLUE, fontweight='bold')
        ax1.text(x[i] + w / 2 + 0.03, v3_m[i] + v3_hi[i] + 0.015, f'{v3_m[i]:.3f}', ha='center', fontsize=8.4, color=GREEN, fontweight='bold')
    ax1.axhline(0.5, color=MUTED, ls=':', lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([o[1] for o in order], fontsize=9.6)
    ax1.set_ylim(0.44, 1.02)
    ax1.set_ylabel('Mean balanced accuracy (n = 24)', color=INK)
    ax1.set_title(r'A. Protocol A by visit (re-zeroed, $k_{\mathrm{ST}}$ = 2)', loc='left', fontweight='bold', pad=8, fontsize=11.4)
    ax1.legend(frameon=False, loc='upper left', fontsize=9.4)
    style_ax(ax1, 'y')

    comb = R.groupby(['protocol', 'subject', 'strategy'], sort=False)[['bacc', 'll']].mean().reset_index()
    mA, loA, hiA, mB, loB, hiB = [], [], [], [], [], []
    for st, _ in order:
        aA = comb[(comb.protocol == protA) & (comb.strategy == st)].bacc.values
        aB = comb[(comb.protocol == protB) & (comb.strategy == st)].bacc.values
        l1, h1 = boot_ci(aA); l2, h2 = boot_ci(aB)
        mA.append(aA.mean()); loA.append(aA.mean() - l1); hiA.append(h1 - aA.mean())
        mB.append(aB.mean()); loB.append(aB.mean() - l2); hiB.append(h2 - aB.mean())
    ax2.bar(x - w / 2, mA, width=w, color=BLUE, alpha=0.88, label='Protocol A (same-visit re-zero)', zorder=3)
    ax2.errorbar(x - w / 2, mA, yerr=[loA, hiA], fmt='none', ecolor=INK, lw=1.15, capsize=3.2, zorder=4)
    ax2.bar(x + w / 2, mB, width=w, color=RED, alpha=0.82, label='Protocol B (V1-only)', zorder=3)
    ax2.errorbar(x + w / 2, mB, yerr=[loB, hiB], fmt='none', ecolor=INK, lw=1.15, capsize=3.2, zorder=4)
    for i in range(len(order)):
        dx = 0.04 if i == 0 else 0.02
        ax2.text(x[i] - w / 2 - dx, mA[i] + hiA[i] + 0.015, f'{mA[i]:.3f}', ha='center', fontsize=8.4, color=BLUE, fontweight='bold')
        ax2.text(x[i] + w / 2 + dx, mB[i] + hiB[i] + 0.015, f'{mB[i]:.3f}', ha='center', fontsize=8.4, color=RED, fontweight='bold')
    ax2.axhline(0.5, color=MUTED, ls=':', lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([o[1] for o in order], fontsize=9.6)
    ax2.set_ylim(0.44, 1.00)
    ax2.set_ylabel('Combined V2+V3 balanced accuracy', color=INK)
    ax2.set_title('B. Protocol A vs. Protocol B (combined V2+V3)', loc='left', fontweight='bold', pad=8, fontsize=11.4)
    ax2.legend(frameon=False, loc='upper left', fontsize=9.2)
    style_ax(ax2, 'y')

    plt.tight_layout(w_pad=1.8)
    save_vec(fig, 'fig6_cross_visit')


def make_fig7():
    df_subj = pd.read_csv(os.path.join(RES_DIR, 'prevalence_real_per_person.csv'))
    prevs = [0.50, 0.25, 0.10]
    x_pos = np.arange(len(prevs))
    specs = [
        ('Person z-score', RED, 'o', '-', 'Person z-score (unlabeled)'),
        ('ST centering', BLUE, 's', '--', 'ST centering (k = 4)'),
        ('Ridge', PURPLE, 'D', '-', 'Standard Ridge (k = 4)'),
        ('Var-informed Ridge', CYAN, 'v', '-.', 'Var-weighted Ridge (k = 4)'),
        ('Lasso', GREEN, '^', '-', 'Lasso (k = 4)'),
        ('Personal', BROWN, 'P', ':', 'Personal (CV C, k = 4)'),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))

    for ax, cohort, ttl, band_strat in [
        (ax1, 'Tai Chi (n=76)', 'A. Tai Chi healthy aging (n = 76)', 'Lasso'),
        (ax2, 'PD gaitpdb (n=20)', "B. Parkinson's disease (n = 20)", 'Var-informed Ridge'),
    ]:
        for st_name, col, mk, ls, lab in specs:
            ys, los, his = [], [], []
            for p_dt in prevs:
                vals = df_subj[(df_subj.cohort == cohort) & (df_subj.p_dt == p_dt) & (df_subj.strategy == st_name)].bacc.values
                mu = vals.mean(); lo, hi = boot_ci(vals, B=3000)
                ys.append(mu); los.append(mu - lo); his.append(hi - mu)
            lw = 2.3 if st_name in ('Person z-score', band_strat) else 1.7
            ax.plot(x_pos, ys, color=col, marker=mk, ls=ls, lw=lw, markersize=6.8, label=lab, zorder=4)
            if st_name in ('Person z-score', band_strat):
                ax.fill_between(x_pos, np.array(ys) - np.array(los), np.array(ys) + np.array(his),
                                color=col, alpha=0.11, zorder=1)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(['50% DT\n(balanced)', '25% DT\n(moderate)', '10% DT\n(rare)'], color=INK)
        ax.set_ylim(0.58, 0.96)
        ax.set_ylabel('Mean balanced accuracy (95% CI)', color=INK)
        ax.set_title(ttl, loc='left', fontweight='bold', pad=8, fontsize=11.6)
        style_ax(ax, 'both')

    ax1.legend(frameon=False, loc='lower left', ncol=2, fontsize=8.8)
    plt.tight_layout(w_pad=1.8)
    save_vec(fig, 'fig7_prevalence')


def make_fig8():
    rq1_all = pd.read_csv(os.path.join(RES_DIR, 'gaitpdb_rq1.csv'))
    rq1_pd = rq1_all[rq1_all.cohort == 'PD (gaitpdb)'].set_index('feature')
    strat = pd.read_csv(os.path.join(RES_DIR, 'rq2_extended_stratification.csv'))
    all78 = strat[strat.subgroup == 'All first-visit (78)'].set_index('feature')
    df_cal = pd.read_csv(os.path.join(RES_DIR, 'gaitpdb_rq2_per_person.csv'))
    df_cal_pd = df_cal[df_cal.cohort == 'PD']
    df_pd = load_gaitpdb(os.path.join(ROOT, 'data/gaitpdb_window_features.csv'), group_filter='PD', min_win=3)
    ok_pd = sorted([s for s in df_pd.subject.unique() if (df_pd[df_pd.subject == s].groupby('task').win.max() >= TEST_FROM).all()])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.85))

    feats = ['stride_mean', 'log_stride_cv', 'stance_pct']
    x = np.arange(3)
    w = 0.36
    h_vals = [float(all78.loc[f, 'sigma2_tau2']) for f in feats]
    p_vals = [float(rq1_pd.loc[f, 'sigma2_tau2']) for f in feats]
    b1 = ax1.bar(x - w / 2, h_vals, width=w, color=BLUE, alpha=0.88, label='Tai Chi (n = 78)', zorder=3)
    b2 = ax1.bar(x + w / 2, p_vals, width=w, color=RED, alpha=0.88, label='PD (n = 21)', zorder=3)
    ax1.set_yscale('log')
    ax1.axhline(1.0, color=MUTED, ls='--', lw=0.95, zorder=2)
    for rect, v in zip(b1, h_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v * 1.18, f'{v:.2f}', ha='center', va='bottom', fontsize=9.2, color=INK, fontweight='bold')
    for rect, v in zip(b2, p_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v * 1.18, f'{v:.2f}', ha='center', va='bottom', fontsize=9.2, color=RED, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Stride\ntime', 'Stride CV\n(log)', 'Stance\n%'])
    ax1.set_ylim(0.02, 35.0)
    ax1.set_ylabel(r'Ratio $\sigma^2/\tau_1^2$ (log scale)', color=INK)
    ax1.set_title('A. Variance ratios (RQ1)', loc='left', fontweight='bold', pad=8, fontsize=11.4)
    ax1.legend(frameon=False, loc='upper right', fontsize=8.8)
    style_ax(ax1, 'y')

    pool_m = df_cal_pd[(df_cal_pd.strategy == 'pooled') & (df_cal_pd.k == 0)].bacc.mean()
    ax2.axhline(pool_m, color=GRAY, ls='--', lw=1.2, label=f'Pooled ({pool_m:.2f})', zorder=2)
    curve_specs = [
        ('ST centering', BLUE, 'o', '-', 'ST centering'),
        ('ridge partial pooling', PURPLE, 's', '-', 'Standard Ridge'),
        ('variance-informed ridge', CYAN, 'D', '--', 'Var-weighted Ridge'),
        ('lasso partial pooling', GREEN, '^', '-', 'Lasso'),
        ('personal (pooled scaler, CV C)', RED, 'v', ':', 'Personal (CV C)'),
    ]
    xs = [1, 2, 4]
    for st_name, col, mk, ls, lab in curve_specs:
        ys = [df_cal_pd[(df_cal_pd.strategy == st_name) & (df_cal_pd.k == k)].bacc.mean() for k in xs]
        lw = 2.3 if st_name in ('variance-informed ridge', 'lasso partial pooling', 'ridge partial pooling') else 1.6
        ax2.plot(xs, ys, color=col, marker=mk, ls=ls, lw=lw, markersize=6.5, label=lab, zorder=4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(['k = 1', 'k = 2', 'k = 4'])
    ax2.set_xlim(0.7, 4.3)
    ax2.set_ylim(0.55, 0.94)
    ax2.set_ylabel('Mean balanced accuracy (n = 20)', color=INK)
    ax2.set_title('B. PD calibration curves', loc='left', fontweight='bold', pad=8, fontsize=11.4)
    ax2.legend(frameon=True, facecolor='white', framealpha=0.92, edgecolor='none', loc='lower right', fontsize=8.4)
    style_ax(ax2, 'both')

    st_s = df_cal_pd[(df_cal_pd.strategy == 'ST centering') & (df_cal_pd.k == 4)].set_index('subject')['bacc']
    ri_s = df_cal_pd[(df_cal_pd.strategy == 'ridge partial pooling') & (df_cal_pd.k == 4)].set_index('subject')['bacc']
    m_pd = df_pd[df_pd.subject.isin(ok_pd)].groupby(['subject', 'task'])['stride_mean'].mean().unstack('task')
    d_str = (m_pd['DT'] - m_pd['ST']).reindex(ok_pd)
    se_pd = float(rq1_pd.loc['stride_mean', 'sd_e'])
    ax3.axvspan(-se_pd, se_pd, color='#eeeeee', zorder=0, label=f'Noise (±{se_pd:.3f} s)')
    ax3.axvline(0.0, color=MUTED, ls=':', lw=0.95, zorder=1)
    ax3.axhline(0.5, color=MUTED, ls='--', lw=0.95, zorder=1)
    for s in ok_pd:
        xs_i = float(d_str.loc[s]); y0, y1 = float(st_s.loc[s]), float(ri_s.loc[s])
        if abs(y1 - y0) > 1e-4:
            ax3.plot([xs_i, xs_i], [y0, y1], color=GREEN if y1 > y0 else '#bbbbbb', lw=1.4, alpha=0.85, zorder=2)
    changed = [s for s in ok_pd if abs(float(ri_s.loc[s]) - float(st_s.loc[s])) > 1e-4]
    ax3.scatter([float(d_str.loc[s]) for s in changed], [float(st_s.loc[s]) for s in changed],
                s=34, facecolor='white', edgecolor=GRAY, lw=1.2, zorder=3, label='ST centering')
    resc = [s for s in ok_pd if float(st_s.loc[s]) <= 0.5 and float(ri_s.loc[s]) > 0.5]
    rem = [s for s in ok_pd if float(ri_s.loc[s]) <= 0.5]
    ok_b = [s for s in ok_pd if float(st_s.loc[s]) > 0.5 and float(ri_s.loc[s]) > 0.5]
    ax3.scatter([float(d_str.loc[s]) for s in ok_b], [float(ri_s.loc[s]) for s in ok_b],
                s=42, color=BLUE, edgecolor='white', lw=0.5, zorder=4, label='Ridge: > 0.5')
    ax3.scatter([float(d_str.loc[s]) for s in resc], [float(ri_s.loc[s]) for s in resc],
                s=58, color=GREEN, marker='^', edgecolor='white', lw=0.5, zorder=5, label=f'Rescued ({len(resc)}/5)')
    ax3.scatter([float(d_str.loc[s]) for s in rem], [float(ri_s.loc[s]) for s in rem],
                s=58, color=RED, marker='s', edgecolor='white', lw=0.5, zorder=6, label=f'Remaining ({len(rem)}/20)')
    ax3.set_xlabel('Δ Stride time (s)', color=INK, fontsize=11.8)
    ax3.set_ylabel('Per-patient accuracy (k = 4)', color=INK, fontsize=11.8)
    ax3.set_ylim(0.32, 1.06)
    ax3.set_title('C. PD per-patient rescue (k = 4)', loc='left', fontweight='bold', pad=8, fontsize=12.0)
    ax3.legend(frameon=True, facecolor='white', framealpha=0.94, edgecolor='none', loc='lower right', fontsize=9.2)
    style_ax(ax3, 'both')

    plt.tight_layout(w_pad=1.6)
    save_vec(fig, 'fig8_pd_validation')


def main():
    for f in os.listdir(OUT_DIR):
        if f.endswith('.pdf') or f.endswith('.svg'):
            os.remove(os.path.join(OUT_DIR, f))
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print('\nAll 8 streamlined vector figures (PDF + SVG) generated in report/figures/.')


if __name__ == '__main__':
    main()
