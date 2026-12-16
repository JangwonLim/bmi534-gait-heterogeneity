"""RQ1 and data properties: baseline vs response heterogeneity, test-retest, and non-Gaussian / non-stationary checks.

Usage: python -I scripts/hetero.py data/window_features.csv data/TCPCHA_Subjects.csv [n_boot]
"""
import sys, warnings
import numpy as np, pandas as pd, scipy.stats as ss
import statsmodels.formula.api as smf
from common import load, first_visit, retest_controls, FEATS, LABEL
warnings.filterwarnings('ignore')
rng = np.random.default_rng(0)
B = int(sys.argv[3]) if len(sys.argv) > 3 else 200

d = load(sys.argv[1], sys.argv[2]); v1 = first_visit(d); rt = retest_controls(d)
print(f'first visit: {v1.subject.nunique()} people, {len(v1)} windows '
      f'({v1.groupby("subject").group.first().value_counts().to_dict()})')
print(f'retest set: {rt.subject.nunique()} controls with 3 visits, {len(rt)} windows')


def mixed(df, f):
    m = smf.mixedlm(f'{f} ~ dt', df, groups=df.subject, re_formula='~dt').fit(reml=True)
    c = m.cov_re
    return m, m.fe_params['dt'], np.sqrt(c.iloc[0, 0]), np.sqrt(c.iloc[1, 1]), np.sqrt(m.scale)


def boot_people(df, fn, B):
    ids = df.subject.unique(); g = {s: x for s, x in df.groupby('subject')}; out = []
    for _ in range(B):
        pick = rng.choice(ids, len(ids))
        bd = pd.concat([g[s].assign(subject=f'{s}_{i}') for i, s in enumerate(pick)])
        try: out.append(fn(bd))
        except Exception: pass
    return np.array(out)


def ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return f'[{np.percentile(a, 2.5):.3f}, {np.percentile(a, 97.5):.3f}]'


print('\n## 1. Mixed model at the first visit: y = b0 + b1 DT + u0 + u1 DT + e')
print(f'(95% CIs from {B} bootstrap resamples of people)')
mix = {}
for f in FEATS:
    m, b1, su0, su1, se = mixed(v1, f)
    bs = boot_people(v1, lambda x: mixed(x, f)[1:], B)
    mix[f] = (b1, su0, su1, se)
    print(f'{LABEL[f]:16s} b1 {b1:+.3f} {ci(bs[:, 0])} | SD u0 {su0:.3f} {ci(bs[:, 1])} | SD u1 {su1:.3f} {ci(bs[:, 2])} '
          f'| SD e {se:.3f} {ci(bs[:, 3])}')
    print(f'{"":16s} baseline SD / |b1| = {su0/abs(b1):.2f} | response SD / |b1| = {su1/abs(b1):.2f} '
          f'| window var / response var (sigma^2/tau^2) = {se**2/su1**2:.3f}')


print('\n## 2. Test-retest in controls (3 visits): two-way random-effects ICC, people x visits')
def icc2(w):
    """Shrout-Fleiss two-way random effects, single measure. Returns absolute agreement ICC(A,1) and consistency ICC(C,1)."""
    Y = np.asarray(w, float); n, k = Y.shape; gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    a = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    c = (msr - mse) / (msr + (k - 1) * mse)
    return a, c

for f in FEATS:
    s = rt.groupby(['subject', 'visit', 'task'])[f].mean().unstack('task')
    s['resp'] = s.DT - s.ST
    wb, wr = s.ST.unstack('visit'), s.resp.unstack('visit')
    (ba, bc), (ra, rc) = icc2(wb), icc2(wr)
    bb = [icc2(wb.iloc[rng.integers(0, len(wb), len(wb))]) for _ in range(2000)]
    br = [icc2(wr.iloc[rng.integers(0, len(wr), len(wr))]) for _ in range(2000)]
    sp = np.mean([ss.spearmanr(wr[a], wr[b])[0] for a, b in [('V1', 'V2'), ('V2', 'V3'), ('V1', 'V3')]])
    print(f'{LABEL[f]:16s} baseline ICC(A,1) {ba:.2f} {ci([x[0] for x in bb])} ICC(C,1) {bc:.2f} | '
          f'response ICC(A,1) {ra:.2f} {ci([x[0] for x in br])} ICC(C,1) {rc:.2f} | mean Spearman of response between visits {sp:.2f}')


print('\n## 3. Data properties (first visit unless stated)')
print('Skewness of window features:', {LABEL[f]: round(ss.skew(v1[f]), 2) for f in FEATS + ['stride_cv'] if f in v1})
for f in FEATS:
    r = v1.groupby(['subject', 'task'])[f].mean().unstack(); r = (r.DT - r.ST)
    z = (r - r.mean()) / r.std()
    top = z.abs().sort_values(ascending=False).index[:2]
    v_drop = v1[~v1.subject.isin(top)]
    _, b1, su0, su1, _ = mixed(v_drop, f)
    print(f'{LABEL[f]:16s} per-person response: max |z| {z.abs().max():.1f} ({z.abs().idxmax()}) | excess kurtosis {ss.kurtosis(r):.1f} '
          f'| without the two most extreme ({", ".join(top)}): response SD / |b1| = {su1/abs(b1):.2f}, baseline SD / |b1| = {su0/abs(b1):.2f}')

pc = v1.groupby(['subject', 'task']).stride_cv.agg(['mean', 'std'])
print(f'Stride CV: Spearman(person-condition mean, within SD) = {ss.spearmanr(pc["mean"], pc["std"])[0]:.2f} on raw CV, '
      f'{ss.spearmanr(*v1.groupby(["subject","task"]).log_stride_cv.agg(["mean","std"]).values.T)[0]:.2f} on log CV')

m = smf.mixedlm('stride_mean ~ dt * win', v1, groups=v1.subject, re_formula='~dt').fit(reml=True)
print(f'Within-trial trend of the DT effect on stride time: dt:win {m.fe_params["dt:win"]:+.4f} s per window '
      f'(z = {m.tvalues["dt:win"]:.1f}) | ST trend win {m.fe_params["win"]:+.4f} (z = {m.tvalues["win"]:.1f})')

for f in FEATS:
    res = v1[f] - v1.groupby(['subject', 'task'])[f].transform('mean')
    lag = res.groupby([v1.subject, v1.task]).shift(1)
    ok = lag.notna()
    print(f'Lag-1 correlation of adjacent windows (within recording), {LABEL[f]}: r = {np.corrcoef(res[ok], lag[ok])[0, 1]:.2f}')

st = rt[rt.task == 'ST'].groupby(['subject', 'visit']).stride_mean.mean().unstack()
for a, b in [('V1', 'V2'), ('V2', 'V3'), ('V1', 'V3')]:
    t = ss.ttest_rel(st[b], st[a])
    print(f'Control ST stride time drift {a}->{b}: {np.mean(st[b] - st[a]):+.3f} s (paired t = {t.statistic:.1f}, p = {t.pvalue:.3f})')
