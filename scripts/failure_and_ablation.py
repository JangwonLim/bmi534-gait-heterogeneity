"""Per-subject failure/rescue analysis and feature-subset ablation (1D, 2D, 3D)."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import load, first_visit, FEATS
from rq2_extended import (
    TEST_FROM, LAMS_RIDGE, LAMS_LASSO,
    lr_fit, proba, person_ll, boot_ci,
    calibrate_ridge, calibrate_enet_fista,
)

warnings.filterwarnings('ignore')


def fit_pooled_centered_sub(tr_df, feats):
    mu = tr_df[tr_df.task == 'ST'].groupby('subject')[feats].mean()
    Xc = tr_df[feats].values - mu.loc[tr_df.subject].values
    sc = StandardScaler().fit(Xc)
    th0 = lr_fit(sc.transform(Xc), tr_df['dt'].values)
    return sc, th0


def eval_subset_loso(d_v1, ok, feats, subset_name, ks=(2, 4)):
    """Outer LOSO with inner 5-fold GroupKFold for a given feature subset."""
    by_s = {s: g.copy() for s, g in d_v1.groupby('subject')}
    rows = []

    for s in ok:
        tr = d_v1[d_v1.subject != s]
        g = by_s[s]
        te = g[g.win >= TEST_FROM]
        yt = te['dt'].values

        sc_raw = StandardScaler().fit(tr[feats].values)
        th_raw = lr_fit(sc_raw.transform(tr[feats].values), tr['dt'].values)
        p_raw = proba(th_raw, sc_raw.transform(te[feats].values))
        rows.append(dict(subset=subset_name, strategy='Pooled', k=0, subject=s,
                         bacc=balanced_accuracy_score(yt, p_raw >= 0.5), ll=person_ll(yt, p_raw)))

        scc, th0 = fit_pooled_centered_sub(tr, feats)

        tr_ok = [u for u in tr.subject.unique() if u in set(ok)]
        tr_sub = tr[tr.subject.isin(tr_ok)].reset_index(drop=True)
        inner_splits = []
        for itr, iva in GroupKFold(5).split(tr_sub, groups=tr_sub.subject):
            va_subjs = set(tr_sub.iloc[iva].subject.unique())
            tr_in = tr[~tr.subject.isin(va_subjs)]
            scc_in, th0_in = fit_pooled_centered_sub(tr_in, feats)
            inner_splits.append((scc_in, th0_in, sorted(va_subjs)))

        for k in ks:
            cal = g[g.win < k]
            mu_s = cal[cal.task == 'ST'][feats].mean().values
            Xc = scc.transform(cal[feats].values - mu_s)
            Xt = scc.transform(te[feats].values - mu_s)
            yc = cal['dt'].values

            p_st = proba(th0, Xt)
            rows.append(dict(subset=subset_name, strategy='ST centering', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, p_st >= 0.5), ll=person_ll(yt, p_st)))

            best_r_lam, best_r_ll = LAMS_RIDGE[0], np.inf
            for lam in LAMS_RIDGE:
                lls = []
                for scc_in, th0_in, va_subjs in inner_splits:
                    for vs in va_subjs:
                        vg = by_s[vs]
                        vc = vg[vg.win < k]; vt = vg[vg.win >= TEST_FROM]
                        vmu = vc[vc.task == 'ST'][feats].mean().values
                        vXc = scc_in.transform(vc[feats].values - vmu)
                        vXt = scc_in.transform(vt[feats].values - vmu)
                        th = calibrate_ridge(th0_in, vXc, vc['dt'].values, lam)
                        lls.append(person_ll(vt['dt'].values, proba(th, vXt)))
                mll = float(np.mean(lls))
                if mll < best_r_ll:
                    best_r_ll, best_r_lam = mll, lam

            th_r = calibrate_ridge(th0, Xc, yc, best_r_lam)
            pr = proba(th_r, Xt)
            rows.append(dict(subset=subset_name, strategy='Ridge', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, pr >= 0.5), ll=person_ll(yt, pr)))

            best_l_lam, best_l_ll = LAMS_LASSO[0], np.inf
            for lam in LAMS_LASSO:
                lls = []
                for scc_in, th0_in, va_subjs in inner_splits:
                    for vs in va_subjs:
                        vg = by_s[vs]
                        vc = vg[vg.win < k]; vt = vg[vg.win >= TEST_FROM]
                        vmu = vc[vc.task == 'ST'][feats].mean().values
                        vXc = scc_in.transform(vc[feats].values - vmu)
                        vXt = scc_in.transform(vt[feats].values - vmu)
                        th = calibrate_enet_fista(th0_in, vXc, vc['dt'].values, lam1=lam, lam2=0.0)
                        lls.append(person_ll(vt['dt'].values, proba(th, vXt)))
                mll = float(np.mean(lls))
                if mll < best_l_ll:
                    best_l_ll, best_l_lam = mll, lam

            th_l = calibrate_enet_fista(th0, Xc, yc, lam1=best_l_lam, lam2=0.0)
            pl = proba(th_l, Xt)
            rows.append(dict(subset=subset_name, strategy='Lasso', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, pl >= 0.5), ll=person_ll(yt, pl)))

    return pd.DataFrame(rows)


def main():
    d_all = load('data/window_features.csv', 'data/TCPCHA_Subjects.csv')
    d_v1 = first_visit(d_all).sort_values(['subject', 'task', 'win']).reset_index(drop=True)
    ok = [s for s in d_v1.subject.unique() if (d_v1[d_v1.subject == s].groupby('task').win.max() >= TEST_FROM).all()]
    print(f'Matched test subjects: n = {len(ok)}')

    R3 = pd.read_csv('results/rq2_extended_per_person.csv')
    piv_st = R3[(R3.strategy == 'ST centering') & (R3.k == 4)].set_index('subject')['bacc']
    piv_las = R3[(R3.strategy == 'lasso partial pooling') & (R3.k == 4)].set_index('subject')['bacc']
    piv_rid = R3[(R3.strategy == 'ridge partial pooling') & (R3.k == 4)].set_index('subject')['bacc']
    piv_int = R3[(R3.strategy == 'intercept-only') & (R3.k == 4)].set_index('subject')['bacc']
    piv_pool = R3[(R3.strategy == 'pooled') & (R3.k == 0)].set_index('subject')['bacc']

    frows = []
    for s in ok:
        g = d_v1[d_v1.subject == s]
        st_m = g[g.task == 'ST']['stride_mean'].mean()
        dt_m = g[g.task == 'DT']['stride_mean'].mean()
        d_str = dt_m - st_m
        frows.append(dict(
            subject=s,
            st_stride=st_m,
            delta_stride=d_str,
            pooled_bacc=float(piv_pool.loc[s]),
            st_bacc=float(piv_st.loc[s]),
            int_bacc=float(piv_int.loc[s]),
            ridge_bacc=float(piv_rid.loc[s]),
            lasso_bacc=float(piv_las.loc[s]),
        ))
    df_fail = pd.DataFrame(frows)
    df_fail.to_csv('results/failure_analysis_per_person.csv', index=False)

    n_rescued = int(((df_fail.st_bacc <= 0.5) & (df_fail.lasso_bacc > 0.5)).sum())
    n_new_fail = int(((df_fail.st_bacc > 0.5) & (df_fail.lasso_bacc <= 0.5)).sum())
    n_imp = int((df_fail.lasso_bacc > df_fail.st_bacc + 1e-6).sum())
    n_tie = int((np.abs(df_fail.lasso_bacc - df_fail.st_bacc) <= 1e-6).sum())
    n_low = int((df_fail.lasso_bacc < df_fail.st_bacc - 1e-6).sum())
    rev = df_fail[df_fail.delta_stride < 0]
    rev_resc = int((rev.lasso_bacc > 0.5).sum())
    rem = df_fail[df_fail.lasso_bacc <= 0.5]
    print(f'Rescued from ST<=0.5: {n_rescued}/16 | New failures: {n_new_fail}/76')
    print(f'Lasso vs ST: improved {n_imp}, tied {n_tie}, lowered {n_low}')
    print(f'Reversed responders (delta<0): {len(rev)} total, rescued by Lasso: {rev_resc}/{len(rev)}')
    print('Remaining 4 Lasso failures:')
    print(rem[['subject', 'delta_stride', 'pooled_bacc', 'st_bacc', 'int_bacc', 'lasso_bacc']].to_string(index=False))

    print('\nRunning leak-free Feature-Subset Ablation (1D & 2D)...')
    df_1d = eval_subset_loso(d_v1, ok, ['stride_mean'], 'Stride time only (1D)', ks=(2, 4))
    df_2d = eval_subset_loso(d_v1, ok, ['log_stride_cv', 'stance_pct'], 'CV + Stance % only (2D)', ks=(2, 4))

    map_3d = {
        ('pooled', 0): ('Pooled', 0),
        ('ST centering', 2): ('ST centering', 2),
        ('ridge partial pooling', 2): ('Ridge', 2),
        ('lasso partial pooling', 2): ('Lasso', 2),
        ('ST centering', 4): ('ST centering', 4),
        ('ridge partial pooling', 4): ('Ridge', 4),
        ('lasso partial pooling', 4): ('Lasso', 4),
    }
    rows_3d = []
    for (st_old, k_old), (st_new, k_new) in map_3d.items():
        sub = R3[(R3.strategy == st_old) & (R3.k == k_old)]
        for _, r in sub.iterrows():
            rows_3d.append(dict(subset='All 3 features (3D)', strategy=st_new, k=k_new,
                                subject=r.subject, bacc=r.bacc, ll=r.ll))
    df_3d = pd.DataFrame(rows_3d)
    abl = pd.concat([df_1d, df_2d, df_3d], ignore_index=True)
    abl.to_csv('results/feature_ablation.csv', index=False)

    print('\n=== Feature-Subset Ablation Summary (n = 76, win >= 4) ===')
    for sub_name in ['Stride time only (1D)', 'CV + Stance % only (2D)', 'All 3 features (3D)']:
        print(f'\n[{sub_name}]')
        for st, k in [('Pooled', 0), ('ST centering', 2), ('Ridge', 2), ('Lasso', 2),
                      ('ST centering', 4), ('Ridge', 4), ('Lasso', 4)]:
            g = abl[(abl.subset == sub_name) & (abl.strategy == st) & (abl.k == k)]
            m = g.bacc.mean(); ll = g.ll.mean(); nf = int((g.bacc <= 0.5).sum())
            lo, hi = boot_ci(g.bacc.values, B=3000)
            print(f'  {st:14s} k={k}: bacc {m:.3f} [{lo:.3f},{hi:.3f}] | ll {ll:.3f} | <=.5 {nf}/76')


if __name__ == '__main__':
    main()
