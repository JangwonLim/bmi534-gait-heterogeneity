"""Importance-weighted prevalence evaluation (50%, 25%, 10% DT) on held-out windows."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common import load, first_visit, FEATS
from rq2_extended import (
    TEST_FROM, LAMS_RIDGE, LAMS_LASSO, CS_PERSONAL,
    lr_fit, proba, person_ll, boot_ci,
    calibrate_ridge, calibrate_enet_fista,
    fit_pooled_centered,
)
from gaitpdb_validation import load_gaitpdb, fit_mixed_weights_safe

warnings.filterwarnings('ignore')

PREVALENCES = [0.50, 0.25, 0.10]
K_CAL = 4


def weighted_zscore(X, y, p_dt):
    """Exact unlabeled person z-score when a subject's test stream has DT prevalence p_dt
    and ST prevalence (1 - p_dt): computes exact prevalence-weighted mean and SD without using
    labels to separate classes (simulating a continuous unlabeled daily-life window stream).
    """
    n_st = int((y == 0).sum())
    n_dt = int((y == 1).sum())
    w = np.where(y == 1, p_dt / n_dt, (1.0 - p_dt) / n_st)
    w = w / w.sum()
    mu = np.sum(X * w[:, None], axis=0)
    var = np.sum(((X - mu) ** 2) * w[:, None], axis=0)
    sd = np.sqrt(var) + 1e-9
    return (X - mu) / sd


def eval_window_metrics(y, p, p_dt):
    """Exact prevalence-weighted metrics for one subject's held-out windows at test-time DT prevalence p_dt."""
    n_st = int((y == 0).sum())
    n_dt = int((y == 1).sum())
    w = np.where(y == 1, p_dt / n_dt, (1.0 - p_dt) / n_st)
    pred = (p >= 0.5).astype(int)
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)

    bacc = float(balanced_accuracy_score(y, pred))
    ll = float(log_loss(y, p_clip, sample_weight=w, labels=[0, 1]))
    pr_auc = float(average_precision_score(y, p_clip, sample_weight=w))
    f1 = float(f1_score(y, pred, sample_weight=w, zero_division=0))
    st_spec = float((pred[y == 0] == 0).mean())
    dt_sens = float((pred[y == 1] == 1).mean())
    return bacc, pr_auc, f1, ll, st_spec, dt_sens, w


def run_cohort_prevalence(df, ok, cohort_name):
    """Outer LOSO with inner 5-fold GroupKFold evaluated at p_DT = 0.50, 0.25, 0.10."""
    by_s = {s: g.copy() for s, g in df.groupby('subject')}
    ok_set = set(ok)

    Xz_tr_all = df.groupby('subject')[FEATS].transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))

    subj_rows = []
    win_rows = []

    for s in ok:
        tr = df[df.subject != s]
        g = by_s[s]
        cal = g[g.win < K_CAL]
        te = g[g.win >= TEST_FROM]
        X_te_raw = te[FEATS].values
        yt = te['dt'].values

        sc_raw = StandardScaler().fit(tr[FEATS].values)
        th_raw = lr_fit(sc_raw.transform(tr[FEATS].values), tr['dt'].values)
        p_raw = proba(th_raw, sc_raw.transform(X_te_raw))

        tr_z = Xz_tr_all.loc[tr.index].values
        sc_z = StandardScaler().fit(tr_z)
        th_z = lr_fit(sc_z.transform(tr_z), tr['dt'].values)

        scc, th0 = fit_pooled_centered(tr)
        w_vw, _ = fit_mixed_weights_safe(tr)

        mu_s = cal[cal.task == 'ST'][FEATS].mean().values
        Xc = scc.transform(cal[FEATS].values - mu_s)
        Xt = scc.transform(X_te_raw - mu_s)
        yc = cal['dt'].values

        tr_ok = sorted([u for u in tr.subject.unique() if u in ok_set])
        n_folds = min(5, len(tr_ok))
        tr_sub = tr[tr.subject.isin(tr_ok)].reset_index(drop=True)
        inner_val_data = []
        for _, iva in GroupKFold(n_folds).split(tr_sub, groups=tr_sub.subject):
            va_subjs = sorted(tr_sub.iloc[iva].subject.unique().tolist())
            tr_in = tr[~tr.subject.isin(va_subjs)]
            scc_in, th0_in = fit_pooled_centered(tr_in)
            w_in, _ = fit_mixed_weights_safe(tr_in)
            for vs in va_subjs:
                vg = by_s[vs]
                vc = vg[vg.win < K_CAL]
                vt = vg[vg.win >= TEST_FROM]
                vmu = vc[vc.task == 'ST'][FEATS].mean().values
                vXc = scc_in.transform(vc[FEATS].values - vmu)
                vXt = scc_in.transform(vt[FEATS].values - vmu)
                inner_val_data.append((th0_in, w_in, vXc, vc['dt'].values, vXt, vt['dt'].values))

        best_lam_r, best_ll_r = LAMS_RIDGE[0], np.inf
        for lam in LAMS_RIDGE:
            mll = float(np.mean([person_ll(vyt, proba(calibrate_ridge(t0i, vXc, vyc, lam), vXt))
                                 for t0i, _, vXc, vyc, vXt, vyt in inner_val_data]))
            if mll < best_ll_r:
                best_ll_r, best_lam_r = mll, lam

        best_lam_vw, best_ll_vw = LAMS_RIDGE[0], np.inf
        for lam in LAMS_RIDGE:
            mll = float(np.mean([person_ll(vyt, proba(calibrate_ridge(t0i, vXc, vyc, lam, weights=wi), vXt))
                                 for t0i, wi, vXc, vyc, vXt, vyt in inner_val_data]))
            if mll < best_ll_vw:
                best_ll_vw, best_lam_vw = mll, lam

        best_lam_l, best_ll_l = LAMS_LASSO[0], np.inf
        for lam in LAMS_LASSO:
            mll = float(np.mean([person_ll(vyt, proba(calibrate_enet_fista(t0i, vXc, vyc, lam1=lam, lam2=0.0), vXt))
                                 for t0i, _, vXc, vyc, vXt, vyt in inner_val_data]))
            if mll < best_ll_l:
                best_ll_l, best_lam_l = mll, lam

        best_c, best_ll_p = CS_PERSONAL[0], np.inf
        for c_val in CS_PERSONAL:
            mll = float(np.mean([person_ll(vyt, proba(lr_fit(vXc, vyc, C=c_val), vXt))
                                 for _, _, vXc, vyc, vXt, vyt in inner_val_data]))
            if mll < best_ll_p:
                best_ll_p, best_c = mll, c_val

        prob_fixed = {
            'Pooled': p_raw,
            'ST centering': proba(th0, Xt),
            'Ridge': proba(calibrate_ridge(th0, Xc, yc, best_lam_r), Xt),
            'Var-informed Ridge': proba(calibrate_ridge(th0, Xc, yc, best_lam_vw, weights=w_vw), Xt),
            'Lasso': proba(calibrate_enet_fista(th0, Xc, yc, lam1=best_lam_l, lam2=0.0), Xt),
            'Personal': proba(lr_fit(Xc, yc, C=best_c), Xt),
        }

        for p_dt in PREVALENCES:
            X_te_z = weighted_zscore(X_te_raw, yt, p_dt)
            p_z = proba(th_z, sc_z.transform(X_te_z))

            all_probs = {'Person z-score': p_z, **prob_fixed}
            for st_name, pr in all_probs.items():
                bacc, pr_auc, f1, ll, spec, sens, w = eval_window_metrics(yt, pr, p_dt)
                subj_rows.append(dict(
                    cohort=cohort_name, p_dt=p_dt, strategy=st_name, subject=s,
                    bacc=bacc, pr_auc=pr_auc, f1=f1, ll=ll, st_spec=spec, dt_sens=sens,
                ))
                for yi, pi, wi in zip(yt, pr, w):
                    win_rows.append(dict(
                        cohort=cohort_name, p_dt=p_dt, strategy=st_name, subject=s,
                        y=int(yi), p=float(pi), w=float(wi),
                    ))

    return pd.DataFrame(subj_rows), pd.DataFrame(win_rows)


def cohort_prauc_boot(df_win, cohort_name, p_dt, strategy, B=2000, seed=0):
    """Exact prevalence-weighted cohort PR-AUC with subject-cluster bootstrap 95% CI."""
    sub = df_win[(df_win.cohort == cohort_name) & (df_win.p_dt == p_dt) & (df_win.strategy == strategy)]
    pt = float(average_precision_score(sub.y.values, sub.p.values, sample_weight=sub.w.values))
    by_s = {s: (g.y.values, g.p.values, g.w.values) for s, g in sub.groupby('subject')}
    ids = list(by_s.keys())
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        pick = rng.choice(ids, len(ids))
        ys = np.concatenate([by_s[s][0] for s in pick])
        ps = np.concatenate([by_s[s][1] for s in pick])
        ws = np.concatenate([by_s[s][2] for s in pick])
        boots.append(float(average_precision_score(ys, ps, sample_weight=ws)))
    return pt, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    os.makedirs('results', exist_ok=True)

    d_tc_all = load('data/window_features.csv', 'data/TCPCHA_Subjects.csv')
    d_tc = first_visit(d_tc_all).sort_values(['subject', 'task', 'win']).reset_index(drop=True)
    ok_tc = sorted([s for s in d_tc.subject.unique() if (d_tc[d_tc.subject == s].groupby('task').win.max() >= TEST_FROM).all()])
    print(f'Running real-data prevalence eval on Tai Chi (n = {len(ok_tc)})...')
    subj_tc, win_tc = run_cohort_prevalence(d_tc, ok_tc, 'Tai Chi (n=76)')

    d_pd = load_gaitpdb('data/gaitpdb_window_features.csv', group_filter='PD', min_win=3)
    ok_pd = sorted([s for s in d_pd.subject.unique() if (d_pd[d_pd.subject == s].groupby('task').win.max() >= TEST_FROM).all()])
    print(f'Running real-data prevalence eval on gaitpdb PD (n = {len(ok_pd)})...')
    subj_pd, win_pd = run_cohort_prevalence(d_pd, ok_pd, 'PD gaitpdb (n=20)')

    df_subj = pd.concat([subj_tc, subj_pd], ignore_index=True)
    df_win = pd.concat([win_tc, win_pd], ignore_index=True)
    df_subj.to_csv('results/prevalence_real_per_person.csv', index=False)

    sum_rows = []
    strat_order = ['Pooled', 'Person z-score', 'ST centering', 'Ridge', 'Var-informed Ridge', 'Lasso', 'Personal']
    for cohort_name in ['Tai Chi (n=76)', 'PD gaitpdb (n=20)']:
        for p_dt in PREVALENCES:
            for st_name in strat_order:
                g = df_subj[(df_subj.cohort == cohort_name) & (df_subj.p_dt == p_dt) & (df_subj.strategy == st_name)]
                blo, bhi = boot_ci(g.bacc.values, B=3000)
                f1lo, f1hi = boot_ci(g.f1.values, B=3000)
                llo, lhi = boot_ci(g.ll.values, B=3000)
                c_pr, c_pr_lo, c_pr_hi = cohort_prauc_boot(df_win, cohort_name, p_dt, st_name, B=2000)
                sum_rows.append(dict(
                    cohort=cohort_name, p_dt=p_dt, strategy=st_name, n_subjects=len(g),
                    bacc_mean=float(g.bacc.mean()), bacc_lo=blo, bacc_hi=bhi,
                    n_fail=int((g.bacc <= 0.5).sum()),
                    st_spec=float(g.st_spec.mean()), dt_sens=float(g.dt_sens.mean()),
                    person_prauc=float(g.pr_auc.mean()),
                    cohort_prauc=c_pr, cohort_prauc_lo=c_pr_lo, cohort_prauc_hi=c_pr_hi,
                    f1_mean=float(g.f1.mean()), f1_lo=f1lo, f1_hi=f1hi,
                    ll_mean=float(g.ll.mean()), ll_lo=llo, ll_hi=lhi,
                ))
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv('results/prevalence_real_summary.csv', index=False)

    lines = []
    lines.append('Importance-Weighted Prevalence Evaluation (50%, 25%, 10% DT, win >= 4, k = 4)')
    lines.append('=' * 100)
    for cohort_name in ['Tai Chi (n=76)', 'PD gaitpdb (n=20)']:
        lines.append(f'\n=== {cohort_name} ===')
        for p_dt in PREVALENCES:
            lines.append(f'  --- Test-time DT prevalence = {int(round(100*p_dt))}% (ST = {int(round(100*(1-p_dt)))}%) ---')
            sub = df_sum[(df_sum.cohort == cohort_name) & (df_sum.p_dt == p_dt)]
            for _, r in sub.iterrows():
                lines.append(
                    f'    {r.strategy:20s} | bacc {r.bacc_mean:.3f} [{r.bacc_lo:.3f},{r.bacc_hi:.3f}] (<=0.5: {int(r.n_fail):2d}/{int(r.n_subjects)}) | '
                    f'ST-spec {r.st_spec:.3f} DT-sens {r.dt_sens:.3f} | '
                    f'PR-AUC {r.cohort_prauc:.3f} [{r.cohort_prauc_lo:.3f},{r.cohort_prauc_hi:.3f}] (pers {r.person_prauc:.3f}) | '
                    f'F1 {r.f1_mean:.3f} | LL {r.ll_mean:.3f}'
                )

    out_txt = '\n'.join(lines) + '\n'
    assert ';' not in out_txt, 'Semicolon detected in prevalence_real_output.txt'
    with open('results/prevalence_real_output.txt', 'w') as fh:
        fh.write(out_txt)
    print('\n' + out_txt)


if __name__ == '__main__':
    main()
