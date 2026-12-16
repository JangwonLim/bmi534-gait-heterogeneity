"""Independent Parkinson's disease cohort replication (RQ1 + RQ2) on PhysioNet gaitpdb."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import scipy.stats as ss
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

from common import FEATS, LABEL
from rq2_extended import (
    KS, TEST_FROM, LAMS_RIDGE, LAMS_LASSO, LAMS_ENET, ALPHAS_ENET, CS_PERSONAL,
    lr_fit, proba, person_ll, boot_ci,
    calibrate_ridge, calibrate_intercept_only, calibrate_enet_fista,
    fit_pooled_centered, fit_mixed_weights,
)

warnings.filterwarnings('ignore')


def load_gaitpdb(csv_path, group_filter='PD', min_win=3):
    df = pd.read_csv(csv_path)
    if group_filter is not None:
        df = df[df.group == group_filter].copy()
    c = df.groupby(['subject', 'task']).size().unstack('task', fill_value=0)
    keep = c[(c['ST'] >= min_win) & (c['DT'] >= min_win)].index
    df = df[df.subject.isin(keep)].sort_values(['subject', 'task', 'win']).reset_index(drop=True)
    return df


def fit_lmm_one(df, feat):
    m = smf.mixedlm(f'{feat} ~ dt', df, groups=df.subject, re_formula='~dt').fit(reml=True)
    b1 = float(m.fe_params['dt'])
    su0 = float(np.sqrt(max(float(m.cov_re.iloc[0, 0]), 1e-10)))
    su1 = float(np.sqrt(max(float(m.cov_re.iloc[1, 1]), 1e-10)))
    se = float(np.sqrt(float(m.scale)))
    return b1, su0, su1, se, (se ** 2) / (su1 ** 2)


def run_rq1(df, cohort_name, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    ids = df.subject.unique()
    by_s = {s: g for s, g in df.groupby('subject')}
    rows = []
    for f in FEATS:
        b1, su0, su1, se, ratio = fit_lmm_one(df, f)
        boots = []
        for _ in range(n_boot):
            pick = rng.choice(ids, len(ids))
            bd = pd.concat([by_s[s].assign(subject=f'{s}_{i}') for i, s in enumerate(pick)], ignore_index=True)
            try:
                boots.append(fit_lmm_one(bd, f))
            except Exception:
                pass
        boots = np.asarray(boots, float)
        rows.append(dict(
            cohort=cohort_name, n_subjects=len(ids), n_windows=len(df), feature=f, label=LABEL[f],
            b1=b1, b1_lo=float(np.percentile(boots[:, 0], 2.5)), b1_hi=float(np.percentile(boots[:, 0], 97.5)),
            sd_u0=su0, u0_lo=float(np.percentile(boots[:, 1], 2.5)), u0_hi=float(np.percentile(boots[:, 1], 97.5)),
            sd_u1=su1, u1_lo=float(np.percentile(boots[:, 2], 2.5)), u1_hi=float(np.percentile(boots[:, 2], 97.5)),
            sd_e=se, se_lo=float(np.percentile(boots[:, 3], 2.5)), se_hi=float(np.percentile(boots[:, 3], 97.5)),
            u0_over_b1=su0 / abs(b1), u1_over_b1=su1 / abs(b1),
            sigma2_tau2=ratio,
            ratio_lo=float(np.percentile(boots[:, 4], 2.5)), ratio_hi=float(np.percentile(boots[:, 4], 97.5)),
        ))
    return pd.DataFrame(rows)


def tune_and_fit_clf_st(Xtr, ytr, groups_tr, kind):
    """Select classifier hyperparameters via 5-fold GroupKFold."""
    if kind == 'linear LR':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    if kind == 'quadratic LR':
        return make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                             LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    if kind == 'k-NN (k=15)':
        return make_pipeline(StandardScaler(), KNeighborsClassifier(15)).fit(Xtr, ytr)

    n_splits = min(5, len(np.unique(groups_tr)))
    gkf = list(GroupKFold(n_splits).split(Xtr, ytr, groups=groups_tr))
    if kind == 'Linear SVM':
        grid = [{'C': c} for c in [0.01, 0.1, 1.0, 10.0]]
        mk_cv = lambda p: make_pipeline(StandardScaler(), SVC(kernel='linear', C=p['C'], probability=False, random_state=0))
        mk_final = lambda p: make_pipeline(StandardScaler(), SVC(kernel='linear', C=p['C'], probability=True, random_state=0))
    elif kind == 'RBF-SVM':
        grid = [{'C': c, 'gamma': g} for c in [0.1, 1.0, 10.0] for g in ['scale', 0.1, 1.0]]
        mk_cv = lambda p: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=p['C'], gamma=p['gamma'], probability=False, random_state=0))
        mk_final = lambda p: make_pipeline(StandardScaler(), SVC(kernel='rbf', C=p['C'], gamma=p['gamma'], probability=True, random_state=0))
    elif kind == 'Random Forest':
        grid = [{'max_depth': d, 'min_samples_leaf': l} for d in [3, 5, None] for l in [2, 8]]
        mk_cv = lambda p: RandomForestClassifier(n_estimators=100, max_depth=p['max_depth'],
                                                 min_samples_leaf=p['min_samples_leaf'], random_state=0, n_jobs=1)
        mk_final = mk_cv
    else:
        raise ValueError(kind)

    best_score, best_p = -1.0, grid[0]
    for p in grid:
        scores = []
        for itr, iva in gkf:
            clf = mk_cv(p).fit(Xtr[itr], ytr[itr])
            pred = clf.predict(Xtr[iva])
            for sg in np.unique(groups_tr[iva]):
                m = groups_tr[iva] == sg
                scores.append(balanced_accuracy_score(ytr[iva][m], pred[m]))
        ms = float(np.mean(scores))
        if ms > best_score:
            best_score, best_p = ms, p
    return mk_final(best_p).fit(Xtr, ytr)


def run_complexity_control(df, ok):
    """6-model complexity control on ST-centered (k=4) and Person z-scored (win >= 4)."""
    kinds = ['linear LR', 'quadratic LR', 'k-NN (k=15)', 'Linear SVM', 'RBF-SVM', 'Random Forest']
    rows = []

    mu_st4 = df[(df.task == 'ST') & (df.win < 4)].groupby('subject')[FEATS].mean()
    X_st4 = df[FEATS].values - mu_st4.loc[df.subject].values
    X_pz = df.groupby('subject')[FEATS].transform(lambda v: (v - v.mean()) / (v.std() + 1e-9)).values
    y_all = df['dt'].values
    s_all = df['subject'].values
    w_all = df['win'].values

    for rep_name, X_rep in [('ST-centered (k=4)', X_st4), ('Person z-scored', X_pz)]:
        for kind in kinds:
            for s in ok:
                tr_m = s_all != s
                te_m = (s_all == s) & (w_all >= TEST_FROM)
                clf = tune_and_fit_clf_st(X_rep[tr_m], y_all[tr_m], s_all[tr_m], kind)
                p = clf.predict_proba(X_rep[te_m])[:, 1]
                yt = y_all[te_m]
                rows.append(dict(
                    representation=rep_name, model=kind, subject=s,
                    bacc=balanced_accuracy_score(yt, p >= 0.5),
                    ll=person_ll(yt, p),
                ))
    return pd.DataFrame(rows)


def fit_mixed_weights_safe(tr):
    """Fit training-fold variance-informed Ridge weights with fallback on LMM boundary."""
    ratios = []
    for f in FEATS:
        try:
            m = smf.mixedlm(f'{f} ~ dt', tr, groups=tr.subject, re_formula='~dt').fit(reml=True)
            tau2 = max(float(m.cov_re.iloc[1, 1]), 1e-6 * float(m.scale))
            ratios.append(float(m.scale) / tau2)
        except Exception:
            g_st = tr[tr.task == 'ST'].groupby('subject')[f]
            g_dt = tr[tr.task == 'DT'].groupby('subject')[f]
            se2 = float(0.5 * (g_st.var().mean() + g_dt.var().mean()))
            resp = g_dt.mean() - g_st.mean()
            tau2 = max(float(resp.var(ddof=1)) - se2 * (1.0 / g_st.size().mean() + 1.0 / g_dt.size().mean()), 1e-4 * se2)
            ratios.append(se2 / tau2)
    ratios = np.asarray(ratios, float)
    geom = float(np.exp(np.mean(np.log(ratios))))
    return np.r_[1.0, ratios / geom], ratios


def run_rq2_calibration(df, ok, cohort_label='PD'):
    """Outer LOSO with inner 5-fold GroupKFold across calibration strategies."""
    by_s = {s: g.copy() for s, g in df.groupby('subject')}
    ok_set = set(ok)

    Xz_all = df.groupby('subject')[FEATS].transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))

    rows = []
    lasso_rows = []
    vw_rows = []

    for s in ok:
        tr = df[df.subject != s]
        g = by_s[s]
        te = g[g.win >= TEST_FROM]
        yt = te['dt'].values

        sc_raw = StandardScaler().fit(tr[FEATS].values)
        th_raw = lr_fit(sc_raw.transform(tr[FEATS].values), tr['dt'].values)
        p_raw = proba(th_raw, sc_raw.transform(te[FEATS].values))
        rows.append(dict(cohort=cohort_label, strategy='pooled', k=0, subject=s,
                         bacc=balanced_accuracy_score(yt, p_raw >= 0.5), ll=person_ll(yt, p_raw)))

        tr_z = Xz_all.loc[tr.index].values
        te_z = Xz_all.loc[te.index].values
        sc_z = StandardScaler().fit(tr_z)
        th_z = lr_fit(sc_z.transform(tr_z), tr['dt'].values)
        p_z = proba(th_z, sc_z.transform(te_z))
        rows.append(dict(cohort=cohort_label, strategy='person z-score (all windows)', k=0, subject=s,
                         bacc=balanced_accuracy_score(yt, p_z >= 0.5), ll=person_ll(yt, p_z)))

        scc, th0 = fit_pooled_centered(tr)
        w_vw, raw_ratios = fit_mixed_weights_safe(tr)
        vw_rows.append(dict(
            subject=s,
            ratio_stride=raw_ratios[0], ratio_logcv=raw_ratios[1], ratio_stance=raw_ratios[2],
            w_stride=w_vw[1], w_logcv=w_vw[2], w_stance=w_vw[3],
        ))

        tr_ok = sorted([u for u in tr.subject.unique() if u in ok_set])
        n_folds = min(5, len(tr_ok))
        tr_sub = tr[tr.subject.isin(tr_ok)].reset_index(drop=True)
        inner_splits = []
        for _, iva in GroupKFold(n_folds).split(tr_sub, groups=tr_sub.subject):
            va_subjs = sorted(tr_sub.iloc[iva].subject.unique().tolist())
            tr_in = tr[~tr.subject.isin(va_subjs)]
            scc_in, th0_in = fit_pooled_centered(tr_in)
            w_in, _ = fit_mixed_weights_safe(tr_in)
            inner_splits.append((scc_in, th0_in, w_in, va_subjs))

        for k in KS:
            cal = g[g.win < k]
            mu_s = cal[cal.task == 'ST'][FEATS].mean().values
            Xc = scc.transform(cal[FEATS].values - mu_s)
            Xt = scc.transform(te[FEATS].values - mu_s)
            yc = cal['dt'].values

            p_st = proba(th0, Xt)
            rows.append(dict(cohort=cohort_label, strategy='ST centering', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, p_st >= 0.5), ll=person_ll(yt, p_st)))

            inner_val_data = []
            for scc_in, th0_in, w_in, va_subjs in inner_splits:
                for vs in va_subjs:
                    vg = by_s[vs]
                    vc = vg[vg.win < k]
                    vt = vg[vg.win >= TEST_FROM]
                    vmu = vc[vc.task == 'ST'][FEATS].mean().values
                    vXc = scc_in.transform(vc[FEATS].values - vmu)
                    vXt = scc_in.transform(vt[FEATS].values - vmu)
                    inner_val_data.append((th0_in, w_in, vXc, vc['dt'].values, vXt, vt['dt'].values))

            best_lam_i, best_ll_i = LAMS_RIDGE[0], np.inf
            for lam in LAMS_RIDGE:
                mll = float(np.mean([person_ll(vyt, proba(calibrate_intercept_only(t0i, vXc, vyc, lam), vXt))
                                     for t0i, _, vXc, vyc, vXt, vyt in inner_val_data]))
                if mll < best_ll_i:
                    best_ll_i, best_lam_i = mll, lam
            th_i = calibrate_intercept_only(th0, Xc, yc, best_lam_i)
            p_i = proba(th_i, Xt)
            rows.append(dict(cohort=cohort_label, strategy='intercept-only', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, p_i >= 0.5), ll=person_ll(yt, p_i)))

            best_lam_r, best_ll_r = LAMS_RIDGE[0], np.inf
            for lam in LAMS_RIDGE:
                mll = float(np.mean([person_ll(vyt, proba(calibrate_ridge(t0i, vXc, vyc, lam), vXt))
                                     for t0i, _, vXc, vyc, vXt, vyt in inner_val_data]))
                if mll < best_ll_r:
                    best_ll_r, best_lam_r = mll, lam
            th_r = calibrate_ridge(th0, Xc, yc, best_lam_r)
            p_r = proba(th_r, Xt)
            rows.append(dict(cohort=cohort_label, strategy='ridge partial pooling', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, p_r >= 0.5), ll=person_ll(yt, p_r)))

            best_lam_vw, best_ll_vw = LAMS_RIDGE[0], np.inf
            for lam in LAMS_RIDGE:
                mll = float(np.mean([person_ll(vyt, proba(calibrate_ridge(t0i, vXc, vyc, lam, weights=wi), vXt))
                                     for t0i, wi, vXc, vyc, vXt, vyt in inner_val_data]))
                if mll < best_ll_vw:
                    best_ll_vw, best_lam_vw = mll, lam
            th_vw = calibrate_ridge(th0, Xc, yc, best_lam_vw, weights=w_vw)
            p_vw = proba(th_vw, Xt)
            rows.append(dict(cohort=cohort_label, strategy='variance-informed ridge', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, p_vw >= 0.5), ll=person_ll(yt, p_vw)))

            best_lam_l, best_ll_l = LAMS_LASSO[0], np.inf
            for lam in LAMS_LASSO:
                mll = float(np.mean([person_ll(vyt, proba(calibrate_enet_fista(t0i, vXc, vyc, lam1=lam, lam2=0.0), vXt))
                                     for t0i, _, vXc, vyc, vXt, vyt in inner_val_data]))
                if mll < best_ll_l:
                    best_ll_l, best_lam_l = mll, lam
            th_l = calibrate_enet_fista(th0, Xc, yc, lam1=best_lam_l, lam2=0.0)
            p_l = proba(th_l, Xt)
            rows.append(dict(cohort=cohort_label, strategy='lasso partial pooling', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, p_l >= 0.5), ll=person_ll(yt, p_l)))
            dl = th_l - th0
            lasso_rows.append(dict(
                cohort=cohort_label, k=k, subject=s, lam=best_lam_l,
                d_intercept=dl[0], d_stride=dl[1], d_logcv=dl[2], d_stance=dl[3],
            ))

            best_pair_e, best_ll_e = (LAMS_ENET[0], ALPHAS_ENET[0]), np.inf
            for alpha in ALPHAS_ENET:
                for lam in LAMS_ENET:
                    mll = float(np.mean([
                        person_ll(vyt, proba(calibrate_enet_fista(t0i, vXc, vyc, lam1=lam * alpha, lam2=lam * (1.0 - alpha)), vXt))
                        for t0i, _, vXc, vyc, vXt, vyt in inner_val_data
                    ]))
                    if mll < best_ll_e:
                        best_ll_e, best_pair_e = mll, (lam, alpha)
            lam_e, alpha_e = best_pair_e
            th_e = calibrate_enet_fista(th0, Xc, yc, lam1=lam_e * alpha_e, lam2=lam_e * (1.0 - alpha_e))
            p_e = proba(th_e, Xt)
            rows.append(dict(cohort=cohort_label, strategy='elastic net partial pooling', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, p_e >= 0.5), ll=person_ll(yt, p_e)))

            best_c, best_ll_p = CS_PERSONAL[0], np.inf
            for c_val in CS_PERSONAL:
                mll = float(np.mean([person_ll(vyt, proba(lr_fit(vXc, vyc, C=c_val), vXt))
                                     for _, _, vXc, vyc, vXt, vyt in inner_val_data]))
                if mll < best_ll_p:
                    best_ll_p, best_c = mll, c_val
            th_p = lr_fit(Xc, yc, C=best_c)
            p_p = proba(th_p, Xt)
            rows.append(dict(cohort=cohort_label, strategy='personal (pooled scaler, CV C)', k=k, subject=s,
                             bacc=balanced_accuracy_score(yt, p_p >= 0.5), ll=person_ll(yt, p_p)))

    return pd.DataFrame(rows), pd.DataFrame(lasso_rows), pd.DataFrame(vw_rows)


def main():
    os.makedirs('results', exist_ok=True)
    csv_path = 'data/gaitpdb_window_features.csv'

    df_pd = load_gaitpdb(csv_path, group_filter='PD', min_win=3)
    ok_pd = sorted([s for s in df_pd.subject.unique() if (df_pd[df_pd.subject == s].groupby('task').win.max() >= TEST_FROM).all()])
    df_co = load_gaitpdb(csv_path, group_filter='Control', min_win=3)

    print(f'gaitpdb PD: {df_pd.subject.nunique()} subjects ({len(df_pd)} windows), matched win>=4: {len(ok_pd)}')
    print(f'gaitpdb Control: {df_co.subject.nunique()} subjects ({len(df_co)} windows; omitted from standalone inference)')

    rq1_pd = run_rq1(df_pd, 'PD (gaitpdb)', n_boot=200, seed=42)
    rq1_pd.to_csv('results/gaitpdb_rq1.csv', index=False)

    sub_pd = df_pd.groupby(['subject', 'task'])[FEATS].mean().unstack('task')
    demo_pd = df_pd.groupby('subject')[['Age', 'HoehnYahr', 'UPDRS', 'UPDRSM', 'TUAG', 'Speed_01', 'Speed_10']].first()
    d_str_pd = sub_pd[('stride_mean', 'DT')] - sub_pd[('stride_mean', 'ST')]
    n_rev_pd = int((d_str_pd < 0).sum())

    print('Running 6-model complexity control on PD (n = 20)...')
    df_comp = run_complexity_control(df_pd, ok_pd)
    df_comp.to_csv('results/gaitpdb_rq2_complexity.csv', index=False)

    print('Running leak-free RQ2 calibration benchmark on PD (n = 20)...')
    df_cal_pd, df_las_pd, df_vw_pd = run_rq2_calibration(df_pd, ok_pd, cohort_label='PD')
    df_cal_pd.to_csv('results/gaitpdb_rq2_per_person.csv', index=False)
    df_las_pd.to_csv('results/gaitpdb_lasso_sparsity.csv', index=False)
    df_vw_pd.to_csv('results/gaitpdb_vw_weights.csv', index=False)

    lines = []
    lines.append("Parkinson's Disease Cohort Replication (PhysioNet gaitpdb, Yogev et al. 2005)")
    lines.append('=' * 96)
    lines.append(f'PD cohort (min_win >= 3): n = {df_pd.subject.nunique()} patients, {len(df_pd)} windows (matched win >= 4: n = {len(ok_pd)} patients)')
    lines.append(
        f'PD clinical profile: Age {demo_pd.Age.mean():.1f} +/- {demo_pd.Age.std():.1f} yr | '
        f'Hoehn & Yahr {demo_pd.HoehnYahr.mean():.2f} +/- {demo_pd.HoehnYahr.std():.2f} | '
        f'UPDRS total {demo_pd.UPDRS.mean():.1f} +/- {demo_pd.UPDRS.std():.1f} | '
        f'UPDRS motor {demo_pd.UPDRSM.mean():.1f} +/- {demo_pd.UPDRSM.std():.1f}'
    )
    lines.append(f'PD sign-reversed stride-time responders (Delta stride < 0): {n_rev_pd}/{len(d_str_pd)} ({100*n_rev_pd/len(d_str_pd):.1f}%)')
    lines.append('')
    lines.append('1. RQ1 Mixed-Model Heterogeneity Decomposition (PD n = 21)')
    for _, r in rq1_pd.iterrows():
        lines.append(
            f'  {r.label:16s} | b1 {r.b1:+.4f} [{r.b1_lo:+.3f},{r.b1_hi:+.3f}] | '
            f'SD u0 {r.sd_u0:.4f} ({r.u0_over_b1:.2f}x |b1|) | '
            f'SD u1 {r.sd_u1:.4f} ({r.u1_over_b1:.2f}x |b1|) | '
            f'SD e {r.sd_e:.4f} | sig2/tau2 = {r.sigma2_tau2:.3f} [{r.ratio_lo:.3f},{r.ratio_hi:.3f}]'
        )
    lines.append('')
    lines.append('2. RQ2 Part A: 6-Model Complexity Control in PD (n = 20, win >= 4)')
    for rep_name in ['ST-centered (k=4)', 'Person z-scored']:
        lines.append(f'  [{rep_name}]')
        for m in ['linear LR', 'quadratic LR', 'k-NN (k=15)', 'Linear SVM', 'RBF-SVM', 'Random Forest']:
            g = df_comp[(df_comp.representation == rep_name) & (df_comp.model == m)]
            lo, hi = boot_ci(g.bacc.values, B=3000)
            lines.append(
                f'    {m:15s} | mean {g.bacc.mean():.3f} [{lo:.3f},{hi:.3f}] | '
                f'median {g.bacc.median():.3f} | 10th {np.percentile(g.bacc, 10):.3f} | '
                f'<= chance {int((g.bacc <= 0.5).sum())}/{len(g)} | ll {g.ll.mean():.3f}'
            )
    lines.append('')
    lines.append('3. RQ2 Part B: Leak-Free Calibration Benchmark in PD (n = 20, win >= 4)')
    strat_order = [
        ('pooled', 0),
        ('person z-score (all windows)', 0),
        ('ST centering', 1), ('intercept-only', 1), ('ridge partial pooling', 1),
        ('variance-informed ridge', 1), ('lasso partial pooling', 1), ('elastic net partial pooling', 1),
        ('personal (pooled scaler, CV C)', 1),
        ('ST centering', 2), ('intercept-only', 2), ('ridge partial pooling', 2),
        ('variance-informed ridge', 2), ('lasso partial pooling', 2), ('elastic net partial pooling', 2),
        ('personal (pooled scaler, CV C)', 2),
        ('ST centering', 4), ('intercept-only', 4), ('ridge partial pooling', 4),
        ('variance-informed ridge', 4), ('lasso partial pooling', 4), ('elastic net partial pooling', 4),
        ('personal (pooled scaler, CV C)', 4),
    ]
    for st_name, k in strat_order:
        g = df_cal_pd[(df_cal_pd.strategy == st_name) & (df_cal_pd.k == k)]
        lo, hi = boot_ci(g.bacc.values, B=3000)
        llo, lhi = boot_ci(g.ll.values, B=3000)
        lines.append(
            f'  {st_name:32s} k={k} | bacc {g.bacc.mean():.3f} [{lo:.3f},{hi:.3f}] | '
            f'med {g.bacc.median():.3f} | 10th {np.percentile(g.bacc, 10):.3f} | '
            f'<=0.5 {int((g.bacc <= 0.5).sum()):2d}/{len(g)} | ll {g.ll.mean():.3f} [{llo:.3f},{lhi:.3f}]'
        )

    lines.append('')
    lines.append('4. Pairwise Differences at k = 4 in PD (n = 20)')
    st4 = df_cal_pd[(df_cal_pd.strategy == 'ST centering') & (df_cal_pd.k == 4)].set_index('subject')
    for st_name in ['intercept-only', 'ridge partial pooling', 'variance-informed ridge',
                    'lasso partial pooling', 'elastic net partial pooling', 'personal (pooled scaler, CV C)']:
        gg = df_cal_pd[(df_cal_pd.strategy == st_name) & (df_cal_pd.k == 4)].set_index('subject')
        db = (gg.bacc - st4.bacc).values
        dl = (gg.ll - st4.ll).values
        blo, bhi = boot_ci(db, B=3000)
        llo, lhi = boot_ci(dl, B=3000)
        lines.append(
            f'  {st_name:32s} - ST centering | bacc {db.mean():+.3f} [{blo:+.3f},{bhi:+.3f}] | '
            f'll {dl.mean():+.3f} [{llo:+.3f},{lhi:+.3f}]'
        )

    lines.append('')
    lines.append('5. Lasso Sparsity in PD (k = 4, n = 20)')
    lk4 = df_las_pd[df_las_pd.k == 4]
    lines.append(f'  Median chosen lambda: {lk4.lam.median():.4f}')
    for col, lab in [('d_intercept', 'Intercept'), ('d_stride', 'Stride time'),
                     ('d_logcv', 'Stride CV (log)'), ('d_stance', 'Stance %')]:
        nz = int((lk4[col].abs() > 1e-6).sum())
        lines.append(f'  {lab:16s}: nonzero {nz:2d}/{len(lk4)} ({100*nz/len(lk4):5.1f}%) | mean |delta| = {lk4[col].abs().mean():.3f}')

    lines.append('')
    lines.append('6. Variance-Informed Ridge Weights in PD (median across 20 outer training folds)')
    lines.append(
        f'  Raw sigma^2/tau^2: stride={df_vw_pd.ratio_stride.median():.3f}, '
        f'log_cv={df_vw_pd.ratio_logcv.median():.3f}, stance={df_vw_pd.ratio_stance.median():.3f}'
    )
    lines.append(
        f'  Normalized w_j:    stride={df_vw_pd.w_stride.median():.3f}, '
        f'log_cv={df_vw_pd.w_logcv.median():.3f}, stance={df_vw_pd.w_stance.median():.3f} (intercept=1.000)'
    )

    out_txt = '\n'.join(lines) + '\n'
    with open('results/gaitpdb_output.txt', 'w') as fh:
        fh.write(out_txt)
    print('\n' + out_txt)


if __name__ == '__main__':
    main()
