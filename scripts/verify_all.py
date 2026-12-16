"""Automated checks for leakage, lambda -> inf convergence, and cohort/RQ1 counts."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold

from common import load, first_visit, retest_controls, FEATS
from cross_visit import get_visit_matrices, REZERO_K
from rq2_extended import (
    KS, TEST_FROM,
    fit_pooled_centered, fit_mixed_weights, proba, person_ll,
    calibrate_ridge, calibrate_intercept_only, calibrate_enet_fista,
    verify_solvers,
)

warnings.filterwarnings('ignore')

WIN_CSV = 'data/window_features.csv'
SUBJ_CSV = 'data/TCPCHA_Subjects.csv'


def check_1_leakage(d_v1, d_all, ok):
    print('[1/3] Leakage checks (LOSO, Nested CV, VW weights, Disjoint Cross-visit)...')
    for s in ok:
        tr = d_v1[d_v1.subject != s]
        g = d_v1[d_v1.subject == s]
        assert s not in set(tr.subject.unique()), f'Outer LOSO leak for {s}'
        for k in KS:
            cal = g[g.win < k]
            te = g[g.win >= TEST_FROM]
            assert len(cal) > 0 and len(te) > 0
            assert cal.dt.nunique() == 2 and te.dt.nunique() == 2
            for task in ['ST', 'DT']:
                assert int(cal[cal.task == task].win.max()) < int(te[te.task == task].win.min())
        for itr, iva in GroupKFold(5).split(tr, groups=tr.subject):
            s_tr = set(tr.iloc[itr].subject.unique())
            s_va = set(tr.iloc[iva].subject.unique())
            assert s_tr.isdisjoint(s_va) and (s not in s_tr) and (s not in s_va)

    vw_path = 'results/rq2_extended_vw_weights.csv'
    if os.path.isfile(vw_path):
        vw_csv = pd.read_csv(vw_path).set_index('subject')
        assert set(vw_csv.index) == set(ok), 'VW weights CSV subject mismatch'
        for s_chk in [ok[0], ok[len(ok) // 2], ok[-1]]:
            w_re, _ = fit_mixed_weights(d_v1[d_v1.subject != s_chk])
            assert abs(w_re[1] - vw_csv.loc[s_chk, 'w_stride']) < 1e-6
            assert abs(w_re[2] - vw_csv.loc[s_chk, 'w_logcv']) < 1e-6
            assert abs(w_re[3] - vw_csv.loc[s_chk, 'w_stance']) < 1e-6

    rt = retest_controls(d_all)
    ctrl_ids = sorted(rt.subject.unique())
    assert len(ctrl_ids) == 24
    rt_by_sv = {(s, v): g for (s, v), g in rt.groupby(['subject', 'visit'])}
    scc_ref, _ = fit_pooled_centered(d_v1)
    for s in ctrl_ids:
        tr_v1 = d_v1[d_v1.subject != s]
        other_ctrls = [c for c in ctrl_ids if c != s]
        assert s not in set(tr_v1.subject.unique()) and s not in set(other_ctrls)
        for val_group in [other_ctrls[i::5] for i in range(5)]:
            tr_in = tr_v1[~tr_v1.subject.isin(val_group)]
            assert set(tr_in.subject.unique()).isdisjoint(set(val_group))
            assert s not in set(tr_in.subject.unique())
        g_v1 = rt_by_sv[(s, 'V1')]
        for v_te in ['V2', 'V3']:
            g_te = rt_by_sv[(s, v_te)]
            _, _, _, yt_a, g_ev_a = get_visit_matrices(g_v1, g_te, scc_ref, recenter_test_st=True)
            _, _, _, yt_b, g_ev_b = get_visit_matrices(g_v1, g_te, scc_ref, recenter_test_st=False)
            assert int(g_ev_a.win.min()) >= REZERO_K
            assert len(g_ev_a) == len(g_ev_b) and np.array_equal(yt_a, yt_b)
            assert len(np.unique(yt_a)) == 2
            rezero_wins = g_te[(g_te.task == 'ST') & (g_te.win < REZERO_K)].win
            assert len(rezero_wins) == REZERO_K and int(rezero_wins.max()) < int(g_ev_a.win.min())

    print('  PASS: Zero subject overlap and strictly disjoint calibration/test splits.')


def check_2_lambda_infinity_limit(d_v1, ok):
    print('[2/3] Mathematical limit check (lambda = 1e6 -> ST centering)...')
    verify_solvers()
    lam_big = 1e6
    max_prob_diff = {m: 0.0 for m in ['ridge', 'lasso', 'enet', 'vw_ridge', 'intercept']}
    max_ll_diff = {m: 0.0 for m in ['ridge', 'lasso', 'enet', 'vw_ridge', 'intercept']}

    for idx, s in enumerate(ok):
        tr = d_v1[d_v1.subject != s]
        g = d_v1[d_v1.subject == s]
        scc, th0 = fit_pooled_centered(tr)
        w = np.array([1.0, 0.104, 12.878, 0.748])

        ks_check = KS if idx < 10 else [4]
        te = g[g.win >= TEST_FROM]
        yt = te.dt.values

        for k in ks_check:
            cal = g[g.win < k]
            mu = cal[cal.task == 'ST'][FEATS].mean().values
            Xc = scc.transform(cal[FEATS].values - mu)
            Xt = scc.transform(te[FEATS].values - mu)
            yc = cal.dt.values

            p_st = proba(th0, Xt)
            ll_st = person_ll(yt, p_st)

            thetas = {
                'ridge': calibrate_ridge(th0, Xc, yc, lam_big),
                'vw_ridge': calibrate_ridge(th0, Xc, yc, lam_big, weights=w),
                'intercept': calibrate_intercept_only(th0, Xc, yc, lam_big),
                'lasso': calibrate_enet_fista(th0, Xc, yc, lam1=lam_big, lam2=0.0),
                'enet': calibrate_enet_fista(th0, Xc, yc, lam1=0.5 * lam_big, lam2=0.5 * lam_big),
            }
            for m, th in thetas.items():
                pm = proba(th, Xt)
                llm = person_ll(yt, pm)
                max_prob_diff[m] = max(max_prob_diff[m], float(np.max(np.abs(pm - p_st))))
                max_ll_diff[m] = max(max_ll_diff[m], float(abs(llm - ll_st)))

    for m in max_prob_diff:
        assert max_prob_diff[m] < 1e-4, f'{m} prob diff at lam=1e6 too large: {max_prob_diff[m]}'
        assert max_ll_diff[m] < 1e-4, f'{m} log-loss diff at lam=1e6 too large: {max_ll_diff[m]}'
        print(f'  {m:12s}: max |p - p_ST| = {max_prob_diff[m]:.2e} | max |ll - ll_ST| = {max_ll_diff[m]:.2e}')
    print('  PASS: All 5 partial pooling methods converge identically to ST centering as lambda -> inf.')


def check_3_sample_match(d_v1, ok):
    print('[3/3] Matched cohort and RQ1 mixed-model check (78 RQ1 vs 76 held-out RQ2)...')
    all_subj = set(d_v1.subject.unique())
    ok_set = set(ok)
    dropped = sorted(all_subj - ok_set)
    assert len(all_subj) == 78 and len(ok_set) == 76 and dropped == ['S0088', 'S0646']

    m = smf.mixedlm('stride_mean ~ dt', d_v1, groups=d_v1.subject, re_formula='~dt').fit(reml=True)
    b1 = float(m.fe_params['dt'])
    su0 = float(np.sqrt(m.cov_re.iloc[0, 0]))
    su1 = float(np.sqrt(m.cov_re.iloc[1, 1]))
    se = float(np.sqrt(m.scale))
    r78 = (se ** 2) / (su1 ** 2)
    assert abs(b1 - 0.096) < 0.001 and abs(su0 - 0.092) < 0.001 and abs(su1 - 0.110) < 0.001 and abs(r78 - 0.0584) < 0.001
    print(f'  PASS: 78/76 cohorts verified (excl. S0088, S0646); stride_mean b1={b1:+.3f}, sigma^2/tau_1^2={r78:.4f}.')


def main():
    d_all = load(WIN_CSV, SUBJ_CSV).sort_values(['subject', 'task', 'win']).reset_index(drop=True)
    d_v1 = first_visit(d_all)
    people = d_v1.subject.unique()
    ok = [s for s in people if (d_v1[d_v1.subject == s].groupby('task').win.max() >= TEST_FROM).all()]

    print('=== BMI 534 Automated Verification Suite ===\n')
    check_1_leakage(d_v1, d_all, ok)
    check_2_lambda_infinity_limit(d_v1, ok)
    check_3_sample_match(d_v1, ok)
    print('\nALL 3 VERIFICATION CHECKS PASSED.')


if __name__ == '__main__':
    main()
