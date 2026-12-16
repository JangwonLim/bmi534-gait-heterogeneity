"""Six-month cross-visit generalization (V1 -> V2, V3) for the 24 three-visit controls."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from common import load, first_visit, retest_controls, FEATS, LABEL
from rq2_extended import (
    center_st, lr_fit, proba, person_ll, summ, boot_ci,
    calibrate_ridge, calibrate_intercept_only, calibrate_enet_fista,
    fit_pooled_centered, fit_mixed_weights,
    LAMS_RIDGE, LAMS_LASSO, LAMS_ENET, ALPHAS_ENET,
)

warnings.filterwarnings('ignore')


REZERO_K = 2


def get_visit_matrices(g_cal, g_te, sc, recenter_test_st=True):
    """Prepare ST-centered, pooled-scaled matrices for calibration (V1) and strictly disjoint test (V2/V3 win >= 2)."""
    mu_cal = g_cal[g_cal.task == 'ST'][FEATS].mean().values
    g_te_eval = g_te[g_te.win >= REZERO_K]
    if recenter_test_st:
        g_te_rezero = g_te[(g_te.task == 'ST') & (g_te.win < REZERO_K)]
        assert int(g_te_rezero.win.max()) < int(g_te_eval.win.min()), 'In-sample ST re-zeroing leak!'
        mu_te = g_te_rezero[FEATS].mean().values
    else:
        mu_te = mu_cal
    Xc = sc.transform(g_cal[FEATS].values - mu_cal)
    Xt = sc.transform(g_te_eval[FEATS].values - mu_te)
    return Xc, g_cal.dt.values, Xt, g_te_eval.dt.values, g_te_eval


def run_protocol(d_v1, rt, ctrl_ids, recenter_test_st, protocol_name):
    print(f'\n======================================================================')
    print(f'Protocol: {protocol_name} (recenter_test_st={recenter_test_st})')
    print(f'======================================================================')

    rows = []
    lasso_rows = []
    chosen_lams = {m: [] for m in ['intercept', 'ridge', 'vw_ridge', 'lasso', 'enet']}

    rt_by_sv = {(s, v): g for (s, v), g in rt.groupby(['subject', 'visit'])}

    for s in ctrl_ids:
        tr_v1 = d_v1[d_v1.subject != s]
        other_ctrls = [c for c in ctrl_ids if c != s]

        sc_raw = StandardScaler().fit(tr_v1[FEATS].values)
        th_raw = lr_fit(sc_raw.transform(tr_v1[FEATS].values), tr_v1.dt.values)

        scc, th0 = fit_pooled_centered(tr_v1)
        w_outer, _ = fit_mixed_weights(tr_v1)

        loss_int = np.zeros(len(LAMS_RIDGE))
        loss_ridge = np.zeros(len(LAMS_RIDGE))
        loss_vw = np.zeros(len(LAMS_RIDGE))
        loss_lasso = np.zeros(len(LAMS_LASSO))
        loss_enet = np.zeros((len(ALPHAS_ENET), len(LAMS_ENET)))
        n_val = 0

        perm_c = list(other_ctrls)
        fold_bins = [perm_c[i::5] for i in range(5)]

        for val_group in fold_bins:
            tr_in = tr_v1[~tr_v1.subject.isin(val_group)]
            sc_i, th0_i = fit_pooled_centered(tr_in)
            w_i, _ = fit_mixed_weights(tr_in)

            for c in val_group:
                g_v1 = rt_by_sv[(c, 'V1')]
                for v_te in ['V2', 'V3']:
                    g_te = rt_by_sv[(c, v_te)]
                    Xcv, ycv, Xtv, ytv, _ = get_visit_matrices(g_v1, g_te, sc_i, recenter_test_st)

                    for j, lam in enumerate(LAMS_RIDGE):
                        loss_int[j] += person_ll(ytv, proba(calibrate_intercept_only(th0_i, Xcv, ycv, lam), Xtv))
                        loss_ridge[j] += person_ll(ytv, proba(calibrate_ridge(th0_i, Xcv, ycv, lam), Xtv))
                        loss_vw[j] += person_ll(ytv, proba(calibrate_ridge(th0_i, Xcv, ycv, lam, weights=w_i), Xtv))

                    d_warm = np.zeros_like(th0_i)
                    for j in range(len(LAMS_LASSO) - 1, -1, -1):
                        th_j = calibrate_enet_fista(th0_i, Xcv, ycv, lam1=LAMS_LASSO[j], lam2=0.0, init=d_warm)
                        d_warm = th_j - th0_i
                        loss_lasso[j] += person_ll(ytv, proba(th_j, Xtv))

                    for ai, alpha in enumerate(ALPHAS_ENET):
                        d_warm = np.zeros_like(th0_i)
                        for j in range(len(LAMS_ENET) - 1, -1, -1):
                            lam = LAMS_ENET[j]
                            th_j = calibrate_enet_fista(th0_i, Xcv, ycv,
                                                        lam1=lam * alpha, lam2=lam * (1.0 - alpha), init=d_warm)
                            d_warm = th_j - th0_i
                            loss_enet[ai, j] += person_ll(ytv, proba(th_j, Xtv))

                    n_val += 1

        lam_int = float(LAMS_RIDGE[np.argmin(loss_int)])
        lam_ridge = float(LAMS_RIDGE[np.argmin(loss_ridge)])
        lam_vw = float(LAMS_RIDGE[np.argmin(loss_vw)])
        lam_lasso = float(LAMS_LASSO[np.argmin(loss_lasso)])
        ai_b, ji_b = np.unravel_index(np.argmin(loss_enet), loss_enet.shape)
        alpha_enet, lam_enet = float(ALPHAS_ENET[ai_b]), float(LAMS_ENET[ji_b])

        chosen_lams['intercept'].append(lam_int)
        chosen_lams['ridge'].append(lam_ridge)
        chosen_lams['vw_ridge'].append(lam_vw)
        chosen_lams['lasso'].append(lam_lasso)
        chosen_lams['enet'].append((lam_enet, alpha_enet))

        g_v1 = rt_by_sv[(s, 'V1')]
        mu_v1 = g_v1[g_v1.task == 'ST'][FEATS].mean().values
        Xc = scc.transform(g_v1[FEATS].values - mu_v1)
        yc = g_v1.dt.values

        th_int = calibrate_intercept_only(th0, Xc, yc, lam_int)
        th_ridge = calibrate_ridge(th0, Xc, yc, lam_ridge)
        th_vw = calibrate_ridge(th0, Xc, yc, lam_vw, weights=w_outer)
        th_lasso = calibrate_enet_fista(th0, Xc, yc, lam1=lam_lasso, lam2=0.0)
        th_enet = calibrate_enet_fista(th0, Xc, yc, lam1=lam_enet * alpha_enet, lam2=lam_enet * (1.0 - alpha_enet))
        th_pers_ps = lr_fit(Xc, yc, C=1.0)

        sc_loc = StandardScaler().fit(g_v1[FEATS].values)
        th_pers_loc = lr_fit(sc_loc.transform(g_v1[FEATS].values), yc, C=1.0)

        dl = th_lasso - th0
        lasso_rows.append(dict(
            protocol=protocol_name, subject=s, lam=lam_lasso,
            delta_intercept=float(dl[0]), delta_stride_mean=float(dl[1]),
            delta_log_stride_cv=float(dl[2]), delta_stance_pct=float(dl[3]),
            nz_intercept=int(abs(dl[0]) > 1e-6), nz_stride_mean=int(abs(dl[1]) > 1e-6),
            nz_log_stride_cv=int(abs(dl[2]) > 1e-6), nz_stance_pct=int(abs(dl[3]) > 1e-6),
        ))

        for v_te in ['V2', 'V3']:
            g_te = rt_by_sv[(s, v_te)]
            _, _, Xt, yt, g_te_eval = get_visit_matrices(g_v1, g_te, scc, recenter_test_st)

            preds_map = [
                ('pooled (raw)', proba(th_raw, sc_raw.transform(g_te_eval[FEATS].values))),
                ('ST centering', proba(th0, Xt)),
                ('intercept-only (V1)', proba(th_int, Xt)),
                ('ridge partial pooling (V1)', proba(th_ridge, Xt)),
                ('lasso partial pooling (V1)', proba(th_lasso, Xt)),
                ('elastic net partial pooling (V1)', proba(th_enet, Xt)),
                ('variance-informed ridge (V1)', proba(th_vw, Xt)),
                ('personal (V1, pooled scaler)', proba(th_pers_ps, Xt)),
                ('personal (V1, local scaler)', proba(th_pers_loc, sc_loc.transform(g_te_eval[FEATS].values))),
            ]
            for st_name, pr in preds_map:
                rows.append(dict(
                    protocol=protocol_name, subject=s, visit=v_te, strategy=st_name,
                    bacc=balanced_accuracy_score(yt, pr > 0.5),
                    ll=person_ll(yt, pr),
                ))

    R = pd.DataFrame(rows)
    L = pd.DataFrame(lasso_rows)

    print(f'Median chosen lambdas: ridge={np.median(chosen_lams["ridge"]):.4g}, '
          f'vw_ridge={np.median(chosen_lams["vw_ridge"]):.4g}, '
          f'lasso={np.median(chosen_lams["lasso"]):.4g}, '
          f'intercept={np.median(chosen_lams["intercept"]):.4g}')

    R_subj = R.groupby(['subject', 'strategy'], sort=False)[['bacc', 'll']].mean().reset_index()

    print('\nCombined V2+V3 (per-person mean across 3-mo and 6-mo visits, n=24 controls):')
    for st, grp in R_subj.groupby('strategy', sort=False):
        blo, bhi = boot_ci(grp.bacc.values)
        llo, lhi = boot_ci(grp.ll.values)
        print(f'  {st:34s} | bal.acc {summ(grp.bacc)} [{blo:.3f},{bhi:.3f}] | log-loss {grp.ll.mean():.3f} [{llo:.3f},{lhi:.3f}]')

    for v_te in ['V2', 'V3']:
        print(f'\nVisit {v_te} only (n=24 controls):')
        Rv = R[R.visit == v_te]
        for st, grp in Rv.groupby('strategy', sort=False):
            blo, bhi = boot_ci(grp.bacc.values)
            print(f'  {st:34s} | bal.acc {summ(grp.bacc)} [{blo:.3f},{bhi:.3f}] | log-loss {grp.ll.mean():.3f}')

    piv_b = R_subj.pivot_table(index='subject', columns='strategy', values='bacc')
    piv_l = R_subj.pivot_table(index='subject', columns='strategy', values='ll')
    print('\nPairwise differences on combined V2+V3 (n=24 controls, subject-level bootstrap 95% CI):')
    for a, b in [
        ('ST centering', 'pooled (raw)'),
        ('ridge partial pooling (V1)', 'ST centering'),
        ('lasso partial pooling (V1)', 'ST centering'),
        ('variance-informed ridge (V1)', 'ST centering'),
        ('ridge partial pooling (V1)', 'personal (V1, pooled scaler)'),
        ('variance-informed ridge (V1)', 'ridge partial pooling (V1)'),
        ('lasso partial pooling (V1)', 'ridge partial pooling (V1)'),
    ]:
        db = piv_b[a] - piv_b[b]
        dl = piv_l[a] - piv_l[b]
        blo, bhi = boot_ci(db.values)
        llo, lhi = boot_ci(dl.values)
        print(f'  {a:32s} - {b:28s}: bacc {db.mean():+.3f} [{blo:+.3f},{bhi:+.3f}] | ll {dl.mean():+.3f} [{llo:+.3f},{lhi:+.3f}]')

    print('\nLasso cross-visit nonzero delta frequency (24 controls):')
    for col, name in [('intercept', 'Intercept'), ('stride_mean', 'Stride time'),
                      ('log_stride_cv', 'Stride CV (log)'), ('stance_pct', 'Stance %')]:
        nz = int(L[f'nz_{col}'].sum())
        print(f'  {name:16s}: nonzero {nz:2d}/24 ({100*nz/24:5.1f}%) | mean |delta| = {L[f"delta_{col}"].abs().mean():.3f}')

    return R, L


def main():
    win_csv, subj_csv = sys.argv[1], sys.argv[2]
    out_prefix = sys.argv[3] if len(sys.argv) > 3 else 'results/cross_visit'

    d_all = load(win_csv, subj_csv).sort_values(['subject', 'task', 'win']).reset_index(drop=True)
    d_v1 = first_visit(d_all)
    rt = retest_controls(d_all)
    ctrl_ids = sorted(rt.subject.unique())

    print(f'# Cross-Visit Generalization (V1 -> V2 & V3)')
    print(f'First-visit pool: {d_v1.subject.nunique()} people | Retest controls: {len(ctrl_ids)} people x 3 visits ({len(rt)} windows)')

    R_a, L_a = run_protocol(d_v1, rt, ctrl_ids, recenter_test_st=True,
                            protocol_name='Disjoint same-visit ST re-zeroing (k_st=2) + V1 personal slopes')
    R_b, L_b = run_protocol(d_v1, rt, ctrl_ids, recenter_test_st=False,
                            protocol_name='V1-only calibration (no V2/V3 re-zeroing)')

    pd.concat([R_a, R_b], ignore_index=True).to_csv(f'{out_prefix}_per_person.csv', index=False)
    pd.concat([L_a, L_b], ignore_index=True).to_csv(f'{out_prefix}_lasso_sparsity.csv', index=False)
    print(f'\nSaved {out_prefix}_per_person.csv and {out_prefix}_lasso_sparsity.csv')


if __name__ == '__main__':
    main()
