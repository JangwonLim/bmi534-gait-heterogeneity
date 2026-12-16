"""RQ2 calibration benchmarks: complexity control, Ridge/Lasso/Elastic Net/VW-Ridge, and df(lambda)."""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
import statsmodels.formula.api as smf

from common import load, first_visit, FEATS, LABEL

warnings.filterwarnings('ignore')

KS = [1, 2, 4]
TEST_FROM = 4
LAMS_RIDGE = np.r_[0.0, np.logspace(-2, 3, 11)]
LAMS_LASSO = np.r_[0.0, np.logspace(-2.5, 1.5, 17)]
LAMS_ENET = np.r_[0.0, np.logspace(-2.5, 2.0, 10)]
ALPHAS_ENET = [0.2, 0.5, 0.8]
CS_PERSONAL = np.logspace(-2, 2, 9)


def zscore(df):
    return df.groupby('subject')[FEATS].transform(lambda v: (v - v.mean()) / (v.std() + 1e-9))


def center_st(df, k=None):
    st = df[df.task == 'ST'] if k is None else df[(df.task == 'ST') & (df.win < k)]
    mu = st.groupby('subject')[FEATS].mean()
    return df[FEATS].values - mu.loc[df.subject].values


def lr_fit(X, y, C=1.0):
    m = LogisticRegression(C=C, max_iter=1000).fit(X, y)
    return np.r_[m.intercept_, m.coef_.ravel()]


def proba(theta, X):
    z = np.clip(theta[0] + X @ theta[1:], -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def person_ll(y, p):
    return log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6), labels=[0, 1])


def summ(acc):
    a = np.asarray(acc, float)
    return (f'mean {a.mean():.3f} | median {np.median(a):.3f} | 10th pct {np.percentile(a, 10):.3f} '
            f'| <= chance {int((a <= 0.5).sum())}/{len(a)}')


def boot_ci(x, seed=0, B=5000):
    r = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = [x[r.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return tuple(np.percentile(b, [2.5, 97.5]))


def calibrate_ridge_lbfgs(theta0, X, y, lam, weights=None):
    """Reference L-BFGS-B solver for weighted logistic Ridge."""
    Xa = np.c_[np.ones(len(X)), X]
    w = np.ones_like(theta0) if weights is None else np.asarray(weights, float)

    def f(delta):
        z = np.clip(Xa @ (theta0 + delta), -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        ll = np.sum(np.logaddexp(0.0, z) - y * z)
        g = Xa.T @ (p - y) + 2.0 * lam * (w * delta)
        return ll + lam * float(np.sum(w * delta * delta)), g

    r = minimize(f, np.zeros_like(theta0), jac=True, method='L-BFGS-B',
                 options={'maxiter': 200, 'ftol': 1e-14, 'gtol': 1e-10})
    return theta0 + r.x


def calibrate_ridge(theta0, X, y, lam, weights=None):
    """Newton-IRLS solver for weighted Ridge partial pooling (L-BFGS-B fallback at lam=0)."""
    if lam == 0.0:
        return calibrate_ridge_lbfgs(theta0, X, y, 0.0, weights)
    Xa = np.c_[np.ones(len(X)), X]
    w = np.ones_like(theta0) if weights is None else np.asarray(weights, float)
    delta = np.zeros_like(theta0)
    reg_diag = 2.0 * lam * w

    for _ in range(50):
        z = np.clip(Xa @ (theta0 + delta), -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = Xa.T @ (p - y) + reg_diag * delta
        if np.max(np.abs(g)) < 1e-10:
            break
        W = np.maximum(p * (1.0 - p), 1e-12)
        H = (Xa.T * W) @ Xa + np.diag(reg_diag)
        step = np.linalg.solve(H, g)
        f0 = np.sum(np.logaddexp(0.0, z) - y * z) + lam * float(np.sum(w * delta * delta))
        alpha = 1.0
        while alpha > 1e-6:
            d_try = delta - alpha * step
            zt = np.clip(Xa @ (theta0 + d_try), -40.0, 40.0)
            ft = np.sum(np.logaddexp(0.0, zt) - y * zt) + lam * float(np.sum(w * d_try * d_try))
            if ft <= f0 - 1e-4 * alpha * float(np.dot(g, step)):
                delta = d_try
                break
            alpha *= 0.5
        else:
            delta = delta - alpha * step
            break
    return theta0 + delta


def calibrate_intercept_only(theta0, X, y, lam):
    """Adapt only intercept delta_0 with L2 penalty lam * delta_0^2; slopes fixed at theta0[1:]."""
    base = theta0[0] + X @ theta0[1:]
    if lam == 0.0:
        def f(d):
            z = np.clip(base + d[0], -40.0, 40.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return float(np.sum(np.logaddexp(0.0, z) - y * z)), np.array([float(np.sum(p - y))])
        r = minimize(f, np.zeros(1), jac=True, method='L-BFGS-B', options={'maxiter': 200})
        th = theta0.copy(); th[0] += r.x[0]
        return th

    d0 = 0.0
    for _ in range(40):
        z = np.clip(base + d0, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = float(np.sum(p - y)) + 2.0 * lam * d0
        if abs(g) < 1e-10:
            break
        h = float(np.sum(np.maximum(p * (1.0 - p), 1e-12))) + 2.0 * lam
        step = g / h
        f0 = float(np.sum(np.logaddexp(0.0, z) - y * z)) + lam * d0 * d0
        alpha = 1.0
        while alpha > 1e-6:
            d_try = d0 - alpha * step
            zt = np.clip(base + d_try, -40.0, 40.0)
            ft = float(np.sum(np.logaddexp(0.0, zt) - y * zt)) + lam * d_try * d_try
            if ft <= f0 - 1e-4 * alpha * g * step:
                d0 = d_try
                break
            alpha *= 0.5
        else:
            break
    th = theta0.copy(); th[0] += d0
    return th


def calibrate_enet_fista(theta0, X, y, lam1, lam2=0.0, init=None, max_iter=60, tol=1e-8):
    """Exact Proximal Newton (IRLS + Coordinate Descent, glmnet algorithm) for:
         min_delta LL(theta0 + delta) + lam2 * ||delta||_2^2 + lam1 * ||delta||_1
    Produces exact zeros for L1 sparsity and converges quadratically even at tiny lam1.
    """
    if lam1 == 0.0:
        return calibrate_ridge(theta0, X, y, lam2)
    Xa = np.c_[np.ones(len(X)), X]
    p_dim = len(theta0)
    d = np.zeros(p_dim, dtype=float) if init is None else np.asarray(init, float).copy()

    def obj(dv):
        eta = np.clip(Xa @ (theta0 + dv), -40.0, 40.0)
        return (float(np.sum(np.logaddexp(0.0, eta) - y * eta))
                + lam2 * float(np.dot(dv, dv))
                + lam1 * float(np.sum(np.abs(dv))))

    for _ in range(max_iter):
        eta = np.clip(Xa @ (theta0 + d), -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        g_ll = Xa.T @ (p - y)
        g_sm = g_ll + 2.0 * lam2 * d

        kkt_ok = True
        for j in range(p_dim):
            if abs(d[j]) > 1e-12:
                if abs(g_sm[j] + lam1 * np.sign(d[j])) > tol:
                    kkt_ok = False
                    break
            else:
                if abs(g_sm[j]) > lam1 + tol:
                    kkt_ok = False
                    break
        if kkt_ok:
            break

        W = np.maximum(p * (1.0 - p), 1e-8)
        H = (Xa.T * W) @ Xa
        H_diag = np.diag(H)
        b = H @ d - g_ll

        d_sub = d.copy()
        for _cd in range(30):
            max_ch = 0.0
            for j in range(p_dim):
                denom = H_diag[j] + 2.0 * lam2 + 1e-10
                r_j = b[j] - float(np.dot(H[j], d_sub)) + H_diag[j] * d_sub[j]
                if r_j > lam1:
                    new_j = (r_j - lam1) / denom
                elif r_j < -lam1:
                    new_j = (r_j + lam1) / denom
                else:
                    new_j = 0.0
                ch = abs(new_j - d_sub[j])
                if ch > max_ch:
                    max_ch = ch
                d_sub[j] = new_j
            if max_ch < 1e-10:
                break

        step = d_sub - d
        if np.max(np.abs(step)) < 1e-10:
            d = d_sub
            break

        f0 = obj(d)
        alpha = 1.0
        while alpha > 1e-5:
            d_try = d + alpha * step
            if obj(d_try) <= f0 + 1e-12:
                d = d_try
                break
            alpha *= 0.5
        else:
            break

    return theta0 + d


def effective_df_ridge(theta_hat, X, lam):
    """Effective degrees of freedom df(lambda) for logistic ridge partial pooling (ESL Ch. 3 & 4):
       df(lam) = tr((H + 2*lam*I)^{-1} H), where H = X_a^T diag(p(1-p)) X_a.
       At lam = 0, returns min(n, p+1) = rank(X_a).
    """
    Xa = np.c_[np.ones(len(X)), X]
    if lam == 0.0:
        return float(np.linalg.matrix_rank(Xa))
    z = np.clip(Xa @ theta_hat, -40.0, 40.0)
    p = 1.0 / (1.0 + np.exp(-z))
    W = p * (1.0 - p)
    H = (Xa.T * W) @ Xa
    A = H + 2.0 * lam * np.eye(H.shape[0])
    return float(np.trace(np.linalg.solve(A, H)))


def verify_solvers():
    """Check Newton-IRLS against L-BFGS-B and verify KKT conditions for L1/ENet."""
    rng = np.random.default_rng(123)
    X = rng.normal(size=(8, 3))
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], float)
    th0 = np.array([-0.2, 1.5, 0.3, -0.4])
    for lam in [0.01, 0.3, 5.0]:
        t1 = calibrate_ridge(th0, X, y, lam)
        t2 = calibrate_ridge_lbfgs(th0, X, y, lam)
        assert np.max(np.abs(t1 - t2)) < 1e-6, f'Ridge mismatch: {np.max(np.abs(t1 - t2))}'
    Xa = np.c_[np.ones(len(X)), X]
    for lam1, lam2 in [(0.5, 0.0), (1.5, 0.0), (0.5, 0.3)]:
        th = calibrate_enet_fista(th0, X, y, lam1, lam2)
        d = th - th0
        p = 1.0 / (1.0 + np.exp(-(Xa @ th)))
        g = Xa.T @ (p - y) + 2.0 * lam2 * d
        for j in range(len(d)):
            if abs(d[j]) > 1e-8:
                kkt_err = abs(g[j] + lam1 * np.sign(d[j]))
            else:
                kkt_err = max(0.0, abs(g[j]) - lam1)
            assert kkt_err < 1e-5, f'KKT violation ({lam1},{lam2}) j={j}: {kkt_err}'


def fit_pooled_centered(tr):
    Xc = center_st(tr)
    sc = StandardScaler().fit(Xc)
    return sc, lr_fit(sc.transform(Xc), tr.dt.values)


def fit_mixed_weights(tr):
    """Fit RQ1 mixed models strictly on training subjects to get variance-informed Ridge weights
    proportional to sigma_j^2 / tau_j^2 (normalized to geometric mean = 1 across features; intercept = 1).
    """
    ratios = []
    for f in FEATS:
        m = smf.mixedlm(f'{f} ~ dt', tr, groups=tr.subject, re_formula='~dt').fit(reml=True)
        tau2 = max(float(m.cov_re.iloc[1, 1]), 1e-8)
        ratios.append(float(m.scale) / tau2)
    ratios = np.asarray(ratios, float)
    geom = float(np.exp(np.mean(np.log(ratios))))
    return np.r_[1.0, ratios / geom], ratios


def tune_and_fit_clf(Xtr, ytr, groups_tr, kind):
    """Select classifier hyperparameters strictly inside training subjects via 5-fold GroupKFold."""
    if kind == 'linear LR':
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        return m.fit(Xtr, ytr)
    if kind == 'quadratic LR':
        m = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), LogisticRegression(max_iter=2000))
        return m.fit(Xtr, ytr)
    if kind == 'k-NN (k=15)':
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(15))
        return m.fit(Xtr, ytr)

    gkf = list(GroupKFold(5).split(Xtr, ytr, groups=groups_tr))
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
                                                 min_samples_leaf=p['min_samples_leaf'], random_state=0, n_jobs=-1)
        mk_final = mk_cv
    else:
        raise ValueError(kind)

    best_score, best_p = -1.0, grid[0]
    for p in grid:
        fold_scores = []
        for itr, iva in gkf:
            clf = mk_cv(p).fit(Xtr[itr], ytr[itr])
            g_va = groups_tr[iva]
            preds = clf.predict(Xtr[iva])
            for s in np.unique(g_va):
                ms = (g_va == s)
                if len(np.unique(ytr[iva][ms])) == 2:
                    fold_scores.append(balanced_accuracy_score(ytr[iva][ms], preds[ms]))
        sc = float(np.mean(fold_scores))
        if sc > best_score:
            best_score, best_p = sc, p
    return mk_final(best_p).fit(Xtr, ytr)


def run_part_a_complexity(d, people, ok):
    print(f'# Part A. Model Complexity vs Data Structure (all windows LOSO, {len(people)} people)')
    Z = zscore(d).values
    X_raw = d[FEATS].values
    y = d.dt.values
    subj = d.subject.values
    kinds = ['linear LR', 'quadratic LR', 'k-NN (k=15)', 'Linear SVM', 'RBF-SVM', 'Random Forest']

    A = {'pooled (linear LR)': []}
    for k in kinds:
        A[f'person z + {k}'] = []

    for s in people:
        tr, te = (subj != s), (subj == s)
        m_pool = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_raw[tr], y[tr])
        A['pooled (linear LR)'].append(balanced_accuracy_score(y[te], m_pool.predict(X_raw[te])))
        for k in kinds:
            clf = tune_and_fit_clf(Z[tr], y[tr], subj[tr], k)
            A[f'person z + {k}'].append(balanced_accuracy_score(y[te], clf.predict(Z[te])))

    A_ser = {k: pd.Series(v, index=people) for k, v in A.items()}
    fail_lin = set(A_ser['person z + linear LR'][A_ser['person z + linear LR'] <= 0.5].index)
    rows_comp = []
    for name, ser in A_ser.items():
        lo, hi = boot_ci(ser.values)
        fset = set(ser[ser <= 0.5].index)
        overlap = len(fset & fail_lin)
        print(f'  {name:28s} | {summ(ser)} | 95% CI [{lo:.3f}, {hi:.3f}] | overlap w/ lin fails: {overlap}/{len(fail_lin)}')
        for s_id, val in ser.items():
            rows_comp.append(dict(regime='PartA_person_z', model=name, subject=s_id, bacc=float(val)))

    print(f'\n# Part A2. Model Complexity on ST Centering (k=4, common test win >= {TEST_FROM}, {len(ok)} people)')
    B_comp = {f'ST center (k=4) + {k}': [] for k in kinds}
    B_ll = {f'ST center (k=4) + {k}': [] for k in kinds}
    for s in ok:
        tr_df = d[d.subject != s]
        g = d[d.subject == s]
        Xtr_c = center_st(tr_df)
        ytr = tr_df.dt.values
        gtr = tr_df.subject.values
        cal = g[g.win < 4]
        te = g[g.win >= TEST_FROM]
        mu = cal[cal.task == 'ST'][FEATS].mean().values
        Xte_c = te[FEATS].values - mu
        yte = te.dt.values
        for k in kinds:
            clf = tune_and_fit_clf(Xtr_c, ytr, gtr, k)
            pred = clf.predict(Xte_c)
            pr = clf.predict_proba(Xte_c)[:, 1]
            B_comp[f'ST center (k=4) + {k}'].append(balanced_accuracy_score(yte, pred))
            B_ll[f'ST center (k=4) + {k}'].append(person_ll(yte, pr))

    B_ser = {k: pd.Series(v, index=ok) for k, v in B_comp.items()}
    fail_st_lin = set(B_ser['ST center (k=4) + linear LR'][B_ser['ST center (k=4) + linear LR'] <= 0.5].index)
    for name, ser in B_ser.items():
        lo, hi = boot_ci(ser.values)
        fset = set(ser[ser <= 0.5].index)
        overlap = len(fset & fail_st_lin)
        mll = float(np.mean(B_ll[name]))
        print(f'  {name:30s} | {summ(ser)} | log-loss {mll:.3f} | 95% CI [{lo:.3f}, {hi:.3f}] | overlap w/ lin fails: {overlap}/{len(fail_st_lin)}')
        for s_id, val, llv in zip(ok, ser.values, B_ll[name]):
            rows_comp.append(dict(regime='PartB_ST_center_k4', model=name, subject=s_id, bacc=float(val), ll=float(llv)))

    return pd.DataFrame(rows_comp)


def run_part_b_strategies(d_train_pool, ok, label_run='Full (78 train pool -> 76 test)'):
    """Run all 9+ strategies on common test windows (win >= 4) for ok subjects.
    d_train_pool can be all 78 subjects (standard) or restricted to ok 76 subjects (sensitivity).
    """
    t0 = time.time()
    print(f'\n# Part B ({label_run}): Calibration Strategies, test win >= {TEST_FROM} ({len(ok)} people)')

    rows = []
    ridge_paths = []
    lasso_coefs = []
    vw_records = []

    for idx_s, s in enumerate(ok):
        tr = d_train_pool[d_train_pool.subject != s]
        g = d_train_pool[d_train_pool.subject == s]
        te_mask = (g.win >= TEST_FROM).values
        te = g[te_mask]
        yt = te.dt.values

        sc_raw = StandardScaler().fit(tr[FEATS].values)
        th_raw = lr_fit(sc_raw.transform(tr[FEATS].values), tr.dt.values)
        p = proba(th_raw, sc_raw.transform(te[FEATS].values))
        rows.append(dict(subject=s, strategy='pooled', k=0,
                         bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p)))

        Ztr = zscore(tr).values
        sc_z = StandardScaler().fit(Ztr)
        th_z = lr_fit(sc_z.transform(Ztr), tr.dt.values)
        Zg_te = zscore(g).values[te_mask]
        p = proba(th_z, sc_z.transform(Zg_te))
        rows.append(dict(subject=s, strategy='person z-score (all windows)', k=0,
                         bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p)))

        scc, th0 = fit_pooled_centered(tr)
        w_outer, r_outer = fit_mixed_weights(tr)
        vw_records.append(dict(subject=s, w_stride=w_outer[1], w_logcv=w_outer[2], w_stance=w_outer[3],
                               r_stride=r_outer[0], r_logcv=r_outer[1], r_stance=r_outer[2]))

        inner_folds = []
        for itr, iva in GroupKFold(5).split(tr, groups=tr.subject):
            a, b = tr.iloc[itr], tr.iloc[iva]
            sc_i, th0_i = fit_pooled_centered(a)
            w_i, _ = fit_mixed_weights(a)
            val_subjs = []
            for sv, gv in b.groupby('subject'):
                tev = gv[gv.win >= TEST_FROM]
                if tev.dt.nunique() < 2:
                    continue
                val_subjs.append((gv, tev))
            inner_folds.append((sc_i, th0_i, w_i, val_subjs))

        for k in KS:
            loss_int = np.zeros(len(LAMS_RIDGE))
            loss_ridge = np.zeros(len(LAMS_RIDGE))
            loss_vw = np.zeros(len(LAMS_RIDGE))
            loss_lasso = np.zeros(len(LAMS_LASSO))
            loss_enet = np.zeros((len(ALPHAS_ENET), len(LAMS_ENET)))
            loss_pers_c = np.zeros(len(CS_PERSONAL))
            n_val = 0

            for sc_i, th0_i, w_i, val_subjs in inner_folds:
                for gv, tev in val_subjs:
                    calv = gv[gv.win < k]
                    muv = calv[calv.task == 'ST'][FEATS].mean().values
                    Xcv = sc_i.transform(calv[FEATS].values - muv)
                    Xtv = sc_i.transform(tev[FEATS].values - muv)
                    ycv, ytv = calv.dt.values, tev.dt.values

                    for j, lam in enumerate(LAMS_RIDGE):
                        th_j = calibrate_intercept_only(th0_i, Xcv, ycv, lam)
                        loss_int[j] += person_ll(ytv, proba(th_j, Xtv))

                    for j, lam in enumerate(LAMS_RIDGE):
                        th_j = calibrate_ridge(th0_i, Xcv, ycv, lam)
                        loss_ridge[j] += person_ll(ytv, proba(th_j, Xtv))

                    for j, lam in enumerate(LAMS_RIDGE):
                        th_j = calibrate_ridge(th0_i, Xcv, ycv, lam, weights=w_i)
                        loss_vw[j] += person_ll(ytv, proba(th_j, Xtv))

                    d_warm = np.zeros_like(th0_i)
                    for j in range(len(LAMS_LASSO) - 1, -1, -1):
                        lam = LAMS_LASSO[j]
                        th_j = calibrate_enet_fista(th0_i, Xcv, ycv, lam1=lam, lam2=0.0, init=d_warm)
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

                    for j, c_val in enumerate(CS_PERSONAL):
                        thp_j = lr_fit(Xcv, ycv, C=c_val)
                        loss_pers_c[j] += person_ll(ytv, proba(thp_j, Xtv))

                    n_val += 1

            lam_int = float(LAMS_RIDGE[np.argmin(loss_int)])
            lam_ridge = float(LAMS_RIDGE[np.argmin(loss_ridge)])
            lam_vw = float(LAMS_RIDGE[np.argmin(loss_vw)])
            lam_lasso = float(LAMS_LASSO[np.argmin(loss_lasso)])
            ai_best, ji_best = np.unravel_index(np.argmin(loss_enet), loss_enet.shape)
            alpha_enet = float(ALPHAS_ENET[ai_best])
            lam_enet = float(LAMS_ENET[ji_best])
            c_pers = float(CS_PERSONAL[np.argmin(loss_pers_c)])

            cal = g[g.win < k]
            mu = cal[cal.task == 'ST'][FEATS].mean().values
            Xc = scc.transform(cal[FEATS].values - mu)
            Xt = scc.transform(te[FEATS].values - mu)
            yc = cal.dt.values

            path_row = dict(subject=s, k=k, lam=lam_ridge)
            for j, lam in enumerate(LAMS_RIDGE):
                path_row[f'cv_ll_{lam:g}'] = float(loss_ridge[j] / n_val)
                th_l = calibrate_ridge(th0, Xc, yc, lam)
                path_row[f'df_{lam:g}'] = effective_df_ridge(th_l, Xc, lam)
            ridge_paths.append(path_row)

            p = proba(th0, Xt)
            rows.append(dict(subject=s, strategy='ST centering', k=k,
                             bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p)))

            th_int = calibrate_intercept_only(th0, Xc, yc, lam_int)
            p = proba(th_int, Xt)
            rows.append(dict(subject=s, strategy='intercept-only', k=k,
                             bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p), lam=lam_int))

            th_r = calibrate_ridge(th0, Xc, yc, lam_ridge)
            p = proba(th_r, Xt)
            rows.append(dict(subject=s, strategy='ridge partial pooling', k=k,
                             bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p), lam=lam_ridge,
                             df=effective_df_ridge(th_r, Xc, lam_ridge)))

            th_l = calibrate_enet_fista(th0, Xc, yc, lam1=lam_lasso, lam2=0.0)
            delta_l = th_l - th0
            p = proba(th_l, Xt)
            rows.append(dict(subject=s, strategy='lasso partial pooling', k=k,
                             bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p), lam=lam_lasso))
            lasso_coefs.append(dict(
                subject=s, k=k, lam=lam_lasso,
                delta_intercept=float(delta_l[0]),
                delta_stride_mean=float(delta_l[1]),
                delta_log_stride_cv=float(delta_l[2]),
                delta_stance_pct=float(delta_l[3]),
                nz_intercept=int(abs(delta_l[0]) > 1e-6),
                nz_stride_mean=int(abs(delta_l[1]) > 1e-6),
                nz_log_stride_cv=int(abs(delta_l[2]) > 1e-6),
                nz_stance_pct=int(abs(delta_l[3]) > 1e-6),
            ))

            th_e = calibrate_enet_fista(th0, Xc, yc, lam1=lam_enet * alpha_enet,
                                        lam2=lam_enet * (1.0 - alpha_enet))
            p = proba(th_e, Xt)
            rows.append(dict(subject=s, strategy='elastic net partial pooling', k=k,
                             bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p),
                             lam=lam_enet, alpha=alpha_enet))

            th_v = calibrate_ridge(th0, Xc, yc, lam_vw, weights=w_outer)
            p = proba(th_v, Xt)
            rows.append(dict(subject=s, strategy='variance-informed ridge', k=k,
                             bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p), lam=lam_vw))

            scp = StandardScaler().fit(cal[FEATS].values)
            thp = lr_fit(scp.transform(cal[FEATS].values), yc, C=1.0)
            p = proba(thp, scp.transform(te[FEATS].values))
            rows.append(dict(subject=s, strategy='personal (local scaler, C=1)', k=k,
                             bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p)))

            thp_ps = lr_fit(Xc, yc, C=1.0)
            p = proba(thp_ps, Xt)
            rows.append(dict(subject=s, strategy='personal (pooled scaler, C=1)', k=k,
                             bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p)))

            thp_cv = lr_fit(Xc, yc, C=c_pers)
            p = proba(thp_cv, Xt)
            rows.append(dict(subject=s, strategy='personal (pooled scaler, CV C)', k=k,
                             bacc=balanced_accuracy_score(yt, p > 0.5), ll=person_ll(yt, p), lam=c_pers))

    elapsed = time.time() - t0
    print(f'Completed Part B ({label_run}) in {elapsed:.1f} s')

    R = pd.DataFrame(rows)
    P = pd.DataFrame(ridge_paths)
    L = pd.DataFrame(lasso_coefs)
    VW = pd.DataFrame(vw_records)

    for (st, k), grp in R.groupby(['strategy', 'k'], sort=False):
        b_lo, b_hi = boot_ci(grp.bacc.values)
        l_lo, l_hi = boot_ci(grp.ll.values)
        print(f'  {st:32s} k={k} | bal.acc {summ(grp.bacc)} [{b_lo:.3f},{b_hi:.3f}] '
              f'| log-loss {grp.ll.mean():.3f} [{l_lo:.3f},{l_hi:.3f}]')

    piv_b = R.pivot_table(index='subject', columns=['strategy', 'k'], values='bacc')
    piv_l = R.pivot_table(index='subject', columns=['strategy', 'k'], values='ll')
    print('\nPairwise differences (mean bal.acc [95% CI] | mean log-loss [95% CI]):')
    pairs = [
        ('ridge partial pooling', 'ST centering'),
        ('lasso partial pooling', 'ST centering'),
        ('elastic net partial pooling', 'ST centering'),
        ('variance-informed ridge', 'ST centering'),
        ('intercept-only', 'ST centering'),
        ('lasso partial pooling', 'ridge partial pooling'),
        ('elastic net partial pooling', 'ridge partial pooling'),
        ('variance-informed ridge', 'ridge partial pooling'),
        ('ridge partial pooling', 'intercept-only'),
        ('ridge partial pooling', 'personal (local scaler, C=1)'),
        ('ridge partial pooling', 'personal (pooled scaler, C=1)'),
        ('ridge partial pooling', 'personal (pooled scaler, CV C)'),
    ]
    for k in KS:
        print(f'  --- k = {k} ---')
        for a, b in pairs:
            db = piv_b[(a, k)] - piv_b[(b, k)]
            dl = piv_l[(a, k)] - piv_l[(b, k)]
            blo, bhi = boot_ci(db.values)
            llo, lhi = boot_ci(dl.values)
            print(f'    {a:29s} - {b:30s}: bacc {db.mean():+.3f} [{blo:+.3f},{bhi:+.3f}] '
                  f'| ll {dl.mean():+.3f} [{llo:+.3f},{lhi:+.3f}]')

    print('\nLasso partial pooling: Nonzero delta frequency (|delta_j| > 1e-6) and mean |delta_j| across 76 people:')
    for k in KS:
        lk = L[L.k == k]
        print(f'  k={k} (median lambda={lk.lam.median():.4g}):')
        for col, name in [('intercept', 'Intercept'), ('stride_mean', 'Stride time'),
                          ('log_stride_cv', 'Stride CV (log)'), ('stance_pct', 'Stance %')]:
            nz = int(lk[f'nz_{col}'].sum())
            pct = 100.0 * nz / len(lk)
            mabs = float(lk[f'delta_{col}'].abs().mean())
            print(f'    {name:16s}: nonzero {nz:2d}/{len(lk)} ({pct:5.1f}%) | mean |delta| = {mabs:.3f}')

    print('\nVariance-informed Ridge penalty weights (median across 76 outer training folds; geom mean = 1):')
    print(f'  raw sigma^2/tau^2: stride={VW.r_stride.median():.3f}, log_cv={VW.r_logcv.median():.3f}, stance={VW.r_stance.median():.3f}')
    print(f'  normalized w_j:    stride={VW.w_stride.median():.3f}, log_cv={VW.w_logcv.median():.3f}, stance={VW.w_stance.median():.3f} (intercept=1.000)')

    print('\nRidge regularization path: mean inner CV log-loss & mean effective df(lambda):')
    for k in KS:
        pk = P[P.k == k]
        print(f'  k={k} (median chosen lam={pk.lam.median():.4g}):')
        items = []
        for lam in LAMS_RIDGE:
            ll_m = pk[f'cv_ll_{lam:g}'].mean()
            df_m = pk[f'df_{lam:g}'].mean()
            items.append(f'lam={lam:g} (df={df_m:.2f}, ll={ll_m:.3f})')
        print('    ' + ' | '.join(items[:6]))
        print('    ' + ' | '.join(items[6:]))

    return R, P, L, VW


def run_part_c_stratification(d):
    print('\n# Part C. RQ1 Stratification: Master (23) vs Non-Master (55: Control + Tai-Chi)')
    groups = [
        ('All first-visit (78)', d),
        ('Non-Master: Control + Tai-Chi (55)', d[d.group != 'Master']),
        ('Master only (23)', d[d.group == 'Master']),
        ('Matched ok test set (76, excl. S0088 & S0646)', d[~d.subject.isin(['S0088', 'S0646'])]),
    ]
    rows = []
    for gname, sub in groups:
        n_subj = sub.subject.nunique()
        print(f'\n  --- {gname} (n={n_subj}, windows={len(sub)}) ---')
        for f in FEATS:
            m = smf.mixedlm(f'{f} ~ dt', sub, groups=sub.subject, re_formula='~dt').fit(reml=True)
            b1 = float(m.fe_params['dt'])
            su0 = float(np.sqrt(max(m.cov_re.iloc[0, 0], 0.0)))
            su1 = float(np.sqrt(max(m.cov_re.iloc[1, 1], 0.0)))
            se = float(np.sqrt(m.scale))
            ratio = (se ** 2) / max(su1 ** 2, 1e-12)
            r_sub = sub.groupby(['subject', 'task'])[f].mean().unstack()
            resp = r_sub['DT'] - r_sub['ST']
            n_rev = int((resp < 0).sum()) if b1 > 0 else int((resp > 0).sum())
            print(f'    {LABEL[f]:16s} b1={b1:+.3f} | SD u0={su0:.3f} | SD u1={su1:.3f} | SD e={se:.3f} '
                  f'| u1/|b1|={su1/abs(b1):.2f} | sig2/tau2={ratio:.3f} | reversed={n_rev}/{n_subj}')
            rows.append(dict(subgroup=gname, n=n_subj, feature=f, b1=b1, sd_u0=su0, sd_u1=su1, sd_e=se,
                             u1_over_b1=su1 / abs(b1), sigma2_tau2=ratio, n_reversed=n_rev))
    return pd.DataFrame(rows)


def main():
    verify_solvers()
    print('Solver verification passed (Newton-IRLS == L-BFGS-B; Proximal Newton KKT optimality verified).\n')

    win_csv, subj_csv = sys.argv[1], sys.argv[2]
    out_prefix = sys.argv[3] if len(sys.argv) > 3 else 'results/rq2_extended'

    d = first_visit(load(win_csv, subj_csv)).sort_values(['subject', 'task', 'win']).reset_index(drop=True)
    people = d.subject.unique()
    ok = [s for s in people if (d[d.subject == s].groupby('task').win.max() >= TEST_FROM).all()]

    df_comp = run_part_a_complexity(d, people, ok)
    df_comp.to_csv(f'{out_prefix}_complexity.csv', index=False)

    R, P, L, VW = run_part_b_strategies(d, ok, label_run='Standard (all 78 in train pool, 76 tested)')
    R.to_csv(f'{out_prefix}_per_person.csv', index=False)
    P.to_csv(f'{out_prefix}_lambda_path.csv', index=False)
    L.to_csv(f'{out_prefix}_lasso_sparsity.csv', index=False)
    VW.to_csv(f'{out_prefix}_vw_weights.csv', index=False)

    df_strat = run_part_c_stratification(d)
    df_strat.to_csv(f'{out_prefix}_stratification.csv', index=False)

    print(f'\nAll outputs saved with prefix: {out_prefix}')


if __name__ == '__main__':
    main()
