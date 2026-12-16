"""LOSO classifier agreement and 2D decision boundary models in ST-centered space."""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import load, first_visit, FEATS
from rq2_extended import TEST_FROM

warnings.filterwarnings('ignore')

NOISE_SD = 0.027


def tune_and_fit_clf_st(Xtr, ytr, groups_tr, kind):
    """Select classifier hyperparameters via 5-fold GroupKFold."""
    if kind == 'linear LR':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    gkf = list(GroupKFold(5).split(Xtr, ytr, groups=groups_tr))
    if kind == 'RBF-SVM':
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


def prepare_representations(d_v1, ok):
    """Build held-out window matrices (win >= 4) in raw, ST-centered (k=4), and person z-scored spaces."""
    d_ok = d_v1[d_v1.subject.isin(ok)].copy().reset_index(drop=True)

    m_all = d_ok.groupby(['subject', 'task'])[FEATS].mean().unstack('task')
    delta_df = pd.DataFrame({f: m_all[(f, 'DT')] - m_all[(f, 'ST')] for f in FEATS})

    def classify_resp(val):
        if val < 0.0:
            return 'Reversed'
        if val <= NOISE_SD:
            return 'Near-zero'
        return 'Positive'

    delta_df['group_resp'] = delta_df['stride_mean'].apply(classify_resp)
    delta_df['in_noise_band'] = delta_df['stride_mean'].abs() <= NOISE_SD

    mu_st4 = d_ok[(d_ok.task == 'ST') & (d_ok.win < 4)].groupby('subject')[FEATS].mean()
    X_raw_all = d_ok[FEATS].values
    X_st4_all = d_ok[FEATS].values - mu_st4.loc[d_ok.subject].values
    X_pz_all = d_ok.groupby('subject')[FEATS].transform(
        lambda v: (v - v.mean()) / (v.std() + 1e-9)
    ).values

    te_mask = (d_ok.win >= TEST_FROM).values
    meta_te = d_ok.loc[te_mask, ['subject', 'task', 'win', 'dt']].copy().reset_index(drop=True)
    meta_te['delta_stride'] = delta_df.loc[meta_te.subject, 'stride_mean'].values
    meta_te['group_resp'] = delta_df.loc[meta_te.subject, 'group_resp'].values
    meta_te['in_noise_band'] = delta_df.loc[meta_te.subject, 'in_noise_band'].values

    reps = {
        'Raw': X_raw_all[te_mask],
        'ST-centered (k=4)': X_st4_all[te_mask],
        'Person z-scored': X_pz_all[te_mask],
    }
    reps_all = {
        'Raw': X_raw_all,
        'ST-centered (k=4)': X_st4_all,
        'Person z-scored': X_pz_all,
    }
    return d_ok, delta_df, meta_te, reps, reps_all


def compute_loso_classifier_agreement(d_ok, ok):
    """Pairwise LOSO prediction agreement, Cohen's kappa, and probability correlation on held-out windows."""
    mu_st4 = d_ok[(d_ok.task == 'ST') & (d_ok.win < 4)].groupby('subject')[FEATS].mean()
    X_all = d_ok[FEATS].values - mu_st4.loc[d_ok.subject].values
    y_all = d_ok['dt'].values
    s_all = d_ok['subject'].values
    w_all = d_ok['win'].values

    preds = {'Linear LR': [], 'RBF-SVM': [], 'Random Forest': []}
    probs = {'Linear LR': [], 'RBF-SVM': [], 'Random Forest': []}
    y_true_all, s_true_all = [], []

    for s in ok:
        tr_m = s_all != s
        te_m = (s_all == s) & (w_all >= TEST_FROM)
        Xtr, ytr, gtr = X_all[tr_m], y_all[tr_m], s_all[tr_m]
        Xte, yte = X_all[te_m], y_all[te_m]

        y_true_all.append(yte)
        s_true_all.append(np.full(len(yte), s))

        for name, kind in [('Linear LR', 'linear LR'), ('RBF-SVM', 'RBF-SVM'), ('Random Forest', 'Random Forest')]:
            clf = tune_and_fit_clf_st(Xtr, ytr, gtr, kind)
            p = clf.predict_proba(Xte)[:, 1]
            probs[name].append(p)
            preds[name].append((p >= 0.5).astype(int))

    y_vec = np.concatenate(y_true_all)
    s_vec = np.concatenate(s_true_all)
    for k in preds:
        preds[k] = np.concatenate(preds[k])
        probs[k] = np.concatenate(probs[k])

    agree_rows = []
    names = ['Linear LR', 'RBF-SVM', 'Random Forest']
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            agree_rows.append(dict(
                model_a=a, model_b=b,
                window_agreement=float((preds[a] == preds[b]).mean()),
                cohen_kappa=float(cohen_kappa_score(preds[a], preds[b])),
                prob_corr=float(np.corrcoef(probs[a], probs[b])[0, 1]),
            ))
    bacc_summary = {}
    for k in names:
        sb = [balanced_accuracy_score(y_vec[s_vec == s], preds[k][s_vec == s]) for s in ok]
        bacc_summary[k] = (float(np.mean(sb)), int(np.sum(np.array(sb) <= 0.5)), float(roc_auc_score(y_vec, probs[k])))

    return pd.DataFrame(agree_rows), bacc_summary


def fit_slice_models_full(d_ok):
    """Fit Linear LR, RBF-SVM, and Random Forest on ST-centered (k=4) windows for 2D boundary slices."""
    mu_st4 = d_ok[(d_ok.task == 'ST') & (d_ok.win < 4)].groupby('subject')[FEATS].mean()
    X_all = d_ok[FEATS].values - mu_st4.loc[d_ok.subject].values
    y_all = d_ok['dt'].values
    g_all = d_ok['subject'].values

    return {
        'Linear LR': tune_and_fit_clf_st(X_all, y_all, g_all, 'linear LR'),
        'RBF-SVM': tune_and_fit_clf_st(X_all, y_all, g_all, 'RBF-SVM'),
        'Random Forest': tune_and_fit_clf_st(X_all, y_all, g_all, 'Random Forest'),
    }


def mask_groups(meta_te):
    y = meta_te['dt'].values
    g = meta_te['group_resp'].values
    return {
        'ST': y == 0,
        'Pos': (y == 1) & (g == 'Positive'),
        'NZ': (y == 1) & (g == 'Near-zero'),
        'Rev': (y == 1) & (g == 'Reversed'),
    }


def main():
    os.makedirs('results', exist_ok=True)
    d_all = load('data/window_features.csv', 'data/TCPCHA_Subjects.csv')
    d_v1 = first_visit(d_all).sort_values(['subject', 'task', 'win']).reset_index(drop=True)
    ok = sorted([s for s in d_v1.subject.unique() if (d_v1[d_v1.subject == s].groupby('task').win.max() >= TEST_FROM).all()])

    d_ok, _, _, _, _ = prepare_representations(d_v1, ok)
    agree_df, bacc_summary = compute_loso_classifier_agreement(d_ok, ok)
    agree_df.to_csv('results/classifier_agreement.csv', index=False)

    print(f'Classifier agreement on ST-centered held-out windows (n = {len(ok)} subjects):')
    for m, (ba, nf, auc) in bacc_summary.items():
        print(f'  {m:15s} | mean bacc {ba:.3f} | <=0.5: {nf}/{len(ok)} | AUC {auc:.3f}')
    for _, r in agree_df.iterrows():
        print(f'  {r.model_a} vs {r.model_b}: agree {100*r.window_agreement:.1f}%, kappa {r.cohen_kappa:.3f}, r {r.prob_corr:.3f}')


if __name__ == '__main__':
    main()
