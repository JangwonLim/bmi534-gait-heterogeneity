"""Extract 10-stride bilateral window features from PhysioNet gaitpdb VGRF files.

Usage: python -I scripts/gaitpdb_features.py data/gaitpdb data/gaitpdb_window_features.csv
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

FORCE_THRESH = 20.0
MIN_SWING = 0.25
LO, HI, MED_TOL, K = 0.7, 2.2, 0.25, 10


def foot_strides_vgrf(t, force):
    contact = (force > FORCE_THRESH).astype(np.int8)
    if contact.mean() < 0.10 or contact.mean() > 0.95:
        return pd.DataFrame(columns=['t', 'stride', 'stance', 'stance_pct'])

    ch = np.flatnonzero(np.diff(contact)) + 1
    st = np.r_[0, ch]
    en = np.r_[ch, len(contact)]
    val = contact[st]

    hs, to = [], []
    for i in range(1, len(st) - 1):
        if val[i] == 0:
            dur = float(t[en[i] - 1] - t[st[i]])
            if dur >= MIN_SWING:
                to.append(float(t[st[i]]))
                hs.append(float(t[en[i]]))

    hs = np.asarray(hs, float)
    to = np.asarray(to, float)
    rows = []
    for a, b in zip(hs[:-1], hs[1:]):
        mid = to[(to > a) & (to < b)]
        if len(mid) != 1:
            continue
        stride = b - a
        stance = mid[0] - a
        rows.append((a, stride, stance))

    d = pd.DataFrame(rows, columns=['t', 'stride', 'stance'])
    if len(d) < K:
        return d.iloc[0:0]
    med = float(d['stride'].median())
    d = d[(d['stride'] > LO) & (d['stride'] < HI) & ((d['stride'] - med).abs() < MED_TOL * med)].copy()
    d['stance_pct'] = 100.0 * d['stance'] / d['stride']
    return d.reset_index(drop=True)


def foot_windows(d):
    out = []
    for i in range(0, len(d) - K + 1, K):
        w = d.iloc[i:i + K]
        out.append(dict(
            t0=float(w['t'].iloc[0]),
            stride_mean=float(w['stride'].mean()),
            stride_cv=float(100.0 * w['stride'].std(ddof=1) / w['stride'].mean()),
            stance_pct=float(w['stance_pct'].mean()),
        ))
    return pd.DataFrame(out)


def record_windows_vgrf(fpath):
    arr = np.loadtxt(fpath)
    t = arr[:, 0]
    ws = []
    for col in (17, 18):
        w = foot_windows(foot_strides_vgrf(t, arr[:, col]))
        if len(w) > 0:
            ws.append(w)
    if not ws:
        return pd.DataFrame(), 0
    n = min(len(w) for w in ws)
    if len(ws) == 2 and n < 3:
        ws = [max(ws, key=len)]
        n = len(ws[0])
    avg = sum(w.iloc[:n].reset_index(drop=True) for w in ws) / len(ws)
    return avg, len(ws)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else 'data/gaitpdb'
    out_csv = sys.argv[2] if len(sys.argv) > 2 else 'data/gaitpdb_window_features.csv'

    rows = []
    for fp in sorted(glob.glob(os.path.join(root, 'Ga*.txt'))):
        bn = os.path.basename(fp)
        m = re.match(r'^(Ga(Pt|Co)\d+)_(01|10)\.txt$', bn)
        if not m:
            continue
        subj, grp_code, walk_code = m.groups()
        group = 'PD' if grp_code == 'Pt' else 'Control'
        task = 'ST' if walk_code == '01' else 'DT'
        w, nfeet = record_windows_vgrf(fp)
        for j, r in w.iterrows():
            rows.append(dict(
                subject=subj, group=group, task=task, dt=1 if task == 'DT' else 0,
                win=int(j), n_feet=int(nfeet), **r.to_dict(),
            ))

    df = pd.DataFrame(rows)
    df['log_stride_cv'] = np.log(df['stride_cv'])

    demo_path = os.path.join(root, 'demographics.txt')
    if os.path.exists(demo_path):
        demo = pd.read_csv(demo_path, sep='\t', usecols=range(20))
        demo = demo.rename(columns={'ID': 'subject'})
        keep_cols = [c for c in ['subject', 'Age', 'Gender', 'HoehnYahr', 'UPDRS', 'UPDRSM', 'TUAG', 'Speed_01', 'Speed_10'] if c in demo.columns]
        df = df.merge(demo[keep_cols].drop_duplicates('subject'), on='subject', how='left')

    df.to_csv(out_csv, index=False)

    c = df.groupby(['subject', 'group', 'task']).size().unstack('task', fill_value=0)
    print(f'Saved {out_csv}: {len(df)} windows across {df.subject.nunique()} subjects')
    print(c.groupby('group')[['ST', 'DT']].describe())
    print('\nSubjects with min(ST, DT) windows:')
    c['min_w'] = c[['ST', 'DT']].min(axis=1)
    print(c.sort_values('min_w').head(10))
    print('\nFeature summary by group x task:')
    print(df.groupby(['group', 'task'])[['stride_mean', 'stride_cv', 'log_stride_cv', 'stance_pct']].agg(['mean', 'std']).round(3))


if __name__ == '__main__':
    main()
