"""Shared data loading for the analysis scripts."""
import numpy as np, pandas as pd

FEATS = ['stride_mean', 'log_stride_cv', 'stance_pct']
LABEL = {'stride_mean': 'Stride time (s)', 'log_stride_cv': 'Stride CV (log)', 'stance_pct': 'Stance %', 'stride_cv': 'Stride CV (%)'}


def load(win_csv, subj_csv, min_win=3):
    """Window table with group and dt label, keeping person-visits with >= min_win windows per condition.
    Subjects missing from the subject table (no group) are dropped."""
    d = pd.read_csv(win_csv)
    s = pd.read_csv(subj_csv, encoding='utf-8-sig')
    s = s.rename(columns={s.columns[0]: 'subject', s.columns[4]: 'group'})[['subject', 'group']]
    s = s.drop_duplicates('subject'); s['group'] = s.group.str.strip()
    d = d.merge(s, on='subject', how='inner')
    c = d.groupby(['subject', 'visit', 'task']).size().unstack('task')
    keep = c[(c.DT >= min_win) & (c.ST >= min_win)].index
    d = d.set_index(['subject', 'visit']).loc[keep].reset_index()
    d['dt'] = (d.task == 'DT').astype(int)
    return d


def first_visit(d):
    return d[d.visit.isin(['V1', 'master'])].copy()


def retest_controls(d):
    """Usual-care controls with usable data at all three visits."""
    c = d[d.group == 'Control']
    n = c.groupby('subject').visit.nunique()
    return c[c.subject.isin(n[n == 3].index)].copy()
