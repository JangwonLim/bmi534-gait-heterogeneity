"""Window-level gait features from the Tai Chi DB footswitch channels, both feet.

Footswitch coding (checked on all 364 downloaded records): each foot channel is the sum of a toe
level (2.13 V) and a smaller heel level (0.27 V in most records, 0.53 or 1.07 V in a few).
So 0 = no contact, heel only = 0 < x < 2, toe only = about 2.13, heel and toe = above 2.2.

Gait events per foot
- A zero run is a swing phase if it lasts at least 0.25 s and it is not a heel-to-toe gap
  (heel only before it and toe only after it). Such gaps happen in mid-stance when neither
  sensor is loaded, and treating them as swings halves the stride time.
- A foot is unusable if its heel or toe level is almost absent (under 1 % of samples), since
  stance % then measures only one sensor. If the swings of a foot mostly run from heel-only to
  toe-only, the two sensors were swapped, so the heel and toe codes are exchanged for that record.
- Toe-off is the start of a swing and heel strike is its end.
- Stride time is the time between consecutive heel strikes of the same foot. Stance % is the
  time from heel strike to the next toe-off over the stride time.
- Strides outside 0.7 to 2.2 s or more than 25 % from the record median are dropped (turns, artefacts).

Windows
- Non-overlapping blocks of 10 consecutive strides per foot. Window j of the right foot and
  window j of the left foot cover about the same time, so their features are averaged.
  If one foot has too few strides (bad sensor), the other foot alone is used.
- Features: stride_mean (s), stride_cv (%), log_stride_cv, stance_pct (%), and the window start time t0 (s).

Usage: python -I scripts/gait_features.py RAW_DIR OUT_CSV
"""
import sys, os, re, glob
import numpy as np, pandas as pd, wfdb

MIN_SWING, LO, HI, MED_TOL, K = 0.25, 0.7, 2.2, 0.25, 10


def level(x):
    """0 none, 1 heel only, 2 toe only, 3 both."""
    out = np.zeros(len(x), dtype=np.int8)
    out[(x > 0.1) & (x < 2.0)] = 1
    out[(x >= 2.0) & (x <= 2.2)] = 2
    out[x > 2.2] = 3
    return out


def long_gaps(val, st, en, fs):
    """Zero runs of at least MIN_SWING with the nearest nonzero level before (j) and after (k)."""
    out = []
    for i in range(1, len(st) - 1):
        if val[i] != 0 or (en[i] - st[i]) / fs < MIN_SWING:
            continue
        j = i - 1
        while j > 0 and val[j] == 0: j -= 1
        k = i + 1
        while k < len(st) - 1 and val[k] == 0: k += 1
        out.append((i, val[j], val[k]))
    return out


def foot_strides(x, fs):
    lv = level(x)
    # a foot needs both a heel and a toe signal, otherwise stance % is not measurable
    if min(np.mean((lv == 1) | (lv == 3)), np.mean((lv == 2) | (lv == 3))) < 0.01:
        return pd.DataFrame(columns=['t', 'stride', 'stance'])
    ch = np.flatnonzero(np.diff(lv)) + 1
    st, en = np.r_[0, ch], np.r_[ch, len(lv)]
    val = lv[st]
    gaps = long_gaps(val, st, en, fs)
    # heel and toe sensors swapped: swings then go from heel-only to toe-only far more often than the reverse
    fwd = sum(1 for _, a, b in gaps if a in (2, 3) and b in (1, 3))
    rev = sum(1 for _, a, b in gaps if a == 1 and b == 2)
    if rev > fwd:
        val = np.where(val == 1, 2, np.where(val == 2, 1, val))
        gaps = [(i, {1: 2, 2: 1}.get(a, a), {1: 2, 2: 1}.get(b, b)) for i, a, b in gaps]
    hs, to = [], []
    for i, a, b in gaps:
        if a == 1 and b == 2:                  # heel -> gap -> toe is mid-stance, not swing
            continue
        to.append(st[i]); hs.append(en[i])
    hs, to = np.array(hs), np.array(to)
    rows = []
    for a, b in zip(hs[:-1], hs[1:]):
        t = to[(to > a) & (to < b)]
        if len(t) != 1: continue
        rows.append((a / fs, (b - a) / fs, (t[0] - a) / fs))
    d = pd.DataFrame(rows, columns=['t', 'stride', 'stance'])
    if len(d) < K: return d.iloc[0:0]
    med = d.stride.median()
    d = d[(d.stride > LO) & (d.stride < HI) & ((d.stride - med).abs() < MED_TOL * med)].copy()
    d['stance_pct'] = 100 * d.stance / d.stride
    return d.reset_index(drop=True)


def foot_windows(d):
    out = []
    for i in range(0, len(d) - K + 1, K):
        w = d.iloc[i:i + K]
        out.append(dict(t0=w.t.iloc[0], stride_mean=w.stride.mean(),
                        stride_cv=100 * w.stride.std() / w.stride.mean(), stance_pct=w.stance_pct.mean()))
    return pd.DataFrame(out)


def record_windows(rec):
    ws = []
    for name in ['RT FOOT', 'LT FOOT']:
        w = foot_windows(foot_strides(rec.p_signal[:, rec.sig_name.index(name)], rec.fs))
        if len(w): ws.append(w)
    if not ws: return pd.DataFrame(), 0
    n = min(len(w) for w in ws)
    if len(ws) == 2 and n < 3:             # one foot nearly unusable: keep the better foot only
        ws = [max(ws, key=len)]; n = len(ws[0])
    avg = sum(w.iloc[:n].reset_index(drop=True) for w in ws) / len(ws)
    return avg, len(ws)


if __name__ == '__main__':
    root, out = sys.argv[1], sys.argv[2]
    rows = []
    for h in sorted(glob.glob(os.path.join(root, '*.hea'))):
        rid = os.path.basename(h)[:-4]
        m = re.match(r'(S\d+)_(DT|ST)_(V\d|master)$', rid)
        if not m: continue
        sid, task, visit = m.groups()
        w, nfeet = record_windows(wfdb.rdrecord(h[:-4]))
        for j, r in w.iterrows():
            rows.append(dict(subject=sid, task=task, visit=visit, win=j, n_feet=nfeet, **r.to_dict()))
    df = pd.DataFrame(rows)
    df['log_stride_cv'] = np.log(df.stride_cv)
    df.to_csv(out, index=False)
    g = df.groupby(['subject', 'task', 'visit'])
    print('records with windows:', g.ngroups, '| windows:', len(df),
          '| records using one foot:', (g.n_feet.first() == 1).sum())
