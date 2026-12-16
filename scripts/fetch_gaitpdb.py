"""Download paired ST/DT gait recordings from PhysioNet gaitpdb (v1.0.0).

Usage: python -I scripts/fetch_gaitpdb.py data/gaitpdb
"""
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

BASE = 'https://physionet.org/files/gaitpdb/1.0.0/'


def fetch_bytes(url):
    cmd = ['curl', '-sS', '-L', '--max-time', '120', url]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f'curl failed ({res.returncode}) for {url}: {res.stderr.decode(errors="ignore")}')
    return res.stdout


def is_valid_file(fname, data_bytes):
    if len(data_bytes) < 200:
        return False
    head = data_bytes[:200].lstrip()
    if head.startswith(b'<') or b'<html' in head.lower():
        return False
    if fname.startswith('Ga'):
        first_tok = head.split()[0]
        try:
            float(first_tok)
        except ValueError:
            return False
    return True


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'data/gaitpdb'
    os.makedirs(out, exist_ok=True)

    html = fetch_bytes(BASE).decode(errors='ignore')
    files = sorted(set(re.findall(r'href="([^"/]+\.txt)"', html)))
    print(f'Total .txt files listed on PhysioNet gaitpdb: {len(files)}')

    st_set = set(f for f in files if re.match(r'^Ga(Pt|Co)\d+_01\.txt$', f))
    dt_set = set(f for f in files if re.match(r'^Ga(Pt|Co)\d+_10\.txt$', f))

    paired = []
    for dt_f in sorted(dt_set):
        subj = dt_f.replace('_10.txt', '')
        st_f = f'{subj}_01.txt'
        if st_f in st_set:
            paired.append(st_f)
            paired.append(dt_f)

    meta = [f for f in ['demographics.txt', 'format.txt'] if f in files]
    targets = meta + paired
    print(f'Metadata files: {meta}')
    print(f'Paired Ga subjects with both _01 (ST) and _10 (DT): {len(paired) // 2} ({len(paired)} files)')

    import time

    def download_one(fname):
        dst = os.path.join(out, fname)
        if os.path.exists(dst):
            with open(dst, 'rb') as fh:
                b0 = fh.read(256)
            if is_valid_file(fname, b0) and os.path.getsize(dst) > 500:
                return fname, 'cached', os.path.getsize(dst)
        for attempt in range(4):
            b = fetch_bytes(BASE + fname)
            if is_valid_file(fname, b):
                with open(dst, 'wb') as fh:
                    fh.write(b)
                return fname, 'ok', len(b)
            time.sleep(1.5 * (attempt + 1))
        return fname, 'invalid_or_rate_limited', 0

    with ThreadPoolExecutor(3) as ex:
        results = list(ex.map(download_one, targets))

    bad = [r for r in results if r[1] not in ('ok', 'cached')]
    total_mb = sum(r[2] for r in results) / (1024 * 1024)
    print(f'Downloaded/cached {len(results)} files ({total_mb:.1f} MB) | problems: {len(bad)}')
    if bad:
        print('Problems:', bad[:10])
        sys.exit(1)


if __name__ == '__main__':
    main()
