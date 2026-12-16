import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
base = 'https://physionet.org/files/taichidb/1.0.2/'
def get(url, rng=None):
    cmd = ['curl', '-sS', '--max-time', '180', url]
    if rng: cmd[1:1] = ['-r', rng]
    return subprocess.run(cmd, capture_output=True).stdout
def listing(folder):
    return set(re.findall(r'href="([^"/]+\.hea)"', get(base + folder + '/').decode()))
dt, st = listing('Dual-task'), listing('Single-task')
N = 135000  # 90 s at 1500 Hz
jobs = []
for h in sorted(dt):
    m = re.match(r'(S\d+)_DT_(V\d|master)\.hea$', h)
    if m and f'{m[1]}_ST_{m[2]}.hea' in st:
        jobs += [('Dual-task', h[:-4], False), ('Single-task', f'{m[1]}_ST_{m[2]}', True)]
def fetch(job):
    folder, r, trunc = job
    lines = get(base + f'{folder}/{r}.hea').decode().splitlines()
    f0 = lines[0].split(); L = int(f0[3])
    if trunc: L = min(L, N); f0[3] = str(L)
    lines[0] = ' '.join(f0)
    dat = os.path.join(out, r + '.dat')
    if os.path.exists(dat) and os.path.getsize(dat) == 12 * L: return r, 'cached'
    b = get(base + f'{folder}/{r}.dat', f'0-{12*L-1}' if trunc else None)
    if len(b) < 12 * L: return r, f'short {len(b)}'
    open(dat, 'wb').write(b[:12 * L])
    open(os.path.join(out, r + '.hea'), 'w').write('\n'.join(lines) + '\n')
    return r, 'ok'
with ThreadPoolExecutor(16) as ex:
    res = list(ex.map(fetch, jobs))
bad = [x for x in res if x[1] not in ('ok', 'cached')]
print('records:', len(res), 'problems:', bad[:20])
