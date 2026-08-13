import re
import statistics as s
import sys

_DEFAULT = ('/home/cong/repo/mstar/test/pi05/perf_artifacts/profiles/'
            'mstar_run2_rerun_prof.txt')
path = sys.argv[1] if len(sys.argv) > 1 else _DEFAULT
n_take = int(sys.argv[2]) if len(sys.argv) > 2 else 40

txt = open(path).read()
B = txt.split('Request profile:')[1:][-n_take:]

agg = {}
for b in B:
    for m in re.finditer(r'^\s{3}(\S.*?)\s{2,}([\d.]+) ms\s*$', b, re.M):
        agg.setdefault(m.group(1), []).append(float(m.group(2)))

print("=== Timeline (last %d of %d blocks) ===" % (len(B), len(txt.split('Request profile:')) - 1))
for k, v in agg.items():
    print(f"{k:38s} n={len(v):3d} mean={s.mean(v):7.2f} med={s.median(v):7.2f} min={min(v):7.2f}")

print()
print("=== Graph timings ===")
pats = [
    ('vit prefill', r'vit_encoder\s*\n\s*prefill\s+n=1\s+([\d.]+)\s*\(\s*([\d.]+)\)\s+([\d.]+)\s*\(\s*([\d.]+)\)'),
    ('LLM prefill', r'prefill\s+n=1\s+([\d.]+)\s*\(\s*([\d.]+)\)\s+([\d.]+)\s*\(\s*([\d.]+)\)'),
    ('action_gen',  r'action_gen n=10\s+([\d.]+)\s*\(\s*([\d.]+)\)\s+([\d.]+)\s*\(\s*([\d.]+)\)'),
]
for name, pat in pats:
    alls, fwds = [], []
    for b in B:
        m = re.search(pat, b)
        if m:
            alls.append(float(m.group(1)))
            fwds.append(float(m.group(4)))
    if alls:
        print(f"{name:12s} n={len(alls):3d} all mean={s.mean(alls):7.2f} med={s.median(alls):7.2f} min={min(alls):6.2f}"
              f" | fwd/exec mean={s.mean(fwds):6.2f} min={min(fwds):5.2f}")
