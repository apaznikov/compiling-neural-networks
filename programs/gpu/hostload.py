"""One line about the CPUs a run can see: python3 hostload.py <label>, appended to standard output.

The line holds the label, the time (UTC), /proc/loadavg, the CPUs this process may run on (its affinity, which is
the container's CPU set), and, since the previous call (its /proc/stat snapshot is kept in /tmp), the share of
time those CPUs and all CPUs were busy. /proc/loadavg and /proc/stat describe the whole host, not only the
container.
"""
import json
import os
import sys
import time

SNAP = '/tmp/hostload-snapshot.json'


def stat():
    out = {}
    for line in open('/proc/stat'):
        if line.startswith('cpu'):
            f = line.split()
            v = list(map(int, f[1:]))
            idle = v[3] + (v[4] if len(v) > 4 else 0)
            out[f[0]] = (sum(v), idle)
    return out


def busy(a, b, keys):
    tot = sum(b[k][0] - a[k][0] for k in keys if k in a and k in b)
    idl = sum(b[k][1] - a[k][1] for k in keys if k in a and k in b)
    return f'{100 * (tot - idl) / tot:.1f}' if tot > 0 else 'NA'


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else '-'
    cpus = sorted(os.sched_getaffinity(0))
    now = stat()
    prev = None
    if os.path.exists(SNAP):
        prev = {k: tuple(v) for k, v in json.load(open(SNAP)).items()}
    json.dump(now, open(SNAP, 'w'))
    mine = [f'cpu{c}' for c in cpus]
    since = (f'busy since previous: own CPUs {busy(prev, now, mine)} %, all CPUs {busy(prev, now, ["cpu"])} %'
             if prev else 'busy since previous: NA (first snapshot)')
    rng = f'{cpus[0]}-{cpus[-1]}' if cpus == list(range(cpus[0], cpus[-1] + 1)) else ','.join(map(str, cpus))
    print(f"{label}\t{time.strftime('%H:%M:%S', time.gmtime())} UTC\tloadavg {open('/proc/loadavg').read().split()[:3]}\t"
          f"cpus {rng} ({len(cpus)})\t{since}")


if __name__ == '__main__':
    main()
