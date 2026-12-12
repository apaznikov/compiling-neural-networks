#!/usr/bin/env python3
"""Print one function from a clang -S assembly file: its label, its instructions and its
local labels, without assembler directives (.cfi, .p2align, .loc) and debug comments.

  python3 excerpt.py file.s function [header line]"""
import re
import sys

path, fn = sys.argv[1], sys.argv[2]
out, inside = [], False
for line in open(path):
    line = line.rstrip('\n')
    if not inside:
        if line.startswith(fn + ':'):
            inside = True
            out.append(line.split('#')[0].rstrip())
        continue
    if re.match(r'\s*\.cfi_endproc', line) or re.match(r'\.Lfunc_end', line):
        break
    s = line.strip()
    if not s or s.startswith('.') and not re.match(r'\.L\w+:', s) or s.startswith('# %bb') or s.startswith('#'):
        continue
    out.append(line)
if len(sys.argv) > 3:
    print('# ' + sys.argv[3])
print('\n'.join(out))
