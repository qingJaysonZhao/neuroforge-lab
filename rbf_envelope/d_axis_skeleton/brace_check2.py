#!/usr/bin/env python3
# 逐函数打印深度：找未闭合点
import re

path = '/root/daxis_proj/op_kernel/arch22/rbf_envelope_arch22.cpp'
lines = open(path, encoding='utf-8').read().split('\n')

depth = 0
in_block_comment = False
for i, line in enumerate(lines[99:484], start=100):
    s = line
    if in_block_comment:
        if '*/' in s:
            s = s.split('*/', 1)[1]
            in_block_comment = False
        else:
            continue
    s = re.sub(r'/\*.*?\*/', '', s)
    if '/*' in s and '*/' not in s:
        s = s.split('/*')[0]
        in_block_comment = True
    s = re.sub(r'//.*', '', s)
    s = re.sub(r'"[^"]*"', '', s)
    depth += s.count('{') - s.count('}')
    if '__aicore__ inline' in s or s.strip().startswith(('private:', 'public:', 'class ', 'template')):
        print(f'L{i}: depth={depth}  |{line.strip()[:70]}')
