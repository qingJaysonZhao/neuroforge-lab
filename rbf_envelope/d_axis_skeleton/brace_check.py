#!/usr/bin/env python3
# 括号平衡检查：类内每个函数的 { } 深度
import re

path = '/root/daxis_proj/op_kernel/arch22/rbf_envelope_arch22.cpp'
lines = open(path, encoding='utf-8').read().split('\n')

# 从类开始 L100 到匿名 namespace 关闭 L484，逐行数深度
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
    opened = s.count('{')
    closed = s.count('}')
    old = depth
    depth += opened - closed
    if depth == 0 and (opened or closed):
        print(f'L{i}: depth 0  ({old}->{depth})  |{line.strip()[:70]}')
    if depth < 0:
        print(f'  !! L{i}: NEGATIVE |{line.strip()[:70]}')
print('depth at L484:', depth)
