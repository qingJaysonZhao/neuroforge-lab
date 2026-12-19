#!/usr/bin/env python3
# rbf D轴 kernel 向量化重构（编译实证 2026-12-18 修复清单）
# 1. include 重排（kernel 头先于一切 AscendC 依赖头）
# 2. bfloat16 -> bfloat16_t
# 3. AlignUp( -> AlignUp32(（对齐 common.h 既有实现）
# 4. CopyIn fp16/bf16: raw buffer + Cast（4参 DataCopyPad 不做类型转换）
# 5. Compute: 标量逐点 -> 向量指令链（AIV 无标量 sinf/cosf/expf）
# 6. CopyOut: 3参 DataCopyPad（UB->GM 无 4 参重载）+ Cast 中转
# 7. 模板 kernel 声明/特化 -> 6 个具名 kernel 函数（cce 只认具体函数）
# 8. LaunchArch22 删除（标准 opbuild 工程不使用，减少编译面）
# 9. DataCopyPadExtParams 聚合初始化 -> 构造函数（2201 版非聚合）
# 10. coeff_bessel 改由 tiling 传入（kernel 无标量 sqrt）
# 11. TBuf 误用 FreeTensor 修正
import shutil, sys, datetime

P1 = '/root/daxis_proj/op_kernel/arch22/rbf_envelope_arch22.cpp'
P2 = '/root/daxis_proj/op_kernel/arch22/rbf_envelope_arch22.h'
P3 = '/root/daxis_proj/op_host/rbf_envelope_tiling.h'

ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
bk = f'/root/daxis_backup_{ts}'
shutil.copy(P1, bk + '_arch22.cpp.bak')
shutil.copy(P2, bk + '_arch22.h.bak')
shutil.copy(P3, bk + '_tiling.h.bak')
print('backup ->', bk)

lines = open(P1).read().split('\n')
ok = True

def idx(pred, desc):
    for i, l in enumerate(lines):
        if pred(l):
            return i
    print('MISS:', desc); sys.exit(1)

# ── R1 include 重排 ──
i_arch = idx(lambda l: l.strip() == '#include "rbf_envelope_arch22.h"', 'R1a')
i_til  = idx(lambda l: l.strip() == '#include "../../op_host/rbf_envelope_tiling.h"', 'R1b')
i_com  = idx(lambda l: l.strip() == '#include "../common/rbf_envelope_common.h"', 'R1c')
i_pa   = idx(lambda l: l.strip() == '#include "tiling/platform/platform_ascendc.h"', 'R1d')
del lines[i_arch]
lines[:] = [l for l in lines if l.strip() != '#include "../../op_host/rbf_envelope_tiling.h"' and l.strip() != '#include "../common/rbf_envelope_common.h"']
i_pa = idx(lambda l: l.strip() == '#include "tiling/platform/platform_ascendc.h"', 'R1d2')
lines[i_pa+1:i_pa+1] = ['#include "rbf_envelope_arch22.h"',
                        '#include "../../op_host/rbf_envelope_tiling.h"',
                        '#include "../common/rbf_envelope_common.h"']
print('R1 include 重排 OK')

# ── R2/R3/R9 全局文本替换 ──
s = '\n'.join(lines)
n_bf = s.count('bfloat16')
s = s.replace('bfloat16', 'bfloat16_t')
n_al = s.count('AlignUp(')
s = s.replace('AlignUp(', 'AlignUp32(')
n_pd = s.count('DataCopyPadExtParams<float> pad = {false, 0, 0, 0.0f};')
s = s.replace('DataCopyPadExtParams<float> pad = {false, 0, 0, 0.0f};',
              'DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);')
print(f'R2 bfloat16 x{n_bf}, R3 AlignUp x{n_al}, R9 pad构造 x{n_pd}')
lines = s.split('\n')

# ── R5 成员 buffer ──
i_ev = idx(lambda l: l.strip() == '// ── 事件 ──', 'R5')
lines[i_ev:i_ev] = ['    // ── 向量化计算辅助 buffer（编译实证 2026-12-18）──',
                    '    TBuf<TPosition::VECCALC> xBuf_;        // clamp 中间（E_chunk fp32）',
                    '    TBuf<TPosition::VECCALC> scratchBuf_;  // sin 输入 / exp 输出',
                    '    TBuf<TPosition::VECCALC> rawBuf_;      // fp16/bf16 搬入原始数据',
                    '    TBuf<TPosition::VECCALC> castOutBuf_;  // fp16/bf16 写出转换']
print('R5 成员 buffer OK')

# ── R6 InitBuffer 追加 ──
i_ob = idx(lambda l: 'pipe_->InitBuffer(outQueue_, bufferNum_, E_chunk_ * outRowAligned);' in l, 'R6')
lines[i_ob+1:i_ob+1] = [
    '        pipe_->InitBuffer(xBuf_, static_cast<uint32_t>(E_chunk_) * sizeof(float));',
    '        {',
    '            const uint32_t sc = E_chunk_ > K_ ? static_cast<uint32_t>(E_chunk_) : static_cast<uint32_t>(K_);',
    '            pipe_->InitBuffer(scratchBuf_, sc * sizeof(float));',
    '        }',
    '        if constexpr (DTYPE != 0) {',
    '            pipe_->InitBuffer(rawBuf_, static_cast<uint32_t>(E_chunk_) * sizeof(uint16_t));',
    '            pipe_->InitBuffer(castOutBuf_, static_cast<uint32_t>(E_chunk_) * static_cast<uint32_t>(K_) * sizeof(uint16_t));',
    '        }']
print('R6 InitBuffer OK')

# ── R7 CopyIn fp16/bf16 分支 ──
i1 = idx(lambda l: l.strip() == '} else if constexpr (DTYPE == 1) {', 'R7a')
i2 = idx(lambda l: 'distQueue_.EnQue(distBuf);' in l, 'R7b')
new_in = ['        } else if constexpr (DTYPE == 1) {',
          '            // fp16 → fp32: 搬入 raw(half) 再 Cast 拓宽（编译实证：4参 DataCopyPad',
          '            // 仅 GM→UB 且 dst/src 同 dtype，不做类型转换）',
          '            const uint32_t f16bytes = rows * sizeof(uint16_t);',
          '            DataCopyExtParams params = {',
          '                static_cast<uint16_t>(1), f16bytes, 0, 0, 0',
          '            };',
          '            DataCopyPadExtParams<half> pad(false, 0, 0, static_cast<half>(0.0f));',
          '            LocalTensor<half> raw = rawBuf_.Get<half>();',
          '            DataCopyPad(raw, distGm_f16_[offset], params, pad);',
          '            PipeBarrier<PIPE_MTE2>();',
          '            Cast(distBuf, raw, RoundMode::CAST_NONE, rows);',
          '        } else {',
          '            // bf16 → fp32: 搬入 raw(bfloat16_t) 再 Cast 拓宽',
          '            const uint32_t bf16bytes = rows * sizeof(uint16_t);',
          '            DataCopyExtParams params = {',
          '                static_cast<uint16_t>(1), bf16bytes, 0, 0, 0',
          '            };',
          '            DataCopyPadExtParams<bfloat16_t> pad(false, 0, 0, static_cast<bfloat16_t>(0.0f));',
          '            LocalTensor<bfloat16_t> raw = rawBuf_.Get<bfloat16_t>();',
          '            DataCopyPad(raw, distGm_bf16_[offset], params, pad);',
          '            PipeBarrier<PIPE_MTE2>();',
          '            Cast(distBuf, raw, RoundMode::CAST_NONE, rows);',
          '        }',
          '']
lines[i1:i2] = new_in
print('R7 CopyIn OK')

# ── R8 Compute 重写 ──
i1 = idx(lambda l: 'const float inv_cutoff = 1.0f / cutoff_;' in l, 'R8a')
i2 = idx(lambda l: l.strip() == '// 等待计算完成', 'R8b')
new_comp = ['        const uint32_t K = static_cast<uint32_t>(K_);',
            '        const float inv_cutoff = 1.0f / cutoff_;',
            '',
            '        // ── env 向量链（编译实证 2026-12-18：AIV 无标量 sinf/cosf/expf，全向量指令）──',
            '        // x = min(d/cutoff, 1); env = (cos(pi*x)+1)/2',
            '        // 偏差注记：d>=cutoff 时 x=1 → env≈0（Cos 多项式在 π 处残差 ~1e-7，',
            '        // fp16/bf16 输出舍入为 0；fp32 输出残留 ~1e-7，数值容差内）',
            '        LocalTensor<float> xBuf = xBuf_.Get<float>();',
            '        LocalTensor<float> scratch = scratchBuf_.Get<float>();',
            '',
            '        Muls(xBuf, distBuf, inv_cutoff, rows);      // x = d/cutoff',
            '        Mins(xBuf, xBuf, 1.0f, rows);               // clamp max=1（原地）',
            '        Muls(xBuf, xBuf, rbf_common::kRbfPi, rows); // x *= pi',
            '        Cos(envBuf, xBuf, rows);                    // src/dst 不重叠',
            '        Adds(envBuf, envBuf, 1.0f, rows);',
            '        Muls(envBuf, envBuf, rbf_common::kRbfHalf, rows);',
            '',
            '        // ── 逐行 base 向量链（每行 K 元素，行连续写 outBuf）──',
            '        // bessel:   out = coeff_bessel * sin(cf*d)/(d+eps) * env',
            '        // gaussian: out = exp(-gamma*(d-cf)^2) * env',
            '        for (uint32_t e = 0; e < rows; ++e) {',
            '            const float d = distBuf.GetValue(e);',
            '            const float env = envBuf.GetValue(e);',
            '            LocalTensor<float> outRow = outBuf[e * K];  // 行切片（operator[] 子视图）',
            '',
            '            if constexpr (MODE == 0) {',
            '                // scratch = cf*d → Sin 写 outRow → 标量因子合并 coeff/(d+eps)*env',
            '                const float scale = coeffBessel_ / (d + rbf_common::kRbfEps) * env;',
            '                Muls(scratch, centersLocal, d, K);',
            '                Sin(outRow, scratch, K);',
            '                Muls(outRow, outRow, scale, K);',
            '            } else {',
            '                // diff=d-cf → 平方 → *-gamma → Exp → *env',
            '                Muls(outRow, centersLocal, -1.0f, K);',
            '                Adds(outRow, outRow, d, K);',
            '                Mul(outRow, outRow, outRow, K);  // 原地平方',
            '                Muls(outRow, outRow, -gamma_, K);',
            '                Exp(scratch, outRow, K);  // src/dst 不重叠',
            '                Muls(outRow, scratch, env, K);',
            '            }',
            '        }',
            '',
            '        // 释放 dist buffer（centersBuf_/envBuf_ 为 TBuf 静态分配，无需 FreeTensor）',
            '        distQueue_.FreeTensor(distBuf);',
            '']
lines[i1:i2] = new_comp
print('R8 Compute OK')

# ── R9 CopyOut 重写 ──
i1 = idx(lambda l: l.strip() == '// fp32: 直接写出', 'R9a')
i2 = idx(lambda l: l.strip() == '// 等待写出完成，释放 buffer', 'R9b')
new_out = ['        if constexpr (DTYPE == 0) {',
           '            // fp32: 直接写出（编译实证：UB→GM 方向 DataCopyPad 仅 3 参重载）',
           '            DataCopyExtParams params = {',
           '                static_cast<uint16_t>(rows),',
           '                outBytesPerRow, 0, 0, 0',
           '            };',
           '            DataCopyPad(outGm_f32_[outOffset], outBuf, params);',
           '        } else if constexpr (DTYPE == 1) {',
           '            // fp16: fp32 → fp16 CAST_RINT（RNE，对齐 golden PyTorch 舍入）',
           '            LocalTensor<half> castBuf = castOutBuf_.Get<half>();',
           '            Cast(castBuf, outBuf, RoundMode::CAST_RINT, rows * K);',
           '            PipeBarrier<PIPE_V>();',
           '            DataCopyExtParams params = {',
           '                static_cast<uint16_t>(rows),',
           '                outBytesPerRow, 0, 0, 0',
           '            };',
           '            DataCopyPad(outGm_f16_[outOffset], castBuf, params);',
           '        } else {',
           '            // bf16: fp32 → bf16 CAST_RINT（末端单次舍回）',
           '            LocalTensor<bfloat16_t> castBuf = castOutBuf_.Get<bfloat16_t>();',
           '            Cast(castBuf, outBuf, RoundMode::CAST_RINT, rows * K);',
           '            PipeBarrier<PIPE_V>();',
           '            DataCopyExtParams params = {',
           '                static_cast<uint16_t>(rows),',
           '                outBytesPerRow, 0, 0, 0',
           '            };',
           '            DataCopyPad(outGm_bf16_[outOffset], castBuf, params);',
           '        }',
           '']
lines[i1:i2] = new_out
print('R9 CopyOut OK')

# ── R10 删标量数学函数段 ──
i1 = idx(lambda l: l.strip().startswith('// 标量数学函数'), 'R10a')
i2 = idx(lambda l: l.strip() == '// 成员变量', 'R10b')
del lines[i1:i2-1]  # 保留成员变量分隔线
print('R10 删标量数学 OK')

# ── R11 coeffBessel_ 成员 + Init 解析 ──
i_g = idx(lambda l: l.strip() == 'gamma_      = tiling.gamma;', 'R11a')
lines[i_g:i_g+1] = ['        gamma_      = tiling.gamma;',
                    '        coeffBessel_ = tiling.coeff_bessel;  // sqrt(2/cutoff)，host 预计算']
i_gm = idx(lambda l: l.strip() == 'float    gamma_      = 0.0f;', 'R11b')
lines[i_gm:i_gm+1] = ['    float    gamma_      = 0.0f;',
                      '    float    coeffBessel_ = 0.0f;']
print('R11 coeffBessel OK')

# ── R12 kernel 具名函数宏 ──
i1 = next(i for i, l in enumerate(lines) if l.startswith('#define RBF_INSTANTIATE_KERNEL'))
i2 = next(i for i, l in enumerate(lines) if l.startswith('#undef RBF_INSTANTIATE_KERNEL'))
new_k = [
 '// 编译实证 2026-12-18：cce 前端只认具体函数为 kernel func——模板声明/模板特化',
 '// 上的 aiv 属性均报 "needs to appear with cce kernel func"。',
 '// 改为宏生成 6 个具名 kernel 函数，入口文件按 TILING_KEY 分发调用。',
 '#define RBF_DEF_KERNEL(MODE, DTYPE, SUFFIX)                                     \\',
 '    __attribute__((aiv)) __global__ __aicore__ void rbf_env_k_##SUFFIX(        \\',
 '        GM_ADDR dist, GM_ADDR centers_or_freq, GM_ADDR out, GM_ADDR tiling)     \\',
 '    {                                                                           \\',
 '        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                         \\',
 '        TPipe pipe;                                                             \\',
 '        RbfEnvelopeAivKernel<MODE, DTYPE> kernel;                               \\',
 '        kernel.Init(dist, centers_or_freq, out,                                 \\',
 '            *reinterpret_cast<const TilingData*>(tiling), &pipe);               \\',
 '        kernel.Process();                                                       \\',
 '    }',
 '',
 '// 6 combinations: mode ∈ {bessel=0, gaussian=1} × dtype ∈ {fp32=0, fp16=1, bf16=2}',
 'RBF_DEF_KERNEL(0, 0, m0_d0)  // bessel, fp32',
 'RBF_DEF_KERNEL(0, 1, m0_d1)  // bessel, fp16',
 'RBF_DEF_KERNEL(0, 2, m0_d2)  // bessel, bf16',
 'RBF_DEF_KERNEL(1, 0, m1_d0)  // gaussian, fp32',
 'RBF_DEF_KERNEL(1, 1, m1_d1)  // gaussian, fp16',
 'RBF_DEF_KERNEL(1, 2, m1_d2)  // gaussian, bf16',
 '',
 '#undef RBF_DEF_KERNEL',
 '',
]
lines[i1:i2+1] = new_k
print('R12 具名 kernel OK')

# ── R13 删 LaunchArch22 段 ──
i1 = idx(lambda l: l.startswith('// Launch 函数'), 'R13a')
i1 -= 1  # 分隔线
i2 = idx(lambda l: l.strip() == '}  // namespace arch22', 'R13b')
del lines[i1:i2]
print('R13 删 Launch OK')

open(P1, 'w').write('\n'.join(lines))
print('arch22.cpp 写回 OK,', len(lines), '行')

# ── arch22.h 清空为最小头 ──
open(P2, 'w').write(
'''// D轴骨架 — rbf_envelope arch22 (A2/A3) kernel header
//
// 编译实证 2026-12-18：
//   1. 模板 kernel 声明（__global__ __aicore__ + aiv 属性）不被 cce 前端接受
//      （"needs to appear with cce kernel func"），kernel 定义已改为
//      rbf_envelope_arch22.cpp 中的 6 个具名函数（RBF_DEF_KERNEL 宏）。
//   2. RbfEnvelopeLaunchArch22 删除——标准 opbuild 工程由生成的 aclnn host
//      代码 launch，入口分发在 rbf_envelope_op_def.cpp（TILING_KEY_IS）。
// 本头文件保留作占位（无有效声明）。

#pragma once
''')
print('arch22.h 清空 OK')

# ── tiling.h 加 coeff_bessel ──
t = open(P3).read()
if 'coeff_bessel' not in t:
    t = t.replace('    float    gamma;          // 高斯宽度系数（bessel 分支忽略）',
                  '    float    gamma;          // 高斯宽度系数（bessel 分支忽略）\n'
                  '    float    coeff_bessel;   // sqrt(2/cutoff)，host 预计算（bessel 分支用）')
    open(P3, 'w').write(t)
    print('tiling.h coeff_bessel OK')
else:
    print('tiling.h 已有 coeff_bessel')
print('=== 全部重构完成 ===')
