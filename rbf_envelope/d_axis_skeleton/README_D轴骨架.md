# README — D轴骨架

> rbf_envelope arch22 kernel 自 ops-gnn arch22 参考算子移植
> 生成时间：2026-12-18
> 状态：纯代码骨架，待编译验证

---

## 1. 目录结构

```
d_axis_skeleton/
├── README_D轴骨架.md         ← 本文件
├── 移植台账.md                ← 逐文件移植决策 + 两存疑处理
└── csrc/npu/rbf_envelope/
    ├── op_host/
    │   ├── rbf_envelope_host.h          # host 入口声明
    │   ├── rbf_envelope_host.cpp        # host 实现（校验 + tiling + dispatch）
    │   └── rbf_envelope_tiling.h        # TilingData + tilingkey 编码
    └── op_kernel/
        ├── common/
        │   └── rbf_envelope_common.h    # 公共常量 / dtype trait / UB 预算
        ├── arch22/
        │   ├── rbf_envelope_arch22.h    # arch22 kernel 声明
        │   └── rbf_envelope_arch22.cpp  # arch22 AIV 向量 kernel（核心移植件）
        └── arch35/
            ├── rbf_envelope_arch35.h    # arch35 占位
            └── rbf_envelope_arch35.cpp  # arch35 占位
```

---

## 2. 设计要点

- **编程模型**：arch22 AIV 向量（非 SIMT），参考 backward_segment_cmp / binary_elewise
- **流水设计**：double buffer（CopyIn ↔ Compute ↔ CopyOut 三段重叠）
- **写主导**：Store 优先流水，尽早释放写出缓冲
- **非对齐**：DataCopyPad 处理 32B 非对齐尾块
- **类型转换**：fp32→fp16 用 `Cast + RoundMode::CAST_RINT`
- **tilingkey**：两维编码 (mode × dtype)，不含 arch 位
- **平台差异**：全运行时获取（GetCoreNumAiv / GetCoreMemSize），无编译期常量

---

## 3. 编译验证步骤

### 3.1 环境要求

| 项 | 要求 | 说明 |
|----|------|------|
| SDK | CANN 9.0.0 (x86_64) | 离线草稿位 |
| 编译器 | bisheng++ | Ascend C 编译器 |
| 目标 arch | dav-2201 (A2/A3) | arch22 编译目标 |
| 真机 | HiDevLab Ascend910_9382 = A3 | 最终验证平台 |
| CANN 真机 | 9.2.2 aarch64 | 交付判据基准 |

### 3.2 bisheng 编译命令序列

```bash
# ═══════════════════════════════════════════
# Step 0: 环境准备
# ═══════════════════════════════════════════
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest  # CANN 9.0.0
export ARCH=dav-2201

# ═══════════════════════════════════════════
# Step 1: 编译 arch22 kernel（单独编译验证语法）
# ═══════════════════════════════════════════
bisheng++ -c \
    -O2 \
    --std=c++17 \
    -DOPSGNN_DAV_2201 \
    -D__CCE_AICORE__=220 \
    -I${ASCEND_HOME_PATH}/include \
    -I./csrc/npu/rbf_envelope/op_host \
    -I./csrc/npu/rbf_envelope/op_kernel \
    --aicore-arch=dav-2201 \
    csrc/npu/rbf_envelope/op_kernel/arch22/rbf_envelope_arch22.cpp \
    -o rbf_envelope_arch22.o

# 预期输出：无错误无警告
# 若失败：检查 [待编译实证] 清单（见移植台账 §2.4）

# ═══════════════════════════════════════════
# Step 2: 编译 host 侧（与 torch extension 链接）
# ═══════════════════════════════════════════
# 需 torch + torch_npu 环境
bisheng++ -c \
    -O2 \
    --std=c++17 \
    -DOPSGNN_DAV_2201 \
    -I${ASCEND_HOME_PATH}/include \
    -I$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)/../../include") \
    -I$(python3 -c "import torch_npu; print(torch_npu.__path__[0])/include") \
    -I./csrc/npu/rbf_envelope/op_host \
    -I./csrc/npu/rbf_envelope/op_kernel \
    csrc/npu/rbf_envelope/op_host/rbf_envelope_host.cpp \
    -o rbf_envelope_host.o

# ═══════════════════════════════════════════
# Step 3: 链接为 torch extension .so
# ═══════════════════════════════════════════
bisheng++ -shared \
    rbf_envelope_arch22.o \
    rbf_envelope_host.o \
    pybind.o \
    -L${ASCEND_HOME_PATH}/lib64 \
    -lascendcl -lruntime \
    -L$(python3 -c "import torch_npu; print(torch_npu.__path__[0])/lib") \
    -ltorch_npu \
    -o _pybind.so
```

### 3.3 判据行（真机验证清单）

以下判据行在 HiDevLab 真机（CANN 9.2.2 aarch64）上执行。

```python
import torch
import _pybind

device = 'npu:0'

# ── TC-01: 基本功能（bessel, fp32）──
dist = torch.tensor([0.0, 0.5, 1.0, 2.0, 5.0], device=device)
centers = torch.tensor([1.0, 2.0, 3.0], device=device)
out = _pybind.rbf_envelope(dist, centers, cutoff=5.0, mode="bessel", gamma=1.0)
assert out.shape == (5, 3), f"shape mismatch: {out.shape}"
assert out.dtype == torch.float32, f"dtype mismatch: {out.dtype}"
assert torch.isfinite(out).all(), "non-finite output"
# d=0: bessel 输出应有限（eps=1e-8 保护）
assert torch.isfinite(out[0]).all(), "d=0 should produce finite output"
# d>=cutoff (d=5.0, cutoff=5.0): 输出应严格为 0
assert torch.allclose(out[4], torch.zeros(3, device=device)), "d>=cutoff should be 0"

# ── TC-02: gaussian 分支 ──
out_g = _pybind.rbf_envelope(dist, centers, cutoff=5.0, mode="gaussian", gamma=1.0)
assert out_g.shape == (5, 3)
assert torch.isfinite(out_g).all()

# ── TC-03: fp16 精度 ──
dist_f16 = dist.half()
out_f16 = _pybind.rbf_envelope(dist_f16, centers, cutoff=5.0)
assert out_f16.dtype == torch.float16
# 精度：fp16 rtol≤1e-3, atol≤1e-3
golden_f16 = out.half()
assert torch.allclose(out_f16, golden_f16, rtol=1e-3, atol=1e-3)

# ── TC-04: bf16 精度 ──
dist_bf16 = dist.bfloat16()
out_bf16 = _pybind.rbf_envelope(dist_bf16, centers, cutoff=5.0)
assert out_bf16.dtype == torch.bfloat16
golden_bf16 = out.bfloat16()
assert torch.allclose(out_bf16, golden_bf16, rtol=5e-3, atol=5e-3)

# ── TC-05: 截断语义 ──
dist_large = torch.tensor([10.0, 100.0], device=device)
out_large = _pybind.rbf_envelope(dist_large, centers, cutoff=5.0)
assert torch.all(out_large == 0), "d>>cutoff should be strictly 0"

# ── TC-06: d=0 bessel 特殊点 ──
dist_zero = torch.tensor([0.0], device=device)
out_zero = _pybind.rbf_envelope(dist_zero, centers, cutoff=5.0, mode="bessel")
assert torch.isfinite(out_zero).all(), "d=0 bessel should be finite"
# envelope(0) = 0.5 * (cos(0) + 1) * 1 = 1.0
# base(0, cf) = sqrt(2/5) * sin(0) / (0 + 1e-8) = 0 / 1e-8 = 0
# out = 0 * 1.0 = 0
assert torch.allclose(out_zero, torch.zeros(1, 3, device=device), atol=1e-6)

# ── TC-07: 空输入 ──
out_empty_e = _pybind.rbf_envelope(
    torch.empty(0, device=device), centers, cutoff=5.0)
assert out_empty_e.shape == (0, 3)
out_empty_k = _pybind.rbf_envelope(
    dist, torch.empty(0, device=device), cutoff=5.0)
assert out_empty_k.shape == (5, 0)

# ── TC-08: 非法参数 ──
try:
    _pybind.rbf_envelope(dist, centers, cutoff=-1.0)
    assert False, "negative cutoff should raise"
except RuntimeError:
    pass

try:
    _pybind.rbf_envelope(dist, centers, cutoff=5.0, mode="invalid")
    assert False, "invalid mode should raise"
except RuntimeError:
    pass

# ── TC-09: dist 非负校验（存疑② 判据行）──
# 若启用方案 A 校验：
# dist_neg = torch.tensor([-0.1, 0.0, 1.0], device=device)
# try:
#     _pybind.rbf_envelope(dist_neg, centers, cutoff=5.0)
#     assert False, "negative dist should raise"
# except RuntimeError as e:
#     assert "non-negative" in str(e)

# ── TC-10: 非 32B 对齐尾块 ──
# K=3 (12 bytes per row, not 32B aligned)
centers_3 = torch.tensor([1.0, 2.0, 3.0], device=device)
out_align = _pybind.rbf_envelope(dist, centers_3, cutoff=5.0)
assert out_align.shape == (5, 3)
assert torch.isfinite(out_align).all()

print("ALL TESTS PASSED")
```

---

## 4. 待编译实证清单

编译时逐项确认，标记 PASS/FAIL/ADJUST：

| # | 项目 | 文件 | 说明 |
|---|------|------|------|
| 1 | `void*` → `__gm__ T*` reinterpret | arch22.cpp L~200 | 若不合法改为模板参数 |
| 2 | `half` / `bfloat16` GlobalTensor | arch22.cpp L~280 | 类型是否可用 |
| 3 | `Cast` API 签名 | arch22.cpp CopyOut | fp32→fp16 CAST_RINT |
| 4 | 标量 `cosf/sinf/expf/sqrtf` | arch22.cpp Compute | AIV kernel 中是否可用 |
| 5 | `GetCoreMemSize` 签名 | host.cpp L~130 | 参数类型确认 |
| 6 | bf16 舍入模式 | arch22.cpp CopyOut | CAST_RINT vs CAST_NONE |
| 7 | KERNEL_TYPE_AIV_ONLY | arch22.cpp | 宏是否在当前 SDK 定义 |
| 8 | PipeBarrier 模板参数 | arch22.cpp | PIPE_ALL / PIPE_MTE2 等 |

---

## 5. 后续步骤

1. **编译启动**（负责人到家后）：
   - 在 x86_64 CANN 9.0.0 环境执行 §3.2 命令序列
   - 逐项确认 §4 待编译实证清单
   - 修复编译错误

2. **真机验证**：
   - 在 HiDevLab 真机（CANN 9.2.2 aarch64）执行 §3.3 判据行
   - 确认精度达标（fp32 rtol≤1e-4, fp16 1e-3, bf16 5e-3）
   - 确认边界语义（d=0/d>=cutoff/空输入/非对齐）

3. **性能测试**：
   - 8组×3 dtype = 24 点性能对标
   - A2/A3 达标线 ≥0.15× RTX 5880 Ada

4. **arch35 填充**（后续轴次）：
   - SIMT 执行模型实现
   - 模拟器验证

---

## 6. 纪律

- 不 push 任何分支（push 权在韵歌）
- 不触碰 ops-gnn 原仓
- 不动 rbf_envelope/ 其他已有文件
- API 差异点不确定的如实标注"待编译实证"
- 移植件走完整验收，不搞同族免检
- 版本锚定：交付判据以 HiDevLab 真机 CANN 9.2.2 aarch64 实测为准
