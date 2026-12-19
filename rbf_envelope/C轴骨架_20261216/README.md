# 草稿—待 maintainer 审定

# rbf_envelope — C轴骨架（2026-12-16）

> **状态：骨架阶段，核心计算未实现。**
> 所有 TODO 桩已标注对应 B 轴设计文档节号。本骨架仅通过语法级自检，
> 未经编译验证、未经 NPU 运行时验证、未经精度对齐。

## 概述

本目录为 CANN 社区任务 `rbf_envelope` 的个人仓代码骨架，按照 B 轴设计文档
（`B轴_设计文档初稿_20261216.md`，终审通过版）§3 详细设计的实现方案产出。

- 路线：torch-extension（pybind11 入口），参考 ops-gnn knn 结构
- 架构：arch22（A2/A3）+ arch35（Ascend 950，模拟器验证）
- 预解：centers_or_freq dtype=fp32；cutoff/gamma=Python float 标量；bessel 分支忽略 gamma

## 文件树

```
C轴骨架_20261216/
├── README.md                              ← 本文件
├── CMakeLists.txt                         ← CMake 构建骨架（torch-extension）
├── setup.py                               ← Python 打包骨架
├── pybind.cpp                             ← pybind11 入口（注册 rbf_envelope）
├── tiling.h                               ← TilingData 结构定义（host↔kernel 协议）
├── op_host/
│   ├── rbf_envelope.h                     ← host 侧接口声明
│   └── rbf_envelope.cpp                   ← host 侧实现（校验 + tiling 计算）
├── op_kernel/
│   ├── rbf_envelope_kernel.h              ← kernel 入口声明
│   ├── rbf_envelope_kernel.cpp            ← kernel 入口骨架（Init/CopyIn/Compute/CopyOut）
│   ├── arch22/
│   │   ├── rbf_envelope_arch22.h          ← arch22 AIV kernel 声明
│   │   └── rbf_envelope_arch22.cpp        ← arch22 AIV kernel 骨架
│   ├── arch35/
│   │   ├── rbf_envelope_arch35.h          ← arch35 SIMT kernel 声明
│   │   └── rbf_envelope_arch35.cpp        ← arch35 SIMT kernel 骨架
│   └── common/
│       └── rbf_envelope_common.h          ← arch 共享常量/工具
└── test/
    └── test_rbf_envelope.py               ← pytest 骨架（TC-04~10）
```

## 状态说明

| 组件 | 状态 | 说明 |
|------|------|------|
| 文件树结构 | ✅ 骨架完成 | 六件套 + CMake + setup.py + test 齐备 |
| pybind 注册 | ✅ 骨架完成 | 接口签名已定义，参数绑定已写 |
| host 输入校验 | ✅ 骨架完成 | dist 非负/cutoff>0/K=len(centers)/mode 校验已写 |
| tiling 计算 | ⬜ TODO | 核心 tiling 逻辑标注 §3.2.1，待实现 |
| kernel Init | ⬜ TODO | 标注 §3.2.2 Init，待实现 |
| kernel CopyIn | ⬜ TODO | 标注 §3.2.2 CopyIn，待实现 |
| kernel Compute | ⬜ TODO | 标注 §3.2.2 Compute，待实现 |
| kernel CopyOut | ⬜ TODO | 标注 §3.2.2 CopyOut，待实现 |
| arch22 具体实现 | ⬜ TODO | AIV 向量 kernel 待实现 |
| arch35 具体实现 | ⬜ TODO | SIMT kernel 待实现（Ascend 950 模拟器验证） |
| CMake 构建规则 | ⬜ TODO | 依赖 CANN SDK，规则已注释待启用 |
| pytest 断言 | ⬜ TODO | TC-04~10 用例名+断言框架已写，计算断言待实现 |
| 编译验证 | ❌ 未执行 | 沙箱无 CANN SDK / torch_npu |
| NPU 运行时验证 | ❌ 未执行 | 无 NPU 设备 |
| 精度对齐 | ❌ 未执行 | 待实现后与 golden.py 比对 |

## TODO 桩标注约定

所有 TODO 桩均标注对应设计文档节号：

- `[§3.2.1 ...]` → B 轴设计文档 §3.2.1 host 侧设计
- `[§3.2.2 ...]` → B 轴设计文档 §3.2.2 kernel 侧设计
- `[§5 ...]` → B 轴设计文档 §5（可维可测/测试用例）
- `[runtime]` → 需要 CANN/torch_npu 运行时才能确认的实现
- `[build]` → 需要 CANN SDK 才能验证的构建配置

## 构建前提

本骨架的编译需要以下环境（沙箱不具备，如实报告）：

- CANN ≥ 9.1.0 SDK（`ASCEND_HOME_PATH` 环境变量）
- torch_npu ≥ 2.7
- PyTorch ≥ 2.7（C++ ABI 兼容）
- CMake ≥ 3.18
- g++ ≥ 7（C++17 支持）

## 引用文档

- B 轴设计文档：`B轴_设计文档初稿_20261216.md`（终审通过版）
- A 轴侦察笔记：`A轴_骨架侦察笔记_20261216.md`
- ops-gnn 参考仓：`_tmp_recon/ops-gnn/`（仅参考结构，未复制代码）
