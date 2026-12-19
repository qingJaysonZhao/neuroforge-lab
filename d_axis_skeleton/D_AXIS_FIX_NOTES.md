# rbf D 轴 arch22.cpp 修复手册（fix_daxis_v2）

> 固化时间：本轮（云端沙箱期，桌面端 WSL 不可达）
> 状态：**根因已实证破案，修复已固化为脚本，待桌面端恢复后一键执行**
> 用法：`bash apply_and_build.sh [云盘d_axis_skeleton在WSL的路径]`

---

## 一、根因（证据链完整，已实证）

**pipe_ undeclared 的真凶 = L389-390 重复 `if constexpr (DTYPE == 0) {`**

- R9 重构替换偏差：同一行 `if constexpr (DTYPE == 0) {` 连续写了两次
- 类定义因此少 1 个 `}` → L485 的 `}` 实际关闭的是类
- 成员声明段（L442-484：pipe_/distQueue_/centersBuf_/envBuf_/E_/K_ 等）被吞进 CopyOut 函数体
- 类从此没有任何成员 → Init/Process 里的 `pipe_->`、`E_`、`K_` 全部 undeclared
- `-ferror-limit=20` 掐掉第 20 个错误之后的所有报错（所以真实编译只显示 19 个，
  AlignUp32 缺 using、reinterpret_cast 非法等都被隐藏）

证据链：
1. E6（真实类原文 L1-484 + 手写 kernel）复现 19 undeclared → 根因在类体内
2. E7（删 L199-441 成员函数，保留 Init+成员声明）pipe_ 消失 → 锁定 L199-441 段
3. brace_check.py：L100-484 深度到 L484 = 1（少一个 `}`）
4. brace_check2.py：CopyOut 起点 depth=1、GetDtypeBytes 起点 depth=3 → CopyOut 段多 2 个未闭合 `{`
5. sed L380-429：L389-390 重复行现形

## 二、修复内容（脚本 P1-P8，全部锚点匹配+幂等）

| 补丁 | 内容 | 依据 |
|---|---|---|
| P1 | include `kernel_tiling/kernel_tiling.h` | REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT 所在头 |
| P2 | 删除重复 if constexpr 行 | 根因（brace_check 实证） |
| P3 | 从备份 `/root/daxis_backup_20261218_234303_arch22.cpp.bak` 恢复 LoadCentersOnce+CopyIn 定义；提取后清掉旧 event 引用；CopyIn 的 EnQue 前补 SetFlag(MTE2_V) | R7 重构误删，备份里有原定义 |
| P4 | `using rbf_common::AlignUp32;`（类定义前） | E7 实证报 "did you mean rbf_common::AlignUp32" |
| P5 | 所有 `reinterpret_cast<__gm__ T*>` → `(__gm__ T*)` C 风格 | E4 实证 reinterpret_cast not allowed；GroupNorm 官方用 C 风格 `(__gm__ T*)x` |
| P7 | RBF_DEF_KERNEL 官方化：去 `__attribute__((aiv))` 前缀；`REGISTER_TILING_DEFAULT(TilingData)` + `GET_TILING_DATA_WITH_STRUCT(TilingData, tilingData, tiling)`；Init 收 `tilingData` 替代 `*reinterpret_cast<const TilingData*>(tiling)` | GroupNorm 官方范式（_tmp_recon comp2/01_official） |
| P8 | event 链重构：evMte2S_/evSMte3_/evMte3S_（MTE2_S/S_MTE3/MTE3_S，向量链下语义错误）→ 四对：**MTE2_V**（CopyIn Set/Compute Wait）、**V_S**（GetValue 循环前 Set+Wait，前置 PipeBarrier\<PIPE_V\>）、**V_MTE3**（Compute 末 Set/CopyOut Wait）、**MTE3_S**（CopyOut 内保留） | GroupNorm 官方 Process 逐条对齐（MTE2_V/V_S/V_MTE3/MTE3_MTE2 全部同款） |

脚本自校验：patch 前后括号平衡（含字符串/注释感知）、旧 event 引用清零、
关键 token（GET_TILING_DATA_WITH_STRUCT 等）存在性、运行时快照 `*.pre_fix2_*.bak`。

## 三、执行判据

1. `python3 /root/fix_daxis_v2.py` 输出 `[FIX-DONE] patches: [...]`，POST brace depth=0
2. manual_compile 快验证：19 个 undeclared **应消失**；可能出现少量新错误（迭代修）
3. 全量 build：`BUILD_EXIT=0` 为 V2 判据通过

## 四、残留风险（桌面端首跑时重点看）

- **备份提取**：P3 依赖备份里 `__aicore__ inline void LoadCentersOnce(`/`CopyIn(` 两个签名存在，
  且 CopyIn 含 `distQueue_.EnQue(`；不符会 die 并提示，届时人工看备份
- **enq/deq 类型**：若备份 CopyIn 的 EnQue 参数不是 distBuf（如 rawBuf），提取后需手调 Cast 位置
- **DataCopyPadExtParams**：保留构造函数形式（R9 修复），官方花括号写法仅作参考不改——
  构造形式在我们 CANN 版本必合法
- **首次编译新错误预期**：error-limit 抬升后可能暴露 cast 类型不匹配、Cast RoundMode 等小问题，
  逐个修（都在 E4/E7 变体里预演过方向）
- **入口文件**：TILING_KEY_IS 运行时分发 + 每 TU 空体的链接形态维持第一轮架构不动；
  若 bisheng 对空 kernel 报警，再改官方 `#if TILING_KEY_VAR` 编译期分发

## 五、环境卡点（当前）

- 本轮会话 bash 落在云端沙箱（无 CANN），编译只能在桌面端 WSL2（CANN 9.0.0 开发包就绪）
- 桌面端恢复后：`bash apply_and_build.sh` 一条龙（patch→manual 快验→全量 build→BUILD_EXIT 判据行）
- 云盘产物：d_axis_skeleton/{fix_daxis_v2.py, apply_and_build.sh, 本手册}
