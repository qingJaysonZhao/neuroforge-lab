// D轴骨架 — rbf_envelope tiling 结构体 + tilingkey 编码
//
// 来源：C轴骨架 tiling.h + B轴设计文档 §3.2.1
// 本文件为 host↔kernel 共享的 tiling 协议。
//
// 移植决策（相对 C轴骨架）：
//   - TilingData 结构体字段不变（已验证可放入 256B tiling 限制）
//   - 新增 tilingkey 注释说明 mode/dtype 两维编码不含 arch 位
//     （B轴 §3.2.1："tilingkey 编码两维（mode/dtype）不含 arch 位"）
//   - arch 差异通过运行时接口（GetCoreNumAiv / GetCoreMemSize）动态获取
//     不在 tiling 中编码 arch 信息
//   - ubBytes 字段由 host 侧运行时查询填充，传入 kernel 供 E_chunk 校验

#pragma once
#include <cstdint>

namespace opsgnn {

// TilingData: host→kernel 参数块
//
// 字段编码 B轴 §3.2.1 的分核/分块/tilingkey 策略。
// 所有核心数量/UB 大小均运行时获取，无编译期常量。
struct TilingData {
    // ── 输出维度 ──
    uint64_t E;              // 边数（dist 长度）
    uint64_t K;              // 径向基函数数（centers_or_freq 长度）

    // ── 分核分配（B轴 §3.2.1 分核策略）──
    uint64_t tileStartE;     // 本核 tile 起始行（含）
    uint64_t tileEndE;       // 本核 tile 终止行（不含）
    uint64_t E_chunk;        // 每 tile 行数（UB 预算反解）

    // ── tilingkey（B轴 §3.2.1 tilingkey 规划）──
    // 两维编码：mode × dtype，不含 arch 位
    uint32_t mode;           // RbfMode: 0=bessel, 1=gaussian
    uint32_t dtype;          // RbfDtype: 0=fp32, 1=fp16, 2=bf16

    // ── 运行参数 ──
    uint32_t coreNum;        // 实际使用核数（运行时 GetCoreNumAiv）
    uint32_t bufferNum;      // double buffer 份数（≥2）
    uint32_t ubBytes;        // 每核 UB 大小（运行时 GetCoreMemSize 查询）

    // ── 标量参数（Python float → fp32）──
    float    cutoff;         // 截断距离，必须 > 0
    float    gamma;          // 高斯宽度系数（bessel 分支忽略）
    float    coeff_bessel;   // sqrt(2/cutoff)，host 预计算（bessel 分支用）

    // ── 保留 ──
    uint32_t reserved[2];    // 对齐 / 后续扩展
};

// 编译期大小守卫：CANN tiling 参数上限 256 字节
static_assert(sizeof(TilingData) <= 256, "TilingData exceeds 256-byte tiling limit");

// ─────────────────────────────────────────────
// Tilingkey 编码辅助
//
// B轴 §3.2.1："需要感知 host 侧信息对 kernel 侧走不同分支"
//   - mode 分支：bessel vs gaussian 数学路径不同
//   - dtype 分支：fp32 直算直写 / fp16/bf16 搬入转 fp32 + 末端舍回
//
// 编码为 (mode << 16 | dtype) 的 uint64_t，kernel 侧 switch 分发。
// ─────────────────────────────────────────────

inline uint32_t EncodeTilingKey(uint32_t mode, uint32_t dtype) {
    return (mode << 16) | (dtype & 0xFFFF);
}

inline uint32_t DecodeMode(uint32_t key) { return key >> 16; }
inline uint32_t DecodeDtype(uint32_t key) { return key & 0xFFFF; }

}  // namespace opsgnn
