// rbf_envelope_tiling.cpp — host tiling 实装（D 轴 Step 2 v0.2）
// 依据：STEP2_HOST_EVAL.md（官方 GroupNorm sohnkee 范式 + 单核语义实证）
// 状态：r11 BUILD_EXIT=0 后落 /root/daxis_proj/op_host/ 编译（op_host CMake
//       aux_source_directory 自动收编，零 CMake 改动）
// 待确认点 [2] 已关闭：IMPL_OP_OPTILING(RbfEnvelopeOpDef)（OP_ADD 类名一致，grep 实证）
// 待确认点 [1] 已关闭：attr 实测 cutoff=Float / mode=String("bessel") / gamma=Float
//       （minimal_op_def.cpp L19-21 实证），mode 需 String→uint32 映射
//
// 关键决策（已实证/已裁定）：
//   - tilingkey 编码 = mode*3 + dtype（与 kernel 入口 TILING_KEY_IS 分发对齐；
//     不用 tiling.h 的 EncodeTilingKey——(mode<<16)|dtype 与入口编码不匹配）
//   - mode 语义（arch22.cpp L379 分支实证）：
//       0 = bessel 级数展开（Muls→Sin→系数合并路径），String "bessel"（默认）
//       1 = 高斯差分近似（diff→平方→Exp 路径），String "taylor"/"gauss"
//   - 首版单核语义：kernel 无 GetBlockIdx，全部核读同一 tile 区间 →
//     SetBlockDim(1)、tileStartE=0、tileEndE=E（kernel 加 blockIdx 后才多核化）
//   - coeff_bessel = sqrt(2/cutoff) host 侧预计算（方案 A，kernel 不调 bessel 库）
//   - dist 非负校验：host 侧仅做 shape sanity（E>0/K>0），数值校验留运行批

#include "rbf_envelope_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include <cmath>
#include <cstring>

namespace optiling {

struct RbfEnvelopeCompileInfo {};  // 官方范式：空 struct + 空解析

static ge::graphStatus RbfEnvelopeTilingFunc(gert::TilingContext* context)
{
    // ---- 形状读取 ----
    auto distShape = context->GetInputShape(0);   // dist [E]（1D）
    auto outShape  = context->GetInputShape(2);   // out [E, K]
    if (distShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t E = distShape->GetStorageShape().GetDim(0);
    const uint64_t K = outShape->GetStorageShape().GetDim(1);
    if (E == 0 || K == 0) {
        return ge::GRAPH_FAILED;  // shape sanity（host 侧非负校验挂点旁：留运行批）
    }

    // ---- attrs 读取（实测：Float/String/Float；mode String→uint32 映射）----
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) return ge::GRAPH_FAILED;
    const float cutoff = *(attrs->GetAttrPointer<float>(0));
    const auto modeStr = attrs->GetAttrPointer<ge::AscendString>(1);
    const float gamma  = *(attrs->GetAttrPointer<float>(2));

    uint32_t mode = 0;  // 默认 bessel（attr 默认值 "bessel" → Sin 路径）
    if (modeStr != nullptr) {
        const char* ms = modeStr->GetString();
        if (ms != nullptr && (std::strcmp(ms, "taylor") == 0 ||
                              std::strcmp(ms, "gauss") == 0)) {
            mode = 1;  // 高斯差分路径（Exp）
        }
    }

    // ---- dtype 分支码 ----
    auto desc = context->GetInputDesc(0);
    if (desc == nullptr) return ge::GRAPH_FAILED;
    uint32_t dtype = 0;  // 0=fp32 1=fp16 2=bf16
    if (desc->GetDataType() == ge::DT_FLOAT16) dtype = 1;
    else if (desc->GetDataType() == ge::DT_BF16) dtype = 2;

    // ---- UB 预算反解 E_chunk（单核首版）----
    // kernel 侧 UB 布局（bytes，单 tile rows=E_chunk）：
    //   distBuf  fp32: E_chunk*4       centersBuf fp32: K*4（常驻， Init 一次）
    //   rawBuf   fp16/bf16 视图: E_chunk*2（仅 DTYPE!=0 用）
    //   outBuf   fp32: E_chunk*K*4     castBuf  fp16/bf16 视图: E_chunk*K*2
    // 主导项 = outBuf+castBuf ≈ E_chunk*K*6；保守公式：
    //   E_chunk = max(1, (UB_BYTES*0.8 - K*4 - 1024) / (K*6 + 8))
    auto platformInfo = context->GetPlatformInfo();
    uint64_t ubBytes = 0;
    if (platformInfo != nullptr) {
        auto platAscendC = platform_ascendc::PlatformAscendC(platformInfo);
        (void)platAscendC.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    }
    const uint64_t budget = (ubBytes > 0 ? ubBytes : 192 * 1024) * 8 / 10;
    uint64_t eChunk = (K > 0) ? (budget > K * 4 + 1024 ? (budget - K * 4 - 1024) / (K * 6 + 8) : 1) : 1;
    if (eChunk == 0) eChunk = 1;
    if (eChunk > E) eChunk = E;

    // ---- 填充 TilingData ----
    auto tiling = context->GetTilingData<opsgnn::TilingData>();
    if (tiling == nullptr) return ge::GRAPH_FAILED;
    tiling->E          = E;
    tiling->K          = K;
    tiling->tileStartE = 0;        // 单核首版：全量区间
    tiling->tileEndE   = E;
    tiling->E_chunk    = eChunk;
    tiling->mode       = mode;
    tiling->dtype      = dtype;
    tiling->coreNum    = 1;        // 单核语义
    tiling->bufferNum  = 1;
    tiling->ubBytes    = static_cast<uint32_t>(ubBytes);
    tiling->cutoff     = cutoff;
    tiling->gamma      = gamma;
    tiling->coeff_bessel = (cutoff > 0.0f) ? 0.70710678f / std::sqrt(cutoff)
                                           : 0.0f;  // sqrt(2/cutoff) = sqrt(2)/sqrt(cutoff)
    tiling->reserved[0] = 0;
    tiling->reserved[1] = 0;

    // ---- 分发与注册 ----
    context->SetBlockDim(1);                       // 单核首版
    context->SetTilingKey(mode * 3 + dtype);       // 平铺 key，对齐入口 TILING_KEY_IS
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus RbfEnvelopeTilingParseFunc(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RbfEnvelopeOpDef)
    .Tiling(RbfEnvelopeTilingFunc)
    .TilingParse<RbfEnvelopeCompileInfo>(RbfEnvelopeTilingParseFunc);

}  // namespace optiling
