#include "register/op_def_registry.h"
namespace ops {
// 最小 def：仅为 cmake 工程 code_gen 提供 op 注册（Step 1 kernel 单编用）
// 业务 host（torch extension 风格）在 op_host_disabled/，Step 2 手编链接
// 关键：dtype 声明必须用 DataTypeList()（DataType() 不进 ini/proto 生成链，报 dtype size 0）
// dtype 三态（fp32/fp16/bf16）与 kernel tilingkey 对应
class RbfEnvelopeOpDef : public OpDef {
public:
    explicit RbfEnvelopeOpDef(const char* name) : OpDef(name) {
        // 顶层参数注册
        this->Input("dist").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16});
        this->Input("centers_or_freq").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT});
        this->Output("out").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16});
        this->Attr("cutoff").Float(5.0);
        this->Attr("mode").String("bessel");
        this->Attr("gamma").Float(1.0);
        // AICore 配置：opbuild proto 生成按 config 内 inputs 读 dtype
        OpAICoreConfig config = OpAICoreConfig("ascend910b");
        config.Input("dist").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16});
        config.Input("centers_or_freq").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT});
        config.Output("out").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16});
        this->AICore().AddConfig("ascend910b", config);
    }
};
OP_ADD(RbfEnvelopeOpDef);
}  // namespace ops
