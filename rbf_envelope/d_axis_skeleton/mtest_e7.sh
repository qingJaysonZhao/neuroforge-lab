#!/bin/bash
# E7：真实类壳（Init+成员声明）——删 L199-440 成员函数体
source /usr/local/Ascend/ascend-toolkit/set_env.sh
AS=/usr/local/Ascend/cann-9.0.0
INC="-x cce -I$AS/x86_64-linux/asc/../ascendc/act -I$AS/x86_64-linux/asc/impl/adv_api -I$AS/x86_64-linux/asc/impl/basic_api -I$AS/x86_64-linux/asc/impl/c_api -I$AS/x86_64-linux/asc/impl/basic_api/reg_compute -I$AS/x86_64-linux/asc/impl/simt_api -I$AS/x86_64-linux/asc/impl/utils -I$AS/x86_64-linux/asc -I$AS/x86_64-linux/asc/include -I$AS/x86_64-linux/asc/include/adv_api -I$AS/x86_64-linux/asc/include/basic_api -I$AS/x86_64-linux/asc/include/aicpu_api -I$AS/x86_64-linux/asc/include/c_api -I$AS/x86_64-linux/asc/include/basic_api/reg_compute -I$AS/x86_64-linux/asc/include/simt_api -I$AS/x86_64-linux/asc/include/utils -I$AS/x86_64-linux/asc/../../include -I$AS/x86_64-linux/asc/../../include/ascendc -I$AS/x86_64-linux/asc/../ascendc/act -I$AS/x86_64-linux/asc/../tikcpp -I$AS/x86_64-linux/asc/../tikcpp/tikcfw -I$AS/x86_64-linux/asc/../tikcpp/tikcfw/impl -I$AS/x86_64-linux/asc/../tikcpp/tikcfw/interface"
DTYPE="-DDTYPE_DIST=half -DORIG_DTYPE_DIST=DT_FLOAT16 -DFORMAT_DIST=FORMAT_ND -DDTYPE_CENTERS_OR_FREQ=float -DORIG_DTYPE_CENTERS_OR_FREQ=DT_FLOAT -DFORMAT_CENTERS_OR_FREQ=FORMAT_ND -DDTYPE_OUT=float -DORIG_DTYPE_OUT=DT_FLOAT -DFORMAT_OUT=FORMAT_ND"
MLLVM="-mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 -mllvm -cce-aicore-record-overflow=false -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false"
COMMON="-O3 $DTYPE $INC --cce-auto-sync -mllvm -api-deps-filter --cce-disable-kernel-global-attr-check -include$AS/x86_64-linux/include/version/asc_devkit_version.h -DASCENDC_TPL_KERNEL -DASCENDC_DUMP=0 -DONE_CORE_DUMP_SIZE=1048576 -DL2_CACHE_HINT --cce-aicore-arch=dav-c220-vec --cce-aicore-only $MLLVM -std=c++17"

SRC=/root/daxis_proj/op_kernel/arch22/rbf_envelope_arch22.cpp
sed -n '1,188p' $SRC > /root/daxis_proj/op_kernel/arch22/e7_test.cpp
echo 'private:' >> /root/daxis_proj/op_kernel/arch22/e7_test.cpp
sed -n '442,484p' $SRC >> /root/daxis_proj/op_kernel/arch22/e7_test.cpp
cat >> /root/daxis_proj/op_kernel/arch22/e7_test.cpp << 'EOF'

__attribute__((aiv)) __global__ __aicore__ void k7(
    GM_ADDR dist, GM_ADDR centers_or_freq, GM_ADDR out, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    RbfEnvelopeAivKernel<0, 0> kernel;
    kernel.Init(dist, centers_or_freq, out,
        *reinterpret_cast<const TilingData*>(tiling), &pipe);
}

}  // namespace arch22
}  // namespace opsgnn
EOF

echo "=== E7: 真实壳(Init+成员声明), 无其他成员函数 ==="
$AS/bin/bisheng -c $COMMON -DTILING_KEY_VAR=0UL /root/daxis_proj/op_kernel/arch22/e7_test.cpp -o /root/daxis_manual/e7.o > /root/daxis_manual/e7.log 2>&1
EXIT=$?
echo "EXIT=$EXIT  undeclared=$(grep -c 'undeclared' /root/daxis_manual/e7.log)"
grep "error" /root/daxis_manual/e7.log | head -5
ls -la /root/daxis_manual/e7.o 2>/dev/null
