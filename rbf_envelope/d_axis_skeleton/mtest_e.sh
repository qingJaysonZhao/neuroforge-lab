#!/bin/bash
# 变体 E 测试：模板类+__aicore__成员+kernel内实例化
source /usr/local/Ascend/ascend-toolkit/set_env.sh
AS=/usr/local/Ascend/cann-9.0.0
INC="-I$AS/x86_64-linux/asc/../ascendc/act -I$AS/x86_64-linux/asc/impl/adv_api -I$AS/x86_64-linux/asc/impl/basic_api -I$AS/x86_64-linux/asc/impl/c_api -I$AS/x86_64-linux/asc/impl/basic_api/reg_compute -I$AS/x86_64-linux/asc/impl/simt_api -I$AS/x86_64-linux/asc/impl/utils -I$AS/x86_64-linux/asc -I$AS/x86_64-linux/asc/include -I$AS/x86_64-linux/asc/include/adv_api -I$AS/x86_64-linux/asc/include/basic_api -I$AS/x86_64-linux/asc/include/aicpu_api -I$AS/x86_64-linux/asc/include/c_api -I$AS/x86_64-linux/asc/include/basic_api/reg_compute -I$AS/x86_64-linux/asc/include/simt_api -I$AS/x86_64-linux/asc/include/utils -I$AS/x86_64-linux/asc/../../include -I$AS/x86_64-linux/asc/../../include/ascendc -I$AS/x86_64-linux/asc/../ascendc/act -I$AS/x86_64-linux/asc/../tikcpp -I$AS/x86_64-linux/asc/../tikcpp/tikcfw -I$AS/x86_64-linux/asc/../tikcpp/tikcfw/impl -I$AS/x86_64-linux/asc/../tikcpp/tikcfw/interface"
DTYPE="-DDTYPE_DIST=half -DORIG_DTYPE_DIST=DT_FLOAT16 -DFORMAT_DIST=FORMAT_ND -DDTYPE_CENTERS_OR_FREQ=float -DORIG_DTYPE_CENTERS_OR_FREQ=DT_FLOAT -DFORMAT_CENTERS_OR_FREQ=FORMAT_ND -DDTYPE_OUT=float -DORIG_DTYPE_OUT=DT_FLOAT -DFORMAT_OUT=FORMAT_ND"
MLLVM="-mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 -mllvm -cce-aicore-record-overflow=false -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false"
mkdir -p /root/daxis_manual
echo "=== E: 模板类+__aicore__成员+kernel实例化 ==="
$AS/bin/bisheng -c -O3 $DTYPE $INC --cce-auto-sync -mllvm -api-deps-filter --cce-disable-kernel-global-attr-check -include$AS/x86_64-linux/include/version/asc_devkit_version.h -DASCENDC_TPL_KERNEL -DASCENDC_DUMP=0 -DONE_CORE_DUMP_SIZE=1048576 -DL2_CACHE_HINT --cce-aicore-arch=dav-c220-vec --cce-aicore-only $MLLVM -std=c++17 /mnt/c/Users/Designer/Coze/Drive/编程专家/rbf_envelope/d_axis_skeleton/mtest_e.cpp -o /root/daxis_manual/e.o 2>&1 | tail -6
echo "E_EXIT=${PIPESTATUS[0]}"
