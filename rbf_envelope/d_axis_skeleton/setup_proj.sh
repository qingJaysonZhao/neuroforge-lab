#!/bin/bash
# D轴 cmake 工程搭建：模板拷贝+源文件放置
set -e
SKEL='/mnt/c/Users/Designer/Coze/Drive/编程专家/rbf_envelope/d_axis_skeleton/csrc/npu/rbf_envelope'
PROJ=/root/daxis_proj
rm -rf "$PROJ"
cp -r /usr/local/Ascend/cann-9.0.0/tools/new_op_project_template/custom_op "$PROJ"
mkdir -p "$PROJ/op_kernel/arch22" "$PROJ/op_kernel/common"
cp "$SKEL"/op_kernel/arch22/* "$PROJ/op_kernel/arch22/"
cp "$SKEL"/op_kernel/common/* "$PROJ/op_kernel/common/"
cp "$SKEL"/op_host/* "$PROJ/op_host/"
echo '--- 工程源文件 ---'
find "$PROJ" -type f \( -name '*.cpp' -o -name '*.h' \) | sort
echo '--- op_kernel ---'
ls "$PROJ/op_kernel/" "$PROJ/op_kernel/arch22/" "$PROJ/op_kernel/common/"
echo SETUP_OK
