#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fix_daxis_v2.py — rbf D 轴 arch22.cpp 自包含修复补丁（云端固化版，桌面端 WSL 执行）

根因（已实证破案）：
  L389-390 重复 `if constexpr (DTYPE == 0) {`（R9 重构替换偏差）
  → 类定义少 1 个 `}` → L485 的 `}` 实际关闭类
  → 成员声明段（pipe_/E_/K_ 等 L442-484）被吞进 CopyOut 函数体
  → 19 个 undeclared；-ferror-limit=20 掐掉后续所有错误

修复清单（P1-P8）：
  P1  include kernel_tiling/kernel_tiling.h（REGISTER_TILING_DEFAULT/GET_TILING_DATA_WITH_STRUCT 所在）
  P2  删除重复 if constexpr 行（根因）
  P3  从备份恢复 LoadCentersOnce + CopyIn 定义（R7 误删），清理旧 event 引用，CopyIn 补 SetFlag(MTE2_V)
  P4  using rbf_common::AlignUp32（E7 实证缺失）
  P5  reinterpret_cast<__gm__ T*> → (__gm__ T*) C 风格（官方范式，E4 实证 reinterpret_cast not allowed）
  P7  RBF_DEF_KERNEL 官方化：去 __attribute__((aiv)) 前缀 + REGISTER_TILING_DEFAULT
      + GET_TILING_DATA_WITH_STRUCT（替代非法 reinterpret_cast<const TilingData*>(tiling)）
  P8  event 同步链重构：evMte2S_/evSMte3_/evMte3S_（MTE2_S/S_MTE3/MTE3_S，向量链下错误）
      → evMte2V_(MTE2_V)/evVS_(V_S)/evVMte3_(V_MTE3)/evMte3S_(MTE3_S) 四对
      Compute 开头 Wait(MTE2_V)；GetValue 循环前 Set+Wait(V_S)；
      Compute 末(Free 后) Set(V_MTE3)；CopyOut DeQue 后 Wait(V_MTE3)；CopyOut 内 MTE3_S 对保留
校验：patch 前/后括号平衡、旧 event 引用清零、幂等可重跑。

用法（桌面端 WSL）：
  cp fix_daxis_v2.py /root/ && wsl bash /root/fix_daxis_v2.py
  （或 apply_and_build.sh 一条龙）
"""
import re, sys, os, shutil, datetime

TARGET = "/root/daxis_proj/op_kernel/arch22/rbf_envelope_arch22.cpp"
BACKUP = "/root/daxis_backup_20261218_234303_arch22.cpp.bak"

def die(msg):
    print(f"[FIX-FAIL] {msg}")
    sys.exit(1)

def read_file(p):
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

def write_file(p, t):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(t)

# ---------- 括号平衡 ----------
def brace_depth(t):
    depth = 0; line = 1; neg = []
    in_str = None; esc = False; in_line_comment = False; in_block_comment = False
    i = 0; n = len(t)
    while i < n:
        c = t[i]
        if c == "\n":
            line += 1; in_line_comment = False; in_str = None
        elif in_line_comment:
            pass
        elif in_block_comment:
            if c == "*" and i+1 < n and t[i+1] == "/":
                in_block_comment = False; i += 1
        elif in_str:
            if esc: esc = False
            elif c == "\\": esc = True
            elif c == in_str: in_str = None
        else:
            if c == "/" and i+1 < n and t[i+1] == "/": in_line_comment = True
            elif c == "/" and i+1 < n and t[i+1] == "*": in_block_comment = True; i += 1
            elif c in "\"'": in_str = c
            elif c == "{": depth += 1
            elif c == "}":
                depth -= 1
                if depth < 0: neg.append(line)
        i += 1
    return depth, neg, line

# ---------- 补丁器 ----------
patches_done = []
text = None

def apply(name, old, new, count=1, optional=False):
    """精确锚点替换；幂等（已应用则跳过）；锚点数量不符则 die。"""
    global text
    n = text.count(old)
    if n == count:
        text = text.replace(old, new, count)
        patches_done.append(name)
        print(f"[OK]   {name}")
        return True
    if n == 0 and new in text:
        patches_done.append(name + "(idem)")
        print(f"[SKIP] {name} (already applied)")
        return True
    if n == 0 and optional:
        print(f"[SKIP] {name} (anchor absent, optional)")
        return False
    die(f"{name}: anchor matched {n}x (expected {count}); anchor={old[:80]!r}")

def apply_re(name, pat, repl, must=1):
    """正则替换；must=None 表示 0 次也放行（幂等检查由调用方负责）。"""
    global text
    matches = pat.findall(text)
    if must is not None and len(matches) != must:
        die(f"{name}: regex matched {len(matches)}x (expected {must}); pat={pat.pattern[:80]!r}")
    if not matches:
        print(f"[SKIP] {name} (no match)")
        return False
    text = pat.sub(repl, text)
    patches_done.append(name)
    print(f"[OK]   {name} ({len(matches)} site(s))")
    return True

# ---------- 备份函数提取 ----------
def extract_func(bak, sig):
    i = bak.find(sig)
    if i < 0: die(f"backup: signature not found: {sig!r}")
    j = bak.find("{", i)
    if j < 0: die(f"backup: no brace after {sig!r}")
    depth = 0; k = j
    while k < len(bak):
        c = bak[k]
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = k + 1
                while end < len(bak) and bak[end] in " \t\r":
                    end += 1
                if end < len(bak) and bak[end] == "\n": end += 1
                return bak[i:end]
        k += 1
    die(f"backup: unbalanced function body for {sig!r}")

def strip_events(s):
    s = re.sub(r"[ \t]*SetFlag<[^>]*>\([^;]*\);[ \t]*\r?\n", "", s)
    s = re.sub(r"[ \t]*WaitFlag<[^>]*>\([^;]*\);[ \t]*\r?\n", "", s)
    return s

# ================= 主流程 =================
def main():
    global text
    if not os.path.exists(TARGET): die(f"target missing: {TARGET}")
    if not os.path.exists(BACKUP): die(f"backup missing: {BACKUP}")

    text = read_file(TARGET)
    orig_text = text

    # 运行时备份（每次执行独立快照，仅当内容有变化时才落盘）
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    d0, neg0, _ = brace_depth(text)
    print(f"[pre ] brace depth={d0} neg_lines={neg0[:5]} total_lines={text.count(chr(10))+1}")
    if d0 != 0:
        print("[pre ] NOTE: file already imbalanced (expected if dup-line present)")

    # ---- P1 include ----
    apply("P1 kernel_tiling.h include",
          '#include "kernel_operator.h"',
          '#include "kernel_operator.h"\n#include "kernel_tiling/kernel_tiling.h"')

    # ---- P2 重复行（根因）----
    n_dup = len(re.findall(r"if constexpr \(DTYPE == 0\) \{\n[ \t]*if constexpr \(DTYPE == 0\) \{", text))
    if n_dup == 1:
        text = re.sub(r"(if constexpr \(DTYPE == 0\) \{)\n[ \t]*if constexpr \(DTYPE == 0\) \{", r"\1", text)
        patches_done.append("P2 dup-line removal")
        print("[OK]   P2 dup-line removal")
    elif "if constexpr (DTYPE == 0) {" in text:
        d_check, _, _ = brace_depth(text)
        if d_check == 0:
            print("[SKIP] P2 (no dup line; file balanced)")
        else:
            die("P2: dup line absent but braces imbalanced — manual inspection needed")
    else:
        die("P2: 'if constexpr (DTYPE == 0) {' not found at all")

    # ---- P3 恢复 LoadCentersOnce + CopyIn ----
    bak = read_file(BACKUP)
    lc = strip_events(extract_func(bak, "__aicore__ inline void LoadCentersOnce("))
    ci = strip_events(extract_func(bak, "__aicore__ inline void CopyIn("))
    # CopyIn：EnQue 前补 SetFlag(MTE2_V)
    if "SetFlag<HardEvent::MTE2_V>(evMte2V_);" not in ci:
        if "distQueue_.EnQue(" not in ci:
            die("P3: backup CopyIn has no distQueue_.EnQue — inspect backup")
        ci = re.sub(r"([ \t]*)distQueue_\.EnQue\(",
                    r"\1SetFlag<HardEvent::MTE2_V>(evMte2V_);\n\1distQueue_.EnQue(",
                    ci, count=1)
    compute_anchor = "    __aicore__ inline void Compute(uint32_t rows)"
    if compute_anchor not in text:
        m = re.search(r"[ \t]*__aicore__ inline void Compute\([^)]*\)", text)
        if not m: die("P3: Compute signature anchor not found")
        compute_anchor = m.group(0)
    if "inline void LoadCentersOnce(" in text:
        print("[SKIP] P3 (LoadCentersOnce already present)")
    else:
        apply("P3 restore LoadCentersOnce+CopyIn",
              compute_anchor,
              lc + "\n" + ci + "\n" + compute_anchor)

    # ---- P4 using rbf_common::AlignUp32 ----
    if "using rbf_common::AlignUp32;" in text:
        print("[SKIP] P4 (already present)")
    else:
        m = re.search(r"class RbfEnvelopeAivKernel", text)
        if not m: die("P4: class decl not found")
        apply("P4 using AlignUp32",
              "class RbfEnvelopeAivKernel",
              "using rbf_common::AlignUp32;\n\nclass RbfEnvelopeAivKernel")

    # ---- P5 C 风格 __gm__ 转换 ----
    pat_gm = re.compile(r"reinterpret_cast<(__gm__\s+[A-Za-z_0-9]+)\s*\*>")
    apply_re("P5 c-style __gm__ cast", pat_gm, lambda m: f"({m.group(1)} *)", must=None)
    leftover_rc = re.findall(r"reinterpret_cast<__gm__", text)
    if leftover_rc: die("P5: leftover reinterpret_cast<__gm__ remains")

    # ---- P7 宏官方化 ----
    apply("P7a drop aiv attr in RBF_DEF_KERNEL",
          "__attribute__((aiv)) __global__ __aicore__ void rbf_env_k_##SUFFIX(",
          "__global__ __aicore__ void rbf_env_k_##SUFFIX(")
    apply("P7b kernel Init uses tilingData",
          "*reinterpret_cast<const TilingData*>(tiling), &pipe);",
          "tilingData, &pipe);")
    # P7c 宏内 REGISTER + GET 插入（KERNEL_TASK_TYPE_DEFAULT 行后，保留续行语义）
    pat_7c = re.compile(r"([ \t]*KERNEL_TASK_TYPE_DEFAULT\(KERNEL_TYPE_AIV_ONLY\);)[ \t]*(\\\r?\n)?")
    cnt_7c = len(pat_7c.findall(text))
    if cnt_7c != 1:
        die(f"P7c: KERNEL_TASK_TYPE_DEFAULT matched {cnt_7c}x (expected 1, in macro)")
    def sub_7c(m):
        cont = m.group(2)
        if cont:  # 宏内：有续行
            return (m.group(1) + " \\\n"
                    "        REGISTER_TILING_DEFAULT(TilingData);"
                    "                                 \\\n"
                    "        GET_TILING_DATA_WITH_STRUCT(TilingData, tilingData, tiling);"
                    " \\")
        return m.group(0)
    text = pat_7c.sub(sub_7c, text, count=1)
    patches_done.append("P7c REGISTER+GET in macro")
    print("[OK]   P7c REGISTER+GET in macro")
    if "GET_TILING_DATA_WITH_STRUCT(TilingData, tilingData, tiling);" not in text:
        die("P7c: GET macro insertion failed")

    # ---- P8 event 链重构 ----
    # 8a 成员声明
    pat_decl = re.compile(
        r"[ \t]*event_t evMte2S_[^;]*;\n"
        r"[ \t]*event_t evSMte3_[^;]*;\n"
        r"[ \t]*event_t evMte3S_[^;]*;")
    if pat_decl.search(text):
        new_decl = (
            "    event_t evMte2V_ = static_cast<event_t>(0);\n"
            "    event_t evVS_ = static_cast<event_t>(0);\n"
            "    event_t evVMte3_ = static_cast<event_t>(0);\n"
            "    event_t evMte3S_ = static_cast<event_t>(0);")
        text = pat_decl.sub(new_decl, text, count=1)
        patches_done.append("P8a member decl")
        print("[OK]   P8a member decl")
    elif "event_t evMte2V_" in text:
        print("[SKIP] P8a (already applied)")
    else:
        die("P8a: old event member decl not found and new not present")

    # 8b AllocEventID
    pat_alloc = re.compile(r"ev\w+_\s*=\s*pipe_?->\s*AllocEventID<HardEvent::\w+>\(\);")
    allocs = pat_alloc.findall(text)
    print(f"[info] AllocEventID lines: {allocs}")
    apply_re("P8b alloc MTE2_V",
             re.compile(r"evMte2S_\s*=\s*pipe_?->\s*AllocEventID<HardEvent::MTE2_S>\(\);"),
             "evMte2V_ = pipe_->AllocEventID<HardEvent::MTE2_V>();", must=None)
    apply_re("P8b alloc V_S+V_MTE3",
             re.compile(r"evSMte3_\s*=\s*pipe_?->\s*AllocEventID<HardEvent::S_MTE3>\(\);"),
             "evVS_ = pipe_->AllocEventID<HardEvent::V_S>();\n"
             "        evVMte3_ = pipe_->AllocEventID<HardEvent::V_MTE3>();", must=None)
    # MTE3_S alloc 保留；若缺失则报错（四对必须齐全）
    if "AllocEventID<HardEvent::MTE3_S>" not in text:
        # 尝试在 V_MTE3 alloc 行后补
        m = re.search(r"evVMte3_\s*=\s*pipe_?->\s*AllocEventID<HardEvent::V_MTE3>\(\);", text)
        if not m: die("P8b: no V_MTE3 alloc anchor to append MTE3_S")
        text = text[:m.end()] + "\n        evMte3S_ = pipe_->AllocEventID<HardEvent::MTE3_S>();" + text[m.end():]
        patches_done.append("P8b alloc MTE3_S(append)")
        print("[OK]   P8b alloc MTE3_S (appended)")

    # 8c ReleaseEventID
    apply_re("P8c release MTE2_V",
             re.compile(r"pipe_?->\s*ReleaseEventID<HardEvent::MTE2_S>\(evMte2S_\);"),
             "pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2V_);", must=None)
    apply_re("P8c release V_S+V_MTE3",
             re.compile(r"pipe_?->\s*ReleaseEventID<HardEvent::S_MTE3>\(evSMte3_\);"),
             "pipe_->ReleaseEventID<HardEvent::V_S>(evVS_);\n"
             "        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evVMte3_);", must=None)
    if "ReleaseEventID<HardEvent::MTE3_S>" not in text:
        m = re.search(r"pipe_?->\s*ReleaseEventID<HardEvent::V_MTE3>\(evVMte3_\);", text)
        if not m: die("P8c: no V_MTE3 release anchor to append MTE3_S")
        text = text[:m.end()] + "\n        pipe_->ReleaseEventID<HardEvent::MTE3_S>(evMte3S_);" + text[m.end():]
        patches_done.append("P8c release MTE3_S(append)")
        print("[OK]   P8c release MTE3_S (appended)")

    # 8d-1 Compute 开头 Wait(MTE2_V)
    dq_anchor = "distQueue_.DeQue<float>()"
    if dq_anchor in text:
        m = re.search(r"([ \t]*LocalTensor<float> distBuf = distQueue_\.DeQue<float>\(\);)", text)
        if not m: die("P8d: distBuf DeQue anchor not found")
        line = m.group(1)
        if "WaitFlag<HardEvent::MTE2_V>(evMte2V_);" not in text:
            text = text.replace(line, line + "\n        WaitFlag<HardEvent::MTE2_V>(evMte2V_);", 1)
            patches_done.append("P8d-1 compute Wait(MTE2_V)")
            print("[OK]   P8d-1 compute Wait(MTE2_V)")
        else:
            print("[SKIP] P8d-1 (Wait MTE2_V present)")
    else:
        die("P8d: distQueue_.DeQue<float>() not found — inspect Compute")

    # 8d-2 GetValue 循环前 Set+Wait(V_S)
    vs_anchor = None
    for cand in [r"for \(uint32_t e = tileStartE_; e < tileEndE_; \+\+e\) \{",
                 r"for \(\w+ e = tile\w*;[^{]*\{"]:
        mm = re.search(cand, text)
        if mm: vs_anchor = mm.group(0); break
    if not vs_anchor: die("P8d: e-loop anchor not found")
    if "SetFlag<HardEvent::V_S>(evVS_);" not in text:
        text = text.replace(vs_anchor,
            "PipeBarrier<PIPE_V>();\n"
            "        SetFlag<HardEvent::V_S>(evVS_);\n"
            "        WaitFlag<HardEvent::V_S>(evVS_);\n        "
            + vs_anchor, 1)
        patches_done.append("P8d-2 V_S pair before GetValue loop")
        print("[OK]   P8d-2 V_S pair")
    else:
        print("[SKIP] P8d-2 (V_S pair present)")

    # 8d-3 Compute 末（Free 后）Set(V_MTE3)
    if "SetFlag<HardEvent::V_MTE3>(evVMte3_);" not in text:
        ft = "distQueue_.FreeTensor(distBuf);"
        if text.count(ft) != 1: die(f"P8d: FreeTensor(distBuf) matched {text.count(ft)}x (expected 1)")
        text = text.replace(ft, ft + "\n        SetFlag<HardEvent::V_MTE3>(evVMte3_);", 1)
        patches_done.append("P8d-3 Set(V_MTE3) after Free")
        print("[OK]   P8d-3 Set(V_MTE3)")
    else:
        print("[SKIP] P8d-3 (V_MTE3 set present)")

    # 8d-4 CopyOut DeQue 后 Wait(V_MTE3)
    m = re.search(r"([ \t]*LocalTensor<float> outBuf = outQueue_\.DeQue<float>\(\);)", text)
    if not m: die("P8d: outBuf DeQue anchor not found")
    if "WaitFlag<HardEvent::V_MTE3>(evVMte3_);" not in text:
        text = text.replace(m.group(1), m.group(1) + "\n        WaitFlag<HardEvent::V_MTE3>(evVMte3_);", 1)
        patches_done.append("P8d-4 CopyOut Wait(V_MTE3)")
        print("[OK]   P8d-4 CopyOut Wait(V_MTE3)")
    else:
        print("[SKIP] P8d-4 (Wait V_MTE3 present)")

    # 8e CopyOut 内 MTE3_S 对必须存在
    if "SetFlag<HardEvent::MTE3_S>(evMte3S_);" not in text:
        die("P8e: CopyOut MTE3_S SetFlag missing — inspect CopyOut")
    if "WaitFlag<HardEvent::MTE3_S>(evMte3S_);" not in text:
        die("P8e: CopyOut MTE3_S WaitFlag missing — inspect CopyOut")
    print("[OK]   P8e MTE3_S pair verified")

    # 8f 旧 event 引用清零
    leftover_ev = re.findall(r"evMte2S_|evSMte3_", text)
    if leftover_ev: die(f"P8f: leftover old event refs x{len(leftover_ev)}")
    print("[OK]   P8f no leftover old event refs")

    # ---- 终校验 ----
    d1, neg1, tl = brace_depth(text)
    print(f"[post] brace depth={d1} neg_lines={neg1[:5]} total_lines={tl}")
    if d1 != 0 or neg1: die("post: brace imbalance after patching")

    # 关键产物自检
    for token in ["GET_TILING_DATA_WITH_STRUCT", "REGISTER_TILING_DEFAULT",
                  "kernel_tiling/kernel_tiling.h", "using rbf_common::AlignUp32",
                  "LoadCentersOnce(", "inline void CopyIn("]:
        if token not in text: die(f"post: expected token missing: {token}")
    print("[OK]   post key-token check passed")

    # ---- 落盘 ----
    if text != orig_text:
        snap = TARGET + f".pre_fix2_{ts}.bak"
        shutil.copyfile(TARGET, snap)
        write_file(TARGET, text)
        print(f"[SNAP] original saved: {snap}")
        print(f"[FIX-DONE] patches: {patches_done}")
        print(f"[FIX-DONE] delta lines: {text.count(chr(10))+1 - (orig_text.count(chr(10))+1):+d}")
    else:
        print("[FIX-DONE] no changes (all idempotent)")

if __name__ == "__main__":
    main()
