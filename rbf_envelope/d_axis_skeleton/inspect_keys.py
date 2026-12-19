import json, glob, os
f = sorted(glob.glob('/root/daxis_proj/build_out/op_kernel/RbfEnvelopeOpDef_ascend910b/bin_param/*.json'))[0]
d = json.load(open(f))
print(json.dumps(d, indent=1)[:3000])
