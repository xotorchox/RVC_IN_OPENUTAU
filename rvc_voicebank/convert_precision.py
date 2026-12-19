"""Create FP16 / INT8 variants of the RVC_LanFeng DiffSinger voicebank.

Usage:
  python scripts/convert_precision.py --precision fp16
  python scripts/convert_precision.py --precision int8

The source voicebank (voicebanks/RVC_LanFeng) is left untouched.
"""
import argparse
import os
import re
import shutil
import sys
import time
from collections import deque

import onnx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "rvc_voicebank"))

MODEL_FILES = [
    "acoustic.onnx",
    os.path.join("dsdur", "linguistic.onnx"),
    os.path.join("dsdur", "dur.onnx"),
    os.path.join("dsvocoder", "model.onnx"),
]


def topo_sort(graph):
    """Kahn topological sort; the ORT fp16 converter can append Cast nodes out of order."""
    nodes = list(graph.node)
    out_to_node = {}
    for idx, n in enumerate(nodes):
        for o in n.output:
            if o:
                out_to_node[o] = idx
    indeg = [0] * len(nodes)
    users = [[] for _ in nodes]
    for idx, n in enumerate(nodes):
        seen = set()
        for inp in n.input:
            if not inp:
                continue
            j = out_to_node.get(inp)
            if j is not None and j != idx and j not in seen:
                seen.add(j)
                indeg[idx] += 1
                users[j].append(idx)
    q = deque(i for i in range(len(nodes)) if indeg[i] == 0)
    order = []
    while q:
        i = q.popleft()
        order.append(i)
        for u in users[i]:
            indeg[u] -= 1
            if indeg[u] == 0:
                q.append(u)
    if len(order) != len(nodes):
        raise RuntimeError("graph has a cycle; cannot topologically sort")
    new_nodes = [nodes[i] for i in order]
    del graph.node[:]
    graph.node.extend(new_nodes)


def convert_fp16(src, dst):
    """Weight-only FP16: large float weights stored as float16, Cast to float32 for CPU compute.

    Full FP16 compute is not usable on ORT CPU EP here (ScatterND/TopK/elementwise fp16 kernels
    are missing), so all ops stay FP32 while the large weight tensors (acoustic/backbone/KNN index)
    take half the disk space.  Small scalar constants stay FP32 to avoid eps underflow.
    """
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(src)
    graph = model.graph
    new_inits = []
    casts = []
    uses = {}
    converted = 0
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= 256:
                half = np.asarray(arr).astype(np.float16)
                h_name = init.name + "__fp16"
                f_name = init.name + "__fp32"
                new_inits.append(numpy_helper.from_array(half, h_name))
                casts.append(helper.make_node("Cast", [h_name], [f_name], name="cast_" + init.name, to=TensorProto.FLOAT))
                uses[init.name] = f_name
                converted += 1
                continue
        new_inits.append(init)
    for n in graph.node:
        for i, inp in enumerate(n.input):
            if inp in uses:
                n.input[i] = uses[inp]
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + existing)
    topo_sort(graph)
    onnx.save(model, dst)
    onnx.checker.check_model(dst)
    print(f"    fp16 weights={converted}, casts={len(casts)}")


def convert_int8_weight_only(src, dst):
    """Weight-only symmetric INT8: large float weights stored int8 (+scale), dequantized to float32.

    OpenUtau's bundled ORT 1.23 DirectML package CPU EP has no ConvInteger kernel, so op-level
    dynamic quantization breaks in the real app.  Storing weights as int8 + Cast/Mul keeps every
    compute op standard float32 and works in unmodified OpenUtau; KNN index is stored once.
    """
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(src)
    graph = model.graph
    new_inits = []
    deq_nodes = []
    uses = {}
    converted = 0
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = np.asarray(numpy_helper.to_array(init))
            if arr.size >= 256 and arr.ndim >= 1:
                flat2 = arr.reshape(arr.shape[0], -1) if arr.ndim >= 2 else arr.reshape(1, -1)
                if arr.ndim >= 2:
                    s = np.max(np.abs(flat2), axis=1).astype(np.float32) / 127.0
                    s = np.maximum(s, np.float32(1e-12))
                    q = np.rint(flat2 / s[:, None]).clip(-127, 127).astype(np.int8).reshape(arr.shape)
                    scale = s.reshape((arr.shape[0],) + (1,) * (arr.ndim - 1)).astype(np.float32)
                else:
                    s = np.float32(max(float(np.max(np.abs(flat2))), 1e-12) / 127.0)
                    q = np.rint(flat2 / s).clip(-127, 127).astype(np.int8).reshape(arr.shape)
                    scale = np.array(s, dtype=np.float32)
                q_name = init.name + "__int8"
                s_name = init.name + "__scale"
                out_name = init.name + "__deq"
                new_inits.append(numpy_helper.from_array(q, q_name))
                new_inits.append(numpy_helper.from_array(scale, s_name))
                deq_nodes.append(helper.make_node("Cast", [q_name], [init.name + "__f32"], name="deq_cast_" + init.name, to=TensorProto.FLOAT))
                deq_nodes.append(helper.make_node("Mul", [init.name + "__f32", s_name], [out_name], name="deq_mul_" + init.name))
                uses[init.name] = out_name
                converted += 1
                continue
        new_inits.append(init)
    for n in graph.node:
        for i, inp in enumerate(n.input):
            if inp in uses:
                n.input[i] = uses[inp]
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(deq_nodes + existing)
    topo_sort(graph)
    onnx.save(model, dst)
    onnx.checker.check_model(dst)
    print(f"    int8 weights={converted}, dequant nodes={len(deq_nodes)}")


def update_character_files(out_dir, suffix, precision):
    txt = os.path.join(out_dir, "character.txt")
    with open(txt, encoding="utf-8") as f:
        lines = f.read().splitlines()
    base_name = ""
    for l in lines:
        if l.startswith("name="):
            base_name = re.sub(r" \[(?:FP16|INT8)\]$", "", l[len("name="):])
            break
    lines = [f"name={base_name}{suffix}" if l.startswith("name=") else l for l in lines]
    with open(txt, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    yml = os.path.join(out_dir, "character.yaml")
    with open(yml, encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"^name:\s*(.*)$", text, flags=re.M)
    yaml_base_name = re.sub(r" \[(?:FP16|INT8)\]$", "", m.group(1).strip()) if m else base_name
    text = re.sub(r"^name:.*$", f"name: {yaml_base_name}{suffix}", text, count=1, flags=re.M)
    with open(yml, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def suffix_default(precision):
    return {"fp16": " [FP16]", "int8": " [INT8]"}[precision]


def convert_voicebank(src, out, precision, suffix=None, only="", log=print):
    """Convert a FP32 voicebank directory into an FP16 or INT8 variant."""
    if precision not in ("fp16", "int8"):
        raise ValueError(f"unsupported precision: {precision}")
    src = os.path.abspath(src)
    out = os.path.abspath(out)
    if src == out:
        raise ValueError("--out must differ from --src")
    if not os.path.isdir(src):
        raise FileNotFoundError(f"source voicebank not found: {src}")
    if suffix is None:
        suffix = suffix_default(precision)
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(src, out)
    update_character_files(out, suffix, precision)

    only_set = {x.strip().replace("\\", "/") for x in (only or "").split(",") if x.strip()}
    for rel in MODEL_FILES:
        rel_norm = rel.replace("\\", "/")
        if only_set and rel_norm not in only_set:
            continue
        sp = os.path.join(src, rel)
        dp = os.path.join(out, rel)
        t0 = time.time()
        if precision == "fp16":
            convert_fp16(sp, dp)
        else:
            convert_int8_weight_only(sp, dp)
        log(f"[{precision}] {rel_norm}: {os.path.getsize(sp)/1e6:.2f}MB -> {os.path.getsize(dp)/1e6:.2f}MB ({time.time()-t0:.1f}s)")

    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(out) for f in fs)
    log(f"out={out} total={total/1e6:.2f}MB")
    return out


def main():
    ap = argparse.ArgumentParser(description="将 FP32 音库转换为 FP16 / INT8 版本")
    ap.add_argument("--precision", choices=["fp16", "int8"], required=True)
    ap.add_argument("--src", default=os.path.join(ROOT, "output", "RVC_Voicebank"))
    ap.add_argument("--out", default="")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--only", default="", help="comma list of relative model paths (optional)")
    args = ap.parse_args()

    precision = args.precision
    out = args.out or os.path.join(ROOT, "output", "RVC_Voicebank_" + precision.upper())
    suffix = args.suffix if args.suffix else suffix_default(precision)
    convert_voicebank(args.src, out, precision, suffix=suffix, only=args.only)


if __name__ == "__main__":
    main()