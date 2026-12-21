"""Build an OpenUtau DiffSinger-compatible voicebank that wraps UtaiSynthesizer's
score2cv + RVC ONNX models.  No training and no modification of OpenUtau sources.

Output voicebank layout:
  voicebanks/RVC_LanFeng/
    character.txt, character.yaml, dsconfig.yaml, phonemes.txt
    dsdur/{dsconfig.yaml, phonemes.txt, dsdict-ja.yaml, linguistic.onnx, dur.onnx}
    dsvocoder/{vocoder.yaml, model.onnx}
    acoustic.onnx
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import utai_g2p  # noqa: E402

UTAI_MODELS = os.path.join(ROOT, "models", "utai")
UTAI_DICTS = os.path.join(ROOT, "data", "utai", "dictionaries")
UTAI_INF = os.path.join(ROOT, "data", "utai", "inference")
SCORE2CV = os.path.join(UTAI_MODELS, "auxiliary", "score2cv_768.onnx")
RVC_ONNX = os.path.join(ROOT, "models", "rvc", "model.onnx")
RVC_INDEX = os.path.join(ROOT, "models", "rvc", "model.npy")
RVC_AVATAR = ""
RVC_PORTRAIT = ""
PRIORS_RS = os.path.join(UTAI_INF, "score2cv_dur_priors.rs")
NOTICE_SRC = os.path.join(ROOT, "NOTICE-UtaiSynthesizer.md")
OPENUTAU_G2P = os.path.join(ROOT, "data", "openutau", "g2p-arpabet-plus.zip")

LANGUAGES = ["ja", "zh", "en", "es", "fr", "de", "ko"]
LANGUAGE_DICT_FILES = {
    "ja": "dsdict-ja.yaml",
    "zh": "dsdict-zh.yaml",
    "en": "dsdict-en.yaml",
    "es": "dsdict-es.yaml",
    "fr": "dsdict-fr-millefeuille.yaml",
    "de": "dsdict-de.yaml",
    "ko": "dsdict-ko.yaml",
}
LANGUAGE_PHONEMIZERS = {
    "ja": "OpenUtau.Core.DiffSinger.DiffSingerJapanesePhonemizer",
    "zh": "OpenUtau.Core.DiffSinger.DiffSingerChinesePhonemizer",
    "en": "OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer",
    "es": "OpenUtau.Core.DiffSinger.DiffSingerSpanishPhonemizer",
    "fr": "OpenUtau.Core.DiffSinger.DiffSingerFrenchMillfeuillePhonemizer",
    "de": "OpenUtau.Core.DiffSinger.DiffSingerGermanPhonemizer",
    "ko": "OpenUtau.Core.DiffSinger.DiffSingerKoreanG2PPhonemizer",
}

VOCAB_SIZE = 210
SP_ID = 3
AP_ID = 4
SPEAKER_ID = 49
LANG_ID = 2
FRAME_MS = 20.0
SAMPLE_RATE = 40000
HOP_SIZE = 800
# OpenUtau's export/playback timeline is fixed at 44.1 kHz.  Hosts up to 0.1.568
# do not resample 40 kHz DiffSinger vocoder output, which makes 40k samples play
# ~1.7 semitones sharp and compress each phrase.  Emit 44.1 kHz from the vocoder
# graph itself so both old and new OpenUtau versions get correct pitch/timing.
OUT_SAMPLE_RATE = 44100
OUT_HOP_SIZE = 882  # 20 ms at 44.1 kHz, same frame rate as 800 @ 40 kHz
AUX_CHANNELS = 3  # rest_mask, voiceless_zero_mask, voiceless_emphasis_flag
MEL_OUT_CHANNELS = 768 + AUX_CHANNELS


# ---------------------------------------------------------------------------------------------
# phone tables
# ---------------------------------------------------------------------------------------------
def is_voiceless_phone(p: str) -> bool:
    if "\u0325" in p:  # devoiced vowels
        return True
    return bool(p) and p[0] in set("ptkcqʈʔfsʃɕçxhʂɸθ")


def is_nucleus_phone(p: str) -> bool:
    if p in ("SP", "AP", "PAD", "BOS", "EOS"):
        return False
    if "\u0329" in p:
        return True
    return bool(p) and p[0] in set("aeiouyɯɛɔɪʊɐəɤæʌɑøœʉɵɨʏɝ")


def parse_priors():
    txt = open(PRIORS_RS, encoding="utf-8").read()
    pat = re.compile(
        r'\("((?:[^"\\]|\\.)*)",\s*\[(\d+),\s*(\d+),\s*(\d+)\],\s*'
        r'\[(\d+),\s*(\d+),\s*(\d+)\],\s*\[(\d+),\s*(\d+),\s*(\d+)\]\)'
    )
    out = {}
    for m in pat.finditer(txt):
        tok = m.group(1).encode("utf-8").decode("unicode_escape")
        onset = [int(m.group(i)) for i in (2, 3, 4)]
        zero = [int(m.group(i)) for i in (8, 9, 10)]
        out[tok] = (onset, zero)
    return out


def build_luts(vocab):
    assert len(vocab) == VOCAB_SIZE
    priors = parse_priors()
    cons = np.zeros(VOCAB_SIZE, dtype=np.int64)
    nucleus = np.zeros(VOCAB_SIZE, dtype=np.int64)
    voiceless = np.zeros(VOCAB_SIZE, dtype=np.int64)
    onset = np.zeros((3, VOCAB_SIZE), dtype=np.int64)
    zero = np.zeros((3, VOCAB_SIZE), dtype=np.int64)
    for i, p in enumerate(vocab):
        rest = p in ("SP", "AP", "PAD", "BOS", "EOS")
        nucleus[i] = 0 if rest else int(is_nucleus_phone(p))
        cons[i] = 0 if (rest or nucleus[i]) else 1
        voiceless[i] = int(is_voiceless_phone(p))
        if p in priors:
            o, z = priors[p]
            onset[:, i] = o
            zero[:, i] = z
        else:
            onset[:, i] = 4  # ONSET_TARGET_FALLBACK
            zero[:, i] = 0
    return dict(cons=cons, nucleus=nucleus, voiceless=voiceless, onset=onset, zero=zero, priors=priors)


# ---------------------------------------------------------------------------------------------
# tiny ONNX graph builder helpers
# ---------------------------------------------------------------------------------------------
class G:
    def __init__(self):
        self.nodes = []
        self.inits = []
        self._c = 0
        self._inits_seen = set()

    def name(self, p="t"):
        self._c += 1
        return f"{p}_{self._c}"

    def init(self, name, arr, dtype=None):
        if name in self._inits_seen:
            return name
        self._inits_seen.add(name)
        arr = np.asarray(arr)
        if dtype is not None:
            arr = arr.astype(dtype)
        self.inits.append(numpy_helper.from_array(arr, name))
        return name

    def node(self, op, ins, outs=None, **attrs):
        multi = outs is not None and not isinstance(outs, str) and len(outs) > 1
        if outs is None:
            outs = [self.name(op.lower())]
        elif isinstance(outs, str):
            outs = [outs]
        self.nodes.append(helper.make_node(op, ins, outs, **attrs))
        return list(outs) if multi else outs[0]

    # convenience wrappers ---------------------------------------------------------------
    def i64(self, v):
        return self.init(self.name("i64"), np.array(v, dtype=np.int64))

    def f32(self, v):
        return self.init(self.name("f32"), np.array(v, dtype=np.float32))

    def add(self, a, b, out=None):
        return self.node("Add", [a, b], out)

    def sub(self, a, b, out=None):
        return self.node("Sub", [a, b], out)

    def mul(self, a, b, out=None):
        return self.node("Mul", [a, b], out)

    def div(self, a, b, out=None):
        return self.node("Div", [a, b], out)

    def cast(self, x, dtype, out=None):
        return self.node("Cast", [x], out, to=dtype)

    def reshape(self, x, shape, out=None):
        return self.node("Reshape", [x, shape], out)

    def unsqueeze(self, x, axes, out=None):
        if isinstance(axes, int):
            axes = [axes]
        ax = self.i64(np.array(axes, dtype=np.int64))
        return self.node("Unsqueeze", [x, ax], out)

    def squeeze(self, x, axes=None, out=None):
        if axes is None:
            return self.node("Squeeze", [x], out)
        if isinstance(axes, int):
            axes = [axes]
        ax = self.i64(np.array(axes, dtype=np.int64))
        return self.node("Squeeze", [x, ax], out)

    def slice1(self, x, start, end, axis, out=None):
        st = self.i64(np.array([start], dtype=np.int64))
        en = self.i64(np.array([end], dtype=np.int64))
        ax = self.i64(np.array([axis], dtype=np.int64))
        return self.node("Slice", [x, st, en, ax], out)

    def gather(self, x, idx, axis=0, out=None):
        return self.node("Gather", [x, idx], out, axis=axis)

    def concat(self, xs, axis=0, out=None):
        return self.node("Concat", xs, out, axis=axis)

    def reduce_sum(self, x, axes, keepdims=0, out=None):
        if isinstance(axes, int):
            axes = [axes]
        ax = self.i64(np.array(axes, dtype=np.int64))
        return self.node("ReduceSum", [x, ax], out, keepdims=keepdims)

    def scalar_dim(self, x, axis):
        sh = self.node("Shape", [x])
        sl = self.slice1(sh, axis, axis + 1, 0)
        return self.squeeze(sl, [0])

    def expand_to(self, x, shape, out=None):
        return self.node("Expand", [x, shape], out)


def make_model(g: G, inputs, outputs, name, opset=17, ir_version=8):
    graph = helper.make_graph(g.nodes, name, inputs, outputs, initializer=g.inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = ir_version
    return model


def clone_graph_nodes(src_model, rename_inputs=None):
    """Return (nodes, initializers, output_names) copied from a loaded ModelProto."""
    rename_inputs = rename_inputs or {}
    nodes = []
    for n in src_model.graph.node:
        nn = onnx.NodeProto()
        nn.CopyFrom(n)
        for i, inp in enumerate(nn.input):
            if inp in rename_inputs:
                nn.input[i] = rename_inputs[inp]
        nodes.append(nn)
    inits = []
    for init in src_model.graph.initializer:
        ni = onnx.TensorProto()
        ni.CopyFrom(init)
        inits.append(ni)
    return nodes, inits, [o.name for o in src_model.graph.output]


# ---------------------------------------------------------------------------------------------
# shared group helper: gid per token from word_div; gspan / next gspan
# ---------------------------------------------------------------------------------------------
def emit_group_info(g: G, n_tokens_tensor, word_div_flat, word_dur_flat, prefix="grp"):
    """n_tokens_tensor: int64 [1,N] (only used for its shape).
    word_div_flat: int64 [W]; word_dur_flat: int64 [W].
    Returns dict with gid [N], gspan [N], gspan_next [N], next_idx [N], w0 scalar."""
    N0 = g.scalar_dim(n_tokens_tensor, 1)
    one = g.i64(1)
    zero = g.i64(0)
    idx_t = g.node("Range", [zero, N0, one])  # [N]
    cum = g.node("CumSum", [word_div_flat, g.i64(0)])  # [W]
    starts = g.sub(cum, word_div_flat)
    starts_exp = g.unsqueeze(starts, 1)  # [W,1]
    t_exp = g.unsqueeze(idx_t, 0)  # [1,N]
    le = g.node("LessOrEqual", [starts_exp, t_exp])  # [W,N] bool
    le_i = g.cast(le, TensorProto.INT64)
    cnt = g.reduce_sum(le_i, [0], keepdims=0)  # [N]
    gid = g.sub(cnt, one, out=f"{prefix}_gid")
    gspan = g.gather(word_dur_flat, gid, axis=0)  # [N]
    W0 = g.scalar_dim(word_div_flat, 0)
    wm1 = g.sub(W0, one)
    nxt = g.node("Clip", [g.add(gid, one), zero, wm1])  # [N]
    gspan_next = g.gather(word_dur_flat, nxt, axis=0)  # [N]
    return dict(gid=gid, gspan=gspan, gspan_next=gspan_next, next_idx=nxt, N0=N0, W0=W0, starts=starts)


def bucket_from_frames(g: G, fr):
    """fr int64 tensor -> bucket int64 (0/1/2) via Where."""
    c7 = g.i64(7)
    c15 = g.i64(15)
    b0 = g.i64(0)
    b1 = g.i64(1)
    b2 = g.i64(2)
    le7 = g.node("LessOrEqual", [fr, c7])
    le15 = g.node("LessOrEqual", [fr, c15])
    w1 = g.node("Where", [le15, b1, b2])
    return g.node("Where", [le7, b0, w1])


# ---------------------------------------------------------------------------------------------
# linguistic model
# ---------------------------------------------------------------------------------------------
def build_linguistic():
    g = G()
    vi_tokens = helper.make_tensor_value_info("tokens", TensorProto.INT64, [1, "N"])
    vi_wd = helper.make_tensor_value_info("word_div", TensorProto.INT64, [1, "W"])
    vi_wdu = helper.make_tensor_value_info("word_dur", TensorProto.INT64, [1, "W"])
    tokens = vi_tokens.name
    gd = g.reshape(vi_wd.name, g.i64([-1]), "lin_wd_flat")
    gdu = g.reshape(vi_wdu.name, g.i64([-1]), "lin_wdu_flat")
    info = emit_group_info(g, tokens, gd, gdu, "lin")
    # tokens use 3 language blocks of VOCAB_SIZE: zh=0 (base), en=1, ja=2.
    # Linguistic/dur/acoustic only use the base phone id; the acoustic wrapper recovers lang.
    tok_block = g.node("Div", [tokens, g.i64(VOCAB_SIZE)], "lin_tok_block")
    tok_base = g.sub(tokens, g.mul(tok_block, g.i64(VOCAB_SIZE)), "lin_tok_base")
    tok_f = g.cast(tok_base, TensorProto.FLOAT)  # [1,N]
    span_f = g.cast(g.unsqueeze(info["gspan"], 0), TensorProto.FLOAT)  # [1,N]
    t3 = g.unsqueeze(tok_f, 2)
    s3 = g.unsqueeze(span_f, 2)
    enc = g.concat([t3, s3], axis=2, out="encoder_out")
    mask = g.node("Equal", [tokens, tokens], "x_masks")  # bool [1,N]
    m = make_model(
        g,
        [vi_tokens, vi_wd, vi_wdu],
        [
            helper.make_tensor_value_info("encoder_out", TensorProto.FLOAT, [1, "N", 2]),
            helper.make_tensor_value_info("x_masks", TensorProto.BOOL, [1, "N"]),
        ],
        "rvc_linguistic",
    )
    return m


# ---------------------------------------------------------------------------------------------
# duration model
# ---------------------------------------------------------------------------------------------
def build_dur(luts):
    g = G()
    V = VOCAB_SIZE
    l_cons = g.init("l_cons", luts["cons"], np.int64)
    l_os = g.init("l_os", luts["onset"][0], np.int64)
    l_om = g.init("l_om", luts["onset"][1], np.int64)
    l_ol = g.init("l_ol", luts["onset"][2], np.int64)
    # Phrase-phoneme group boundaries start at vowels (and SP/AP, which OpenUtau's
    # G2P dictionary marks as vowels).  This lets us rebuild gid from tokens alone:
    # OpenUtau v0.1.568 does NOT pass word_div/word_dur to the duration model.
    bnd = luts["nucleus"].copy()
    bnd[SP_ID] = 1
    bnd[AP_ID] = 1
    l_bnd = g.init("l_bnd", bnd, np.int64)

    enc_vi = helper.make_tensor_value_info("encoder_out", TensorProto.FLOAT, [1, "N", 2])
    xm_vi = helper.make_tensor_value_info("x_masks", TensorProto.BOOL, [1, "N"])
    phm_vi = helper.make_tensor_value_info("ph_midi", TensorProto.INT64, [1, "N"])
    enc = enc_vi.name

    tok_slice = g.slice1(enc, 0, 1, 2)  # [1,N,1]
    tok_f = g.squeeze(tok_slice, [2])  # [1,N]
    tokens = g.cast(g.node("Round", [tok_f]), TensorProto.INT64)  # [1,N]
    span_f = g.squeeze(g.slice1(enc, 1, 2, 2), [2])  # [1,N] float (group span, same per group)
    tokens_flat = g.reshape(tokens, g.i64([-1]), "dur_tok")
    span_flat_f = g.reshape(span_f, g.i64([-1]), "dur_span")

    N0 = g.scalar_dim(tokens, 1)
    one = g.i64(1)
    zero = g.i64(0)
    idx_tok = g.node("Range", [zero, N0, one])  # [N]
    # boundary per token: token 0 always starts group 0; otherwise vowel/SP/AP starts a new
    # group, or a tone change (ph_midi is constant per phrase-phoneme group, so a consonant-only
    # note with a different tone is also a boundary).
    tok_bnd = g.gather(l_bnd, tokens_flat, axis=0)  # [N]
    phm_flat = g.reshape(phm_vi.name, g.i64([-1]), "dur_phm")
    prev_idx = g.node("Max", [g.sub(idx_tok, one), zero])
    prev_phm = g.gather(phm_flat, prev_idx, axis=0)
    tone_changed = g.node("Not", [g.node("Equal", [phm_flat, prev_phm])])  # [N] bool
    bnd_b = g.node("Or",
        [g.node("Equal", [tok_bnd, one]),
         g.node("Or", [g.node("Equal", [idx_tok, zero]), tone_changed])])
    bnd_i = g.cast(bnd_b, TensorProto.INT64)
    gid = g.sub(g.node("CumSum", [bnd_i, g.i64(0)]), one, out="dur_gid")  # [N]

    # gspan per token is already encoder_out[:, :, 1] (the linguistic model embedded word_dur[gid]).
    # Derive next group's span: for each token j, take span of the first boundary k > j;
    # if none (last group), clamp to its own span.
    j_col = g.unsqueeze(idx_tok, 1)  # [N,1]
    k_row = g.unsqueeze(idx_tok, 0)  # [1,N]
    bnd_row = g.unsqueeze(g.node("Equal", [bnd_i, one]), 0)  # [1,N] bool
    cond = g.node("And", [g.node("Greater", [k_row, j_col]), bnd_row])  # [N,N]
    # prefer the earliest boundary: score = N - k (largest score for smallest k)
    cand = g.node("Where", [cond, g.sub(N0, k_row), zero])  # [N,N] int64
    max_idx = g.node("ArgMax", [cand], axis=1, keepdims=0)  # [N]
    has_i = g.reduce_sum(g.cast(g.node("Greater", [cand, zero]), TensorProto.INT64), [1], keepdims=0)  # [N]
    has_b = g.node("Greater", [has_i, zero])  # [N]
    next_span_f = g.gather(span_flat_f, max_idx, axis=0)  # [N]
    span_next_f = g.node("Where", [has_b, next_span_f, span_flat_f])  # [N]
    fr = g.cast(g.node("Round", [span_next_f]), TensorProto.INT64)  # [N] owner-note frames
    bucket = bucket_from_frames(g, fr)

    cons = g.gather(l_cons, tokens_flat)  # [N]
    ts = g.cast(g.gather(l_os, tokens_flat), TensorProto.FLOAT)
    tm = g.cast(g.gather(l_om, tokens_flat), TensorProto.FLOAT)
    tl = g.cast(g.gather(l_ol, tokens_flat), TensorProto.FLOAT)
    tgt0 = g.node("Where", [g.node("Equal", [bucket, g.i64(0)]), ts, tm])
    tgt_f = g.node("Where", [g.node("Equal", [bucket, g.i64(2)]), tl, tgt0])
    # short-note cap: fr <= 5 -> min(target, 2)
    tgt_c5 = g.node("Where", [g.node("LessOrEqual", [fr, g.i64(5)]), g.f32(2.0), tgt_f])
    # borrow cap (ja): min((span+1)//2, max(span-2,0))
    span_i = g.cast(g.node("Round", [span_flat_f]), TensorProto.INT64)
    half = g.div(g.add(span_i, g.i64(1)), g.i64(2))
    sm2 = g.node("Max", [g.sub(span_i, g.i64(2)), g.i64(0)])
    cap_i = g.node("Min", [half, sm2])
    tgt_cap = g.node("Min", [tgt_c5, g.cast(cap_i, TensorProto.FLOAT)])
    is_cons = g.node("Equal", [cons, g.i64(1)])
    target_eff = g.node("Where", [is_cons, tgt_cap, g.f32(0.0)])  # [N]

    # group consonant target sums via ScatterND reduction=add (index into N slots; unused tail stays 0)
    zerosN = g.node("ConstantOfShape", [g.unsqueeze(N0, 0)], value=numpy_helper.from_array(np.array([0.0], dtype=np.float32)))
    gsum = g.node("ScatterND", [zerosN, g.unsqueeze(gid, 1), target_eff], reduction="add")  # [N]
    cons_sum = g.gather(gsum, gid, axis=0)  # [N]
    carrier = g.node("Max", [g.sub(span_flat_f, cons_sum), g.f32(1.0)])
    weights = g.node("Where", [is_cons, target_eff, carrier])  # [N]
    out = g.reshape(weights, g.i64([1, -1]), "duration_frames")
    m = make_model(
        g,
        [enc_vi, xm_vi, phm_vi],
        [helper.make_tensor_value_info("duration_frames", TensorProto.FLOAT, [1, "N"])],
        "rvc_dur",
    )
    return m


# ---------------------------------------------------------------------------------------------
# acoustic model: score2cv wrapper
# ---------------------------------------------------------------------------------------------
def build_acoustic(luts):
    t0 = time.time()
    src = onnx.load(SCORE2CV)
    orig_inputs = [i.name for i in src.graph.input]
    self_frontend = bool(os.environ.get("RVCVB_FRONTEND_ONNX"))
    if self_frontend:
        expected = ["self_tokens", "self_durs", "self_f0"]
        assert set(orig_inputs) == set(expected), orig_inputs
        rename = {"self_tokens": "ac_tok_flat", "self_durs": "ac_dur_flat", "self_f0": "ac_f0_flat"}
    else:
        expected = [
            "phonemes", "note_pitch", "phone_dur", "note_dur", "note_to_phone",
            "speaker_id", "lang_id", "phone_mask", "technique",
        ]
        assert set(orig_inputs) == set(expected), orig_inputs
        rename = {n: "s2c_" + n for n in orig_inputs}
    src_nodes, src_inits, src_outputs = clone_graph_nodes(src, rename)
    print("  score2cv cloned:" if not self_frontend else "  self frontend cloned:",
          len(src_nodes), "nodes,", len(src_inits), "initializers, out", src_outputs)

    g = G()
    V = VOCAB_SIZE
    l_cons = g.init("ac_cons", luts["cons"], np.int64)
    l_vl = g.init("ac_voiceless", luts["voiceless"], np.int64)
    l_zs = g.init("ac_zero_s", luts["zero"][0], np.int64)
    l_zm = g.init("ac_zero_m", luts["zero"][1], np.int64)
    l_zl = g.init("ac_zero_l", luts["zero"][2], np.int64)

    vi_tokens = helper.make_tensor_value_info("tokens", TensorProto.INT64, [1, "N"])
    vi_dur = helper.make_tensor_value_info("durations", TensorProto.INT64, [1, "N"])
    vi_f0 = helper.make_tensor_value_info("f0", TensorProto.FLOAT, [1, "T"])
    vi_speed = helper.make_tensor_value_info("speedup", TensorProto.INT64, [1])
    tokens_in = vi_tokens.name
    dur_in = vi_dur.name
    f0_in = vi_f0.name
    speed_in = vi_speed.name

    tokens_raw = g.reshape(tokens_in, g.i64([-1]), "ac_tok_raw")  # [N]
    # Language blocks: zh=0 (base ids), en=1 (+V), ja=2 (+2V).  SP padding uses base id 3
    # (block 0), so ReduceMax gives zh=0, en=1, ja=2 for every single-language phrase.
    tok_block = g.node("Div", [tokens_raw, g.i64(V)], "ac_tok_block")  # [N]
    tokens_flat = g.sub(tokens_raw, g.mul(tok_block, g.i64(V)), "ac_tok_flat")  # [N]
    dur_flat = g.reshape(dur_in, g.i64([-1]), "ac_dur_flat")  # [N]
    N0 = g.scalar_dim(tokens_in, 1)
    T0 = g.scalar_dim(f0_in, 1)
    one = g.i64(1)
    zero = g.i64(0)
    two = g.i64(2)
    cum = g.node("CumSum", [dur_flat, g.i64(0)])  # [N] end frames
    starts = g.sub(cum, dur_flat)  # [N]

    # ---- per-frame token mapping ----
    idx_f = g.node("Range", [zero, T0, one])  # [T]
    end_exp = g.unsqueeze(cum, 1)  # [N,1]
    f_exp = g.unsqueeze(idx_f, 0)  # [1,T]
    le = g.node("LessOrEqual", [end_exp, f_exp])  # [N,T]
    frame_tok = g.reduce_sum(g.cast(le, TensorProto.INT64), [0], keepdims=0)  # [T]
    tok_fr = g.gather(tokens_flat, frame_tok, axis=0)  # [T]

    # rest mask per frame: real silence (SP) only. AP is an audible breath, not silence
    # (matches Utai score2svc rest gate behavior: SP windows gated, AP passes through).
    rest_b = g.node("Equal", [tok_fr, g.i64(SP_ID)])
    rest_f = g.cast(rest_b, TensorProto.FLOAT, "ac_rest_f")  # [T]
    air_b = g.node("Equal", [tok_fr, g.i64(AP_ID)])  # [T]
    if self_frontend:
        # self-trained frontend takes per-frame F0 (Hz), zeroed on rests / breaths
        f0_self_raw = g.reshape(f0_in, g.i64([-1]))
        keep_b = g.node("Not", [g.node("Or", [rest_b, air_b])])
        keep_f = g.cast(keep_b, TensorProto.FLOAT)
        g.mul(f0_self_raw, keep_f, "ac_f0_flat")

    # group info (word_div = 1 per token? no: we don't have word_div here; use synthetic group = per token)
    # For acoustic we only need token spans via cum/starts; word_dur array not needed.
    # ---- voiceless zero mask and emphasis flag ----
    cons_tok = g.gather(l_cons, tokens_flat, axis=0)  # [N]
    vl_tok = g.gather(l_vl, tokens_flat, axis=0)  # [N]
    # per-token span for bucket: consonant -> next token's duration; else own duration
    idx_tok = g.node("Range", [zero, N0, one])  # [N]
    nxt_phone = g.node("Min", [g.add(idx_tok, one), g.sub(N0, one)])
    span_perm = g.node("Where", [g.node("Equal", [cons_tok, one]), g.gather(dur_flat, nxt_phone, axis=0), dur_flat])
    # note: for consonant the owner's span is ideally whole note frames (cons + vowel); use next token dur
    # plus its own dur is closer to group budget: cons dur (predicted) + next vowel frame budget unknown here.
    # Use next token duration + token duration as approximation of the owner note span.
    span_perm = g.add(span_perm, g.mul(cons_tok, dur_flat))
    bucket = bucket_from_frames(g, span_perm)
    zs_l = g.cast(g.gather(l_zs, tokens_flat, axis=0), TensorProto.FLOAT)
    zm_l = g.cast(g.gather(l_zm, tokens_flat, axis=0), TensorProto.FLOAT)
    zl_l = g.cast(g.gather(l_zl, tokens_flat, axis=0), TensorProto.FLOAT)
    zmix = g.node("Where", [g.node("Equal", [bucket, g.i64(0)]), zs_l, zm_l])
    perm = g.node("Where", [g.node("Equal", [bucket, g.i64(2)]), zl_l, zmix])  # [N] float
    z_f = g.cast(g.node("Round", [g.div(g.mul(g.cast(dur_flat, TensorProto.FLOAT), perm), g.f32(1000.0))]), TensorProto.INT64)
    z_f = g.node("Min", [g.node("Max", [z_f, zero]), dur_flat])  # [N]
    z_start = g.div(g.sub(dur_flat, z_f), two)  # [N]
    local = g.sub(idx_f, g.gather(starts, frame_tok, axis=0))  # [T]
    z_fr = g.gather(z_f, frame_tok, axis=0)
    zs_fr = g.gather(z_start, frame_tok, axis=0)
    vl_fr = g.gather(vl_tok, frame_tok, axis=0)
    v_in = g.node("And", [g.node("Equal", [vl_fr, one]), g.node("GreaterOrEqual", [local, zs_fr])])
    v_in2 = g.node("And", [v_in, g.node("Less", [local, g.add(zs_fr, z_fr)])])
    # AP frames are fed to RVC with f0=0 (unvoiced, like Utai rvc_feed_100 note_hz=0),
    # but must NOT trigger the rest gate in the vocoder.
    vzero_f = g.cast(g.node("Or", [v_in2, air_b]), TensorProto.FLOAT, "ac_vzero_f")  # [T]
    emph_tok = g.node("And", [g.node("Equal", [vl_tok, one]), g.node("Equal", [cons_tok, one])])
    emph_tok_f = g.cast(emph_tok, TensorProto.FLOAT)
    emph_f0 = g.gather(emph_tok_f, frame_tok, axis=0)  # [T]
    # Encode AP frames as 2.0 in the emph aux channel so the vocoder can inject the
    # user-provided breath sample (0=normal, 1=voiceless consonant, 2=AP breath).
    emph_f = g.node("Where", [air_b, g.f32(2.0), emph_f0], "ac_emph_f")

    # ---- note_pitch from f0 (same pitch as the score) ----
    if not self_frontend:
        Tminus1 = g.sub(T0, one)
        half_dur = g.div(dur_flat, two)  # [N]
        own_sample = g.add(starts, half_dur)  # [N]
        next_dur = g.gather(dur_flat, nxt_phone, axis=0)  # [N]
        next_start = g.node("Min", [cum, Tminus1])  # [N]
        cons_sample = g.add(next_start, g.div(next_dur, two))  # [N]
        sample_idx = g.node("Where", [g.node("Equal", [cons_tok, one]), cons_sample, own_sample])
        sample_idx = g.node("Min", [g.node("Max", [sample_idx, zero]), Tminus1])  # [N]
        f0_flat = g.reshape(f0_in, g.i64([-1]))
        f0_at = g.gather(f0_flat, sample_idx, axis=0)  # [N]
        # midi = 69 + 12/ln2 * ln(f0/440)
        midi_f = g.add(g.mul(g.node("Log", [g.div(f0_at, g.f32(440.0))]), g.f32(12.0 / np.log(2.0))), g.f32(69.0))
        midi_i = g.cast(g.node("Round", [midi_f]), TensorProto.INT64)  # [N]
        rest_tok = g.node("Or", [g.node("Equal", [tokens_flat, g.i64(SP_ID)]), g.node("Equal", [tokens_flat, g.i64(AP_ID)])])
        note_pitch = g.node("Where", [rest_tok, zero, midi_i])  # [N]
        note_pitch_2d = g.reshape(note_pitch, g.i64([1, -1]), rename["note_pitch"])

        # ---- pitch-group id, note_dur, note_to_phone ----
        prev_idx = g.node("Max", [g.sub(idx_tok, one), zero])
        prev_pitch = g.gather(note_pitch, prev_idx, axis=0)
        neq = g.node("Not", [g.node("Equal", [note_pitch, prev_pitch])])
        chg = g.cast(neq, TensorProto.INT64)
        is0 = g.node("Equal", [idx_tok, zero])
        chg = g.node("Where", [is0, one, chg])  # [N]
        gidp = g.sub(g.node("CumSum", [chg, g.i64(0)]), one)  # [N]
        G0 = g.reduce_sum(chg, [0], keepdims=0)  # scalar
        zerosG = g.node("ConstantOfShape", [g.unsqueeze(G0, 0)], value=numpy_helper.from_array(np.array([0.0], dtype=np.float32)))
        group_frames = g.node("ScatterND", [zerosG, g.unsqueeze(gidp, 1), g.cast(dur_flat, TensorProto.FLOAT)], reduction="add")
        nd_f = g.gather(group_frames, gidp, axis=0)  # [N] float
        note_dur_2d = g.reshape(g.cast(nd_f, TensorProto.INT64), g.i64([1, -1]), rename["note_dur"])
        n2p_2d = g.reshape(gidp, g.i64([1, -1]), rename["note_to_phone"])

    # ---- score2cv inputs ----
    if not self_frontend:
        # phonemes / phone_dur are base phone ids (0..V-1); language is derived from the block index.
        phon_2d = g.reshape(tokens_flat, g.i64([1, -1]), rename["phonemes"])
        pdur_2d = g.reshape(dur_in, g.i64([1, -1]), rename["phone_dur"])
        spk = g.init("ac_spk", np.array([SPEAKER_ID], dtype=np.int64), np.int64)
        lang_f = g.cast(tok_block, TensorProto.FLOAT)
        lang_max = g.node("ReduceMax", [lang_f], keepdims=0)
        lang_t = g.reshape(g.cast(lang_max, TensorProto.INT64), g.i64([1]), rename["lang_id"])
        spk_t = g.node("Identity", [spk], rename["speaker_id"])
        pmask = g.node("Equal", [tokens_in, tokens_in], rename["phone_mask"])  # bool [1,N]
        sh_tok = g.node("Shape", [tokens_in])  # [2]
        d0 = g.slice1(sh_tok, 0, 1, 0)
        d1 = g.slice1(sh_tok, 1, 2, 0)
        d7 = g.i64([7])
        tshape = g.concat([d0, d1, d7], axis=0)
        tech = g.node("ConstantOfShape", [tshape], rename["technique"], value=numpy_helper.from_array(np.array([0.0], dtype=np.float32)))

    # append cloned score2cv nodes/initializers
    for ini in src_inits:
        if ini.name in g._inits_seen:
            raise RuntimeError(f"initializer name collision: {ini.name}")
    g.nodes.extend(src_nodes)
    for ini in src_inits:
        g.inits.append(ini)
        g._inits_seen.add(ini.name)
    cv_name = src_outputs[0]  # "cv"

    # ---- aux concat ----
    r3 = g.unsqueeze(g.unsqueeze(rest_f, 0), 2)  # [1,T,1]
    v3 = g.unsqueeze(g.unsqueeze(vzero_f, 0), 2)
    e3 = g.unsqueeze(g.unsqueeze(emph_f, 0), 2)
    mel = g.concat([cv_name, r3, v3, e3], axis=2, out="mel")
    m = make_model(
        g,
        [vi_tokens, vi_dur, vi_f0, vi_speed],
        [helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, "T", MEL_OUT_CHANNELS])],
        "rvc_acoustic",
    )
    print(f"  acoustic graph built in {time.time()-t0:.1f}s; nodes={len(m.graph.node)} inits={len(m.graph.initializer)}")
    return m


# ---------------------------------------------------------------------------------------------
# vocoder model: RVC wrapper with KNN index blend, pitchf, protect, rest gate, emphasis
# ---------------------------------------------------------------------------------------------
def build_vocoder(use_knn=True, index_ratio=0.75, protect=0.33, noise_scale=0.66666, knn_k=8):
    t0 = time.time()
    src = onnx.load(RVC_ONNX)
    orig_inputs = [i.name for i in src.graph.input]
    expected = ["phone", "phone_lengths", "pitch", "pitchf", "sid", "rnd"]
    assert set(orig_inputs) == set(expected), orig_inputs
    rename = {n: "rvc_" + n for n in orig_inputs}
    src_nodes, src_inits, src_outputs = clone_graph_nodes(src, rename)
    print("  rvc cloned:", len(src_nodes), "nodes,", len(src_inits), "inits, out", src_outputs)

    g = G()
    vi_mel = helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, "T", MEL_OUT_CHANNELS])
    vi_f0 = helper.make_tensor_value_info("f0", TensorProto.FLOAT, [1, "T"])
    mel_in = vi_mel.name
    f0_in = vi_f0.name

    # split mel -> cv [1,T,768], rest/vzero/emph [1,T]
    split_sizes = g.init("vc_split_sizes", np.array([768, 1, 1, 1], dtype=np.int64), np.int64)
    cv, r_s, v_s, e_s = g.node("Split", [mel_in, split_sizes], ["vc_cv", "vc_rest3", "vc_vz3", "vc_em3"], axis=2)
    rest = g.squeeze(r_s, 2, "vc_rest")  # [1,T]
    vzero = g.squeeze(v_s, 2, "vc_vz")
    emph = g.squeeze(e_s, 2, "vc_em")

    T1 = g.slice1(g.node("Shape", [f0_in]), 1, 2, 0)  # [1]
    T0 = g.squeeze(T1, 0)
    one = g.i64(1)
    zero = g.i64(0)
    two = g.i64(2)
    Tminus1 = g.sub(T0, one)
    twoT = g.mul(T0, two)
    twoT1 = g.unsqueeze(twoT, 0)  # [1] int64
    one1 = g.i64([1])

    # f0 effective: keep original pitch, zero during rest / voiceless-zero mask
    keep = g.mul(g.sub(g.f32(1.0), rest), g.sub(g.f32(1.0), vzero))
    f0_eff = g.mul(f0_in, keep)  # [1,T]

    # cv100 (2x nearest upsample) later; first KNN on 50fps cv if enabled
    if use_knn:
        V = np.load(RVC_INDEX).astype(np.float32)  # [M,768]
        M = V.shape[0]
        # Single copy of the index: Gemm(transB=1) reuses knn_V for similarity, Gather reuses it too.
        # (Old layout stored both knn_V [M,768] and knn_Vt [768,M], doubling the 183MB index.)
        V_init = g.init("knn_V", V, np.float32)
        norms = np.sum(V * V, axis=1).astype(np.float32).reshape(1, M)
        norms_init = g.init("knn_norms", norms, np.float32)
        cv2d = g.squeeze(cv, 0, "vc_cv2d")  # [T,768]
        qn = g.reduce_sum(g.mul(cv2d, cv2d), [1], keepdims=1)  # [T,1]
        sims = g.node("Gemm", [cv2d, V_init], "knn_sims", transB=1)  # [T,M] = cv2d @ V^T
        d2 = g.add(g.sub(qn, g.mul(sims, g.f32(2.0))), norms_init)  # [T,M]
        d2 = g.node("Max", [d2, g.f32(1e-9)])
        neg = g.node("Neg", [d2])
        kinit = g.init("knn_k", np.array([knn_k], dtype=np.int64), np.int64)
        vals, idxs = g.node("TopK", [neg, kinit], ["knn_vals", "knn_idx"], axis=1, largest=1, sorted=1)
        d2k = g.node("Max", [g.node("Neg", [vals]), g.f32(1e-9)])  # [T,k]
        inv = g.div(g.f32(1.0), d2k)
        w = g.mul(inv, inv)
        wsum = g.reduce_sum(w, [1], keepdims=1)
        wn = g.div(w, wsum)  # [T,k]
        vecs = g.gather(V_init, idxs, axis=0)  # [T,k,768]
        wn3 = g.unsqueeze(wn, 2)  # [T,k,1]
        retrieved = g.reduce_sum(g.mul(vecs, wn3), [1], keepdims=0)  # [T,768]
        blended = g.add(g.mul(retrieved, g.f32(index_ratio)), g.mul(cv2d, g.f32(1.0 - index_ratio)))
        cv_blend = g.unsqueeze(blended, 0)  # [1,T,768]
    else:
        cv_blend = cv

    # 2x nearest upsample both blended and original
    c768 = g.i64([768])
    shp100 = g.concat([one1, twoT1, c768], axis=0)  # [3] {1,2T,768}
    def upsample2(x, out_name):
        u = g.unsqueeze(x, 2)  # [1,T,1,768]
        cc = g.concat([u, u], axis=2)  # [1,T,2,768]
        return g.reshape(cc, shp100, out_name)

    feats = upsample2(cv_blend, "vc_feats")
    feats0 = upsample2(cv, "vc_feats0")

    # pitchf: [f_i, mid(f_i, f_{i+1})], mid = avg if both >0 else f_i
    idx_t = g.node("Range", [zero, T0, one])  # [T]
    idx_next = g.node("Min", [g.add(idx_t, one), Tminus1])
    f_nxt = g.gather(f0_eff, idx_next, axis=1)  # [1,T]
    cond = g.node("And", [g.node("Greater", [f0_eff, g.f32(0.0)]), g.node("Greater", [f_nxt, g.f32(0.0)])])
    mid = g.node("Where", [cond, g.mul(g.add(f0_eff, f_nxt), g.f32(0.5)), f0_eff])
    stacked = g.concat([g.unsqueeze(f0_eff, 2), g.unsqueeze(mid, 2)], axis=2)  # [1,T,2]
    pitchf = g.reshape(stacked, g.concat([one1, twoT1], axis=0), "vc_pitchf")  # [1,2T]

    # coarse pitch
    f0_mel = g.mul(g.node("Log", [g.add(g.f32(1.0), g.div(pitchf, g.f32(700.0)))]), g.f32(1127.0))
    norm = g.add(g.mul(g.sub(f0_mel, g.f32(77.74)), g.f32(254.0 / (1064.42 - 77.74))), g.f32(1.0))
    coarse_f = g.node("Floor", [g.add(norm, g.f32(0.5))])
    coarse_i = g.cast(coarse_f, TensorProto.INT64)
    coarse = g.node("Where", [g.node("LessOrEqual", [f0_mel, g.f32(0.0)]), one, coarse_i])
    coarse = g.node("Clip", [coarse, one, g.i64(255)], "vc_pitch")  # [1,2T]

    # protect blend: pitchf<1 -> protect
    lt1 = g.cast(g.node("Less", [pitchf, g.f32(1.0)]), TensorProto.FLOAT)  # [1,2T]
    w = g.node("Where", [g.node("Greater", [lt1, g.f32(0.5)]), g.f32(protect), g.f32(1.0)])
    w3 = g.unsqueeze(w, 2)  # [1,2T,1]
    feats_p = g.add(g.mul(feats, w3), g.mul(feats0, g.sub(g.f32(1.0), w3)))  # [1,2T,768]

    # deterministic pseudo-Gaussian noise [1,192,2T] via Box-Muller hash
    c192 = g.i64([192])
    idx_c = g.cast(g.node("Range", [zero, g.i64(192), one]), TensorProto.FLOAT)  # [192]
    idx_tt = g.cast(g.node("Range", [zero, twoT, one]), TensorProto.FLOAT)  # [2T]
    cf = g.reshape(idx_c, g.i64([1, 192, 1]))
    tf = g.reshape(idx_tt, g.i64([1, 1, -1]))
    def fract(x):
        return g.sub(x, g.node("Floor", [x]))
    a = g.add(g.mul(cf, g.f32(12.9898)), g.mul(tf, g.f32(78.233)))
    u1 = fract(g.node("Abs", [g.mul(g.node("Sin", [a]), g.f32(43758.5453))]))
    u1 = g.node("Max", [u1, g.f32(1e-6)])
    b = g.add(g.mul(cf, g.f32(37.719)), g.mul(tf, g.f32(11.135)))
    u2 = fract(g.node("Abs", [g.mul(g.node("Sin", [b]), g.f32(24634.6345))]))
    rad = g.node("Sqrt", [g.mul(g.f32(-2.0), g.node("Log", [u1]))])
    noise = g.mul(rad, g.node("Cos", [g.mul(u2, g.f32(2.0 * np.pi))]))
    rnd = g.mul(noise, g.f32(noise_scale), "vc_rnd")

    plengths = g.node("Identity", [twoT1], rename["phone_lengths"])
    sid_init = g.init("vc_sid", np.array([0], dtype=np.int64), np.int64)
    g.node("Identity", [feats_p], rename["phone"])
    g.node("Identity", [coarse], rename["pitch"])
    g.node("Identity", [pitchf], rename["pitchf"])
    g.node("Identity", [sid_init], rename["sid"])
    g.node("Identity", [rnd], rename["rnd"])

    # append cloned RVC nodes
    for ini in src_inits:
        if ini.name in g._inits_seen:
            raise RuntimeError(f"initializer name collision: {ini.name}")
    g.nodes.extend(src_nodes)
    for ini in src_inits:
        g.inits.append(ini)
        g._inits_seen.add(ini.name)
    audio_name = src_outputs[0]  # [1,1,800T]
    audio40 = g.reshape(audio_name, g.i64([-1]), "vc_audio_flat40")  # [800T]
    # Resample RVC's 40 kHz waveform to 44.1 kHz inside the ONNX graph (882 samples/frame).
    audio_2d = g.reshape(audio40, g.i64([1, -1]), "vc_audio_2d")
    resize_sizes = g.concat([one1, g.unsqueeze(g.mul(T0, g.i64(OUT_HOP_SIZE)), 0)], axis=0)
    resize_roi = g.init("vc_rs_roi", np.zeros((0,), dtype=np.float32), np.float32)
    resize_scales = g.init("vc_rs_scales", np.zeros((0,), dtype=np.float32), np.float32)
    audio_res = g.node("Resize", [audio_2d, resize_roi, resize_scales, resize_sizes], "vc_audio_44k1",
                       mode="cubic", coordinate_transformation_mode="half_pixel", cubic_coeff_a=-0.75)
    audio = g.reshape(audio_res, g.i64([-1]), "vc_audio_flat")  # [882T] at 44.1 kHz

    # ---- rest gate (frame-level weights 0.75 / 0.25 / 0 for 8-frame pad runs) ----
    rest1 = g.reshape(rest, g.i64([-1]), "vc_rest_flat")  # [T]
    idx0 = g.node("Range", [zero, T0, one])  # [T]
    def shifted(x, delta):
        ix = g.add(idx0, g.i64(delta))
        valid = g.node("And", [g.node("GreaterOrEqual", [ix, zero]), g.node("Less", [ix, T0])])
        ixc = g.node("Min", [g.node("Max", [ix, zero]), Tminus1])
        v = g.gather(x, ixc, axis=0)
        return g.mul(v, g.cast(valid, TensorProto.FLOAT))
    r_prev = shifted(rest1, -1)
    r_next = shifted(rest1, 1)
    r_prev2 = shifted(rest1, -2)
    r_next2 = shifted(rest1, 2)
    has_nr = g.node("Max", [g.sub(g.f32(1.0), r_prev), g.sub(g.f32(1.0), r_next)])
    d0 = g.mul(rest1, has_nr)
    has_nr2 = g.node("Max", [g.sub(g.f32(1.0), r_prev2), g.sub(g.f32(1.0), r_next2)])
    d1 = g.mul(g.mul(rest1, g.sub(g.f32(1.0), has_nr)), has_nr2)
    gate_f = g.add(g.sub(g.f32(1.0), rest1), g.add(g.mul(d0, g.f32(0.75)), g.mul(d1, g.f32(0.25))), "vc_gate_f")  # [T]
    emph_flat = g.reshape(emph, g.i64([-1]))  # [T]
    # Only real voiceless consonants (emph==1) get the +2.5 dB emphasis; emph==2 marks AP.
    emph_bin = g.node("Where", [g.node("Equal", [emph_flat, g.f32(1.0)]), g.f32(1.0), g.f32(0.0)], "vc_emph_bin")
    em_gain_f = g.add(g.f32(1.0), g.mul(emph_bin, g.f32(10.0 ** (2.5 / 20.0) - 1.0)), "vc_emg_f")  # [T]
    gain_f = g.mul(gate_f, em_gain_f)  # [T]

    # expand per-frame gain to 882 samples/frame (44.1 kHz)
    T1_sh = g.slice1(g.node("Shape", [rest]), 1, 2, 0)  # [1] = T
    shp_out = g.concat([one1, T1_sh, g.i64([OUT_HOP_SIZE])], axis=0)  # [1,T,882]
    g3 = g.unsqueeze(gain_f, 0)  # [1,T]
    g3 = g.unsqueeze(g3, 2)  # [1,T,1]
    gexp = g.expand_to(g3, shp_out)  # [1,T,882]
    shpL = g.i64([1, -1])
    gsamp = g.reshape(gexp, shpL)  # [1,L]
    # audio already [L] -> reshape [1,L] to broadcast
    audio2 = g.reshape(audio, shpL)
    out_base = g.mul(audio2, gsamp)

    # ---- AP breath sample injection (user-recorded, self-provided) ----
    # The acoustic graph sets emph==2 on AP frames. Replace the (near-silent) RVC
    # unvoiced output on those frames with a pre-scaled breath clip, looping the clip
    # for very long AP notes. A 12 ms smoothed mask keeps note boundaries click-free.
    ap_sample_path = os.environ.get("RVCVB_AP_SAMPLE", os.path.join(ROOT, "data", "ap_breath_user.wav"))
    if os.path.exists(ap_sample_path):
        import soundfile as sf
        ap_wav, ap_sr = sf.read(ap_sample_path, dtype="float32")
        ap_wav = np.asarray(ap_wav, dtype=np.float32).reshape(-1)
        if ap_sr != OUT_SAMPLE_RATE:
            raise ValueError(f"AP sample must be {OUT_SAMPLE_RATE} Hz, got {ap_sr}")
        ap_f = g.node("Where", [g.node("Equal", [emph_flat, g.f32(2.0)]), g.f32(1.0), g.f32(0.0)], "vc_ap_f")
        ap3 = g.unsqueeze(g.unsqueeze(ap_f, 0), 2)  # [1,T,1]
        ap_exp = g.expand_to(ap3, shp_out)  # [1,T,882]
        ap_s = g.reshape(ap_exp, shpL, "vc_ap_s")  # [1,L]
        klen = 529  # ~12 ms at 44.1 kHz
        ker = np.hanning(klen + 2)[1:-1].astype(np.float32)
        ker = (ker / ker.sum()).reshape(1, 1, klen)
        ker_init = g.init("ap_fade_k", ker, np.float32)
        ap_sm = g.node("Conv", [g.reshape(ap_s, g.i64([1, 1, -1])), ker_init], "vc_ap_sm", auto_pad="SAME_UPPER")
        ap_sm = g.reshape(ap_sm, shpL)
        ap_buf = g.init("ap_clip", ap_wav, np.float32)
        n_ap = g.i64(len(ap_wav))
        ap_cum = g.node("CumSum", [ap_s, g.i64(1)], "vc_ap_cum")  # [1,L]
        pos0 = g.node("Max", [g.sub(ap_cum, g.f32(1.0)), g.f32(0.0)], "vc_ap_pos0")
        posi = g.cast(pos0, TensorProto.INT64, "vc_ap_posi")
        posm = g.node("Mod", [posi, n_ap], "vc_ap_posm")
        clip_vals = g.gather(ap_buf, posm, axis=0, out="vc_ap_clip_vals")  # [1,L]
        ap_wave = g.mul(clip_vals, ap_sm, "vc_ap_wave")
        base_ap = g.mul(out_base, g.sub(g.f32(1.0), ap_sm), "vc_ap_base")
        out = g.add(base_ap, ap_wave, "wave_out")
    else:
        out = g.node("Identity", [out_base], "wave_out")
    m = make_model(
        g,
        [vi_mel, vi_f0],
        [helper.make_tensor_value_info("wave_out", TensorProto.FLOAT, [1, "L"])],
        "rvc_vocoder",
    )
    print(f"  vocoder graph built in {time.time()-t0:.1f}s; nodes={len(m.graph.node)} inits={len(m.graph.initializer)}")
    return m


# ---------------------------------------------------------------------------------------------
# text assets
# ---------------------------------------------------------------------------------------------
def yq(s):
    return json.dumps(s, ensure_ascii=False)


def _phoneme_type(p, idx, luts):
    if p in ("SP", "AP") or luts["nucleus"][idx]:
        return "vowel"
    if p in ("j", "w", "ɥ"):
        return "semivowel"
    return "consonant"


def _symbol_lines(vocab, luts, prefix=""):
    lines = ["symbols:"]
    for i, p in enumerate(vocab):
        lines.append(f"  - symbol: {yq(prefix + p)}")
        lines.append(f"    type: {_phoneme_type(p, i, luts)}")
    if prefix:
        # Bare SP/AP must exist as symbols BEFORE entries load, otherwise the G2pDictionary
        # builder filters the AP/SP entries out (entries are validated at load time).
        for p in ("SP", "AP"):
            lines.append(f"  - symbol: {yq(p)}")
            lines.append("    type: vowel")
    return lines


def _entry_lines(entries, prefix_phone=None):
    lines = ["entries:"]
    for gr, ph in entries.items():
        lines.append(f"  - grapheme: {yq(gr)}")
        lines.append("    phonemes:")
        for p in ph:
            if prefix_phone is not None:
                p = prefix_phone(p)
            lines.append(f"      - {yq(p)}")
    return lines


def build_dsdict_ja(vocab, luts):
    vset = set(vocab)
    p2i, kana, r2ipa = utai_g2p.load_tables()
    entries = {}

    def add(grapheme, phones):
        if grapheme is None or not phones:
            return
        phones = list(phones)
        if not all(p in vset for p in phones):
            return
        g = grapheme.strip()
        if not g:
            return
        entries.setdefault(g, phones)
        low = g.lower()
        if low != g:
            entries.setdefault(low, phones)

    for key, ph in r2ipa.items():
        add(key, ph)
    for kch, rom in kana.items():
        kind, ph = utai_g2p.lyric_to_phones(kch, kana, r2ipa)
        if kind == "phones" and ph:
            add(kch, ph)
    add("っ", ["ʔ"])
    add("cl", ["ʔ"])
    add("q", ["ʔ"])
    add("R", ["SP"])
    add("r", ["SP"])
    add("SP", ["SP"])
    add("AP", ["AP"])
    add("ap", ["AP"])
    add("br", ["AP"])
    add("BR", ["AP"])
    # English letters used as standalone romaji in UST
    for ch, ph in [("a", ["a"]), ("i", ["i"]), ("u", ["ɯ"]), ("e", ["e"]), ("o", ["o"])]:
        add(ch, ph)

    lines = _symbol_lines(vocab, luts, prefix="ja/")
    lines += _entry_lines(entries, lambda p: p if p in ("SP", "AP") else "ja/" + p)
    return "\n".join(lines) + "\n"


def build_dsdict_zh(vocab, luts):
    vset = set(vocab)
    st = utai_g2p.load_stage2_tables()
    entries = {}
    skipped = []

    def add(grapheme, phones):
        if not grapheme or not phones or not all(p in vset for p in phones):
            skipped.append((grapheme, phones))
            return
        entries.setdefault(grapheme, list(phones))

    path = os.path.join(UTAI_DICTS, "zh_syllables.tsv")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            py = parts[0].strip().lower()
            raw = parts[1].strip().split()
            ipa = utai_g2p.zh_tokens_to_ipa(raw, st)
            add(py, ipa)
            if "ü" in py:
                add(py.replace("ü", "v"), ipa)
            if "v" in py:
                add(py.replace("v", "ü"), ipa)
    if skipped:
        print(f"  [zh] skipped {len(skipped)} syllables with OOV phones: {skipped[:8]}")
    entries.setdefault("R", ["SP"])
    entries.setdefault("r", ["SP"])
    entries.setdefault("SP", ["SP"])
    entries.setdefault("AP", ["AP"])
    entries.setdefault("br", ["AP"])
    entries.setdefault("BR", ["AP"])
    lines = _symbol_lines(vocab, luts)
    lines += _entry_lines(entries)
    print(f"  [zh] {len(entries)} pinyin entries")
    return "\n".join(lines) + "\n"


def _arpabet_plus_to_ipa(tokens, st):
    """ARPABET-plus tokens (incl. ax/dx/q/dr/tr) -> our 210-phone IPA inventory."""
    conv = []
    for tok in tokens:
        low = tok.lower()
        if low in ("sil", "sp", "spn"):
            conv.append("SP")
            continue
        up = tok.upper()
        if up.startswith("AH"):
            if up in ("AH", "AH0"):
                conv.append("ə")
            elif up in ("AH1", "AH2"):
                conv.append("ʌ")
            else:
                return None
            continue
        base = up[:-1] if up and up[-1] in "012" else up
        if base == "AX":
            conv.append("ə")
        elif base == "DX":
            conv.append("ɾ")
        elif base == "Q":
            conv.append("ʔ")
        elif base == "DR":
            conv.extend(["d", "ɹ"])
        elif base == "TR":
            conv.extend(["t", "ɹ"])
        elif base in st["arpabet"]:
            conv.append(st["arpabet"][base])
        else:
            return None
    return utai_g2p._apply_stage2_fixes(conv, "en", st)


def _load_arpabet_plus_extra(vset, st, existing):
    """Use OpenUtau's bundled g2p-arpabet-plus lexicon (221k headwords) as extra English entries."""
    path = OPENUTAU_G2P
    if not os.path.exists(path):
        return {}, 0, 0
    raw_rows = {}
    with zipfile.ZipFile(path) as z:
        text = z.read("dict.txt").decode("utf-8", errors="ignore")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(";;;"):
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        word = re.sub(r"\(\d+\)$", "", parts[0].strip().lower())
        if not re.fullmatch(r"[a-z][a-z'\-]*", word):
            continue
        if word in existing:
            continue  # existing Utai entry wins
        toks = parts[1].split()
        raw_rows.setdefault(word, []).append(toks)

    extra = {}
    for word, cands in raw_rows.items():
        chosen = None
        for toks in cands:
            ipa = _arpabet_plus_to_ipa(toks, st)
            if not ipa or not all(p in vset for p in ipa):
                continue
            has_stress = any(t and t[-1] in "012" for t in toks)
            if chosen is None or (has_stress and not chosen[0]):
                chosen = (has_stress, ipa)
                if has_stress:
                    break
        if chosen is not None:
            extra[word] = chosen[1]
    return extra, len(raw_rows), sum(len(v) for v in raw_rows.values())


def build_dsdict_en(vocab, luts):
    vset = set(vocab)
    st = utai_g2p.load_stage2_tables()
    entries = {}
    n_oov = 0
    n_lines = 0
    path = os.path.join(UTAI_DICTS, "en.tsv")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            n_lines += 1
            word = parts[0].strip().lower()
            if not word:
                continue
            raw = parts[1].strip().split()
            ipa = utai_g2p.arpabet_tokens_to_ipa(raw, st)
            if not ipa or not all(p in vset for p in ipa):
                n_oov += 1
                continue
            if word in entries:
                continue  # primary pronunciation wins
            entries[word] = ipa

    extra, n_extra_words, n_extra_rows = _load_arpabet_plus_extra(vset, st, entries)
    entries.update(extra)
    # Uppercase AP/SP are DiffSinger control phonemes (breath / silence), not English words.
    # Exact-match wins before OpenUtau's lowercase fallback (which maps "ap" to the English word).
    entries.setdefault("AP", ["AP"])
    entries.setdefault("br", ["AP"])
    entries.setdefault("BR", ["AP"])
    entries.setdefault("SP", ["SP"])
    entries.setdefault("R", ["SP"])

    # Base ARPABET (OpenUtau ArpabetG2p output, lowercase, no stress digits) -> en/<IPA>
    arp_vowels = ["aa", "ae", "ah", "ao", "aw", "ay", "eh", "er", "ey", "ih", "iy", "ow", "oy", "uh", "uw"]
    arp_cons = ["b", "ch", "d", "dh", "f", "g", "hh", "jh", "k", "l", "m", "n",
                "ng", "p", "r", "s", "sh", "t", "th", "v", "w", "y", "z", "zh"]
    reps = []
    for sym in arp_vowels + arp_cons:
        ipa = utai_g2p.arpabet_tokens_to_ipa([sym.upper()], st)
        if len(ipa) == 1 and ipa[0] in vset:
            reps.append((sym, "en/" + ipa[0]))
    # ARPABET-plus (DiffSinger English+ phonemizer) extra symbols -> en/<IPA>
    for sym, ipa in [("ax", "ə"), ("dx", "ɾ"), ("q", "ʔ"), ("dr", "d"), ("tr", "t")]:
        if ipa in vset and not any(fr == sym for fr, _ in reps):
            reps.append((sym, "en/" + ipa))

    lines = _symbol_lines(vocab, luts, prefix="en/")
    lines += _entry_lines(entries, lambda p: p if p in ("SP", "AP") else "en/" + p)
    lines.append("replacements:")
    for fr, to in reps:
        lines.append(f"  - from: {yq(fr)}")
        lines.append(f"    to: {yq(to)}")
    print(f"  [en] {len(entries)} words ({len(entries) - len(extra)} utai + {len(extra)} arpabet-plus; "
          f"plus candidates={n_extra_words} words/{n_extra_rows} lines), "
          f"utai OOV skipped={n_oov}, replacements={len(reps)}")
    return "\n".join(lines) + "\n"


def build_dsdict_mfa(vocab, luts, lang):
    """Build dsdict-<lang>.yaml from UtaiSynthesizer's training MFA dictionaries (es/fr/de).

    Entries are the exact traditional phones the acoustic model was trained on, mapped through
    UtaiSynthesizer's stage2 tables (MFA_NORMALIZE + FIX_C2 + FIX_C3) into our 210-phone IPA
    inventory. OpenUtau's built-in G2P is kept as an OOV fallback via replacements.
    """
    vset = set(vocab)
    st = utai_g2p.load_stage2_tables()
    entries = {}
    skipped = 0
    total = 0
    path = os.path.join(UTAI_DICTS, lang + ".tsv")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line.strip() or "\t" not in line:
                continue
            word, phones = line.split("\t", 1)
            word = word.strip().lower()
            raw = phones.strip().split()
            if not word or not raw:
                continue
            total += 1
            ipa = utai_g2p.mfa_tokens_to_ipa(raw, st)
            if not ipa or not all(p in vset for p in ipa):
                skipped += 1
                continue
            if word in entries:
                continue  # primary pronunciation wins
            entries[word] = ipa
    entries.setdefault("SP", ["SP"])
    entries.setdefault("AP", ["AP"])
    entries["br"] = ["AP"]
    entries["BR"] = ["AP"]
    entries.setdefault("R", ["SP"])
    entries.setdefault("r", ["SP"])
    entries.setdefault("ap", ["AP"])
    reps = MFA_DICT_REPLACEMENTS[lang]
    for fr, to in reps.items():
        if to not in vset:
            raise ValueError(f"[{lang}] replacement target not in vocab: {fr} -> {to!r}")
    lines = _symbol_lines(vocab, luts)
    lines += _entry_lines(entries)
    lines.append("replacements:")
    for fr, to in reps.items():
        lines.append(f"  - from: {yq(fr)}")
        lines.append(f"    to: {yq(to)}")
    print(f"  [{lang}] {len(entries)} entries from {total} rows (OOV skipped={skipped}), replacements={len(reps)}")
    return "\n".join(lines) + "\n"


def build_dsdict_ko(vocab, luts):
    """Korean dict: built-in KoreanG2p neural G2P + raw-phone -> IPA replacements."""
    vset = set(vocab)
    reps = KO_DICT_REPLACEMENTS
    for fr, to in reps.items():
        if to not in vset:
            raise ValueError(f"[ko] replacement target not in vocab: {fr} -> {to!r}")
    entries = {
        "SP": ["SP"],
        "AP": ["AP"],
        "br": ["AP"],
        "BR": ["AP"],
        "R": ["SP"],
        "r": ["SP"],
        "ap": ["AP"],
    }
    lines = _symbol_lines(vocab, luts)
    lines += _entry_lines(entries)
    lines.append("replacements:")
    for fr, to in reps.items():
        lines.append(f"  - from: {yq(fr)}")
        lines.append(f"    to: {yq(to)}")
    print(f"  [ko] OOV fallback via KoreanG2p, replacements={len(reps)}")
    return "\n".join(lines) + "\n"


# OpenUtau built-in G2P raw phone -> our 210-phone IPA inventory (OOV fallback only; the
# UtaiSynthesizer MFA dictionaries above supply exact entries for es/fr/de).
MFA_DICT_REPLACEMENTS = {
    "es": {
        "a": "a", "e": "e", "i": "i", "o": "o", "u": "u",
        "b": "b", "B": "β", "ch": "tʃ", "d": "d̪", "D": "ð",
        "f": "f", "g": "ɡ", "G": "ɣ", "gn": "ɲ", "I": "i",
        "k": "k", "l": "l", "ll": "ʎ", "m": "m", "n": "n",
        "p": "p", "r": "ɾ", "rr": "r", "s": "s", "t": "t̪",
        "U": "u", "w": "w", "x": "x", "y": "j", "Y": "ɟʝ", "z": "θ",
    },
    "fr": {
        "ah": "a", "eh": "e", "ae": "ɛ", "ee": "ə", "oe": "œ",
        "ih": "i", "oh": "ɔ", "oo": "ɔ", "ou": "u", "uh": "y",
        "en": "ɑ̃", "in": "ɛ̃", "on": "ɔ̃",
        "y": "j", "w": "w", "uy": "ɥ",
        "f": "f", "k": "k", "p": "p", "s": "s", "sh": "ʃ", "t": "t",
        "b": "b", "d": "d", "g": "ɡ", "l": "l", "m": "m", "n": "n",
        "r": "ʁ", "v": "v", "z": "z", "j": "ʒ", "ng": "ŋ",
        "q": "k", "vf": "v", "cl": "k",
        # occasional multi-phone tokens emitted by g2p-fr-millefeuille.zip
        "h": "h", "bd": "b", "dz": "dz", "gm": "ɡ", "mn": "m",
        "nd": "n", "zm": "z", "zn": "z",
    },
    "de": {
        "aa": "aː", "ae": "ɛ", "ah": "a", "ao": "ɔ", "aw": "aʊ",
        "ax": "ə", "ay": "aɪ", "ee": "eː", "eh": "ɛ", "er": "ɐ",
        "ex": "ɐ", "ih": "ɪ", "iy": "iː", "oe": "œ", "ohh": "øː",
        "ooh": "oː", "oy": "ɔʏ", "ue": "yː", "uh": "ʊ", "uw": "uː", "yy": "ʏ",
        "b": "b", "cc": "ç", "ch": "tʃ", "d": "d", "dh": "ð",
        "f": "f", "g": "ɡ", "hh": "h", "jh": "dʒ", "k": "k",
        "l": "l", "m": "m", "n": "n", "ng": "ŋ", "p": "p",
        "pf": "pf", "q": "ʔ", "r": "ʁ", "rr": "ʁ", "s": "s",
        "sh": "ʃ", "t": "t", "th": "θ", "ts": "ts", "v": "v",
        "w": "v", "x": "x", "y": "j", "z": "z", "zh": "ʒ",
    },
}

KO_DICT_REPLACEMENTS = {
    "a": "a", "e": "e", "eo": "ʌ", "eu": "ɯ", "i": "i", "o": "o",
    "u": "u", "w": "w", "y": "j",
    "b": "b", "ch": "tɕʰ", "d": "d", "g": "ɡ", "h": "h",
    "j": "dʑ", "jj": "tɕ͈", "k": "kʰ", "kk": "k͈",
    "m": "m", "n": "n", "p": "pʰ", "pp": "p͈", "r": "ɾ",
    "s": "s", "ss": "s͈", "t": "tʰ", "tt": "t͈",
    "K": "k̚", "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p̚", "T": "t̚",
}


def build_phonemes_text(vocab):
    # ids 0..209 = base (Chinese / shared), 210..419 = en/*, 420..629 = ja/*
    # SP/AP padding from OpenUtau is always base id (block 0); Phrase language = max block id.
    lines = list(vocab)
    lines += ["en/" + p for p in vocab]
    lines += ["ja/" + p for p in vocab]
    return "\n".join(lines) + "\n"


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _yaml_val(s):
    s = str(s).replace("\r", " ").replace("\n", " ").strip()
    if not s:
        return '""'
    if s[0] in "-?:,[]{}#&*!|>'\"%@`" or any(ch in s for ch in ":#[]{},&*!|>'\"%@`"):
        return json.dumps(s, ensure_ascii=False)
    return s


def _copy_image(src, out_dir, stem):
    if not src or not os.path.isfile(src):
        return None
    ext = os.path.splitext(src)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        raise ValueError(f"不支持的图片格式: {src}")
    if ext == ".jpeg":
        ext = ".jpg"
    name = stem + ext
    shutil.copyfile(src, os.path.join(out_dir, name))
    return name


def _copy_notice_files(out_dir, extra_readme=""):
    if os.path.isfile(NOTICE_SRC):
        shutil.copyfile(NOTICE_SRC, os.path.join(out_dir, "NOTICE-UtaiSynthesizer.md"))
    if extra_readme:
        if not os.path.isfile(extra_readme):
            raise FileNotFoundError(f"找不到说明/条款文件: {extra_readme}")
        shutil.copyfile(extra_readme, os.path.join(out_dir, os.path.basename(extra_readme)))


def build_assets(vocab, luts, out_dir, meta=None, langs=None, extra_readme=""):
    meta = dict(meta or {})
    langs = list(langs or LANGUAGES)
    selected = [lang for lang in LANGUAGES if lang in langs]
    unknown = [lang for lang in langs if lang not in LANGUAGE_DICT_FILES]
    if unknown:
        raise ValueError(f"未知语言: {unknown}")
    if not selected:
        raise ValueError("至少选择一种语言")

    os.makedirs(out_dir, exist_ok=True)
    phon_text = build_phonemes_text(vocab)
    write_text(os.path.join(out_dir, "phonemes.txt"), phon_text)
    write_text(os.path.join(out_dir, "dsdur", "phonemes.txt"), phon_text)

    builders = {
        "ja": lambda: build_dsdict_ja(vocab, luts),
        "zh": lambda: build_dsdict_zh(vocab, luts),
        "en": lambda: build_dsdict_en(vocab, luts),
        "es": lambda: build_dsdict_mfa(vocab, luts, "es"),
        "fr": lambda: build_dsdict_mfa(vocab, luts, "fr"),
        "de": lambda: build_dsdict_mfa(vocab, luts, "de"),
        "ko": lambda: build_dsdict_ko(vocab, luts),
    }
    for lang in selected:
        write_text(os.path.join(out_dir, "dsdur", LANGUAGE_DICT_FILES[lang]), builders[lang]())

    avatar_name = _copy_image(meta.get("avatar") or RVC_AVATAR, out_dir, "avatar")
    portrait_name = _copy_image(meta.get("portrait") or RVC_PORTRAIT, out_dir, "portrait")

    name = meta.get("name") or "RVC Voicebank"
    author = meta.get("author") or "RVC wrapper (no training)"
    voice = meta.get("voice") or name
    version = meta.get("version") or "1.0"
    web = meta.get("web") or "https://github.com/openutau/OpenUtau"

    character_txt = (
        f"name={name}\n"
        f"author={author}\n"
        f"voice={voice}\n"
        f"version={version}\n"
        f"web={web}\n"
    )
    write_text(os.path.join(out_dir, "character.txt"), character_txt)

    yml_lines = [
        f"name: {_yaml_val(name)}",
        f"author: {_yaml_val(author)}",
        f"voice: {_yaml_val(voice)}",
        f"version: {_yaml_val(version)}",
    ]
    if avatar_name:
        yml_lines.append(f"image: {_yaml_val(avatar_name)}")
    if portrait_name:
        yml_lines += [
            f"portrait: {_yaml_val(portrait_name)}",
            "portrait_opacity: 0.67",
            "portrait_height: 0",
        ]
    yml_lines += [
        "singer_type: diffsinger",
        "text_file_encoding: utf-8",
        f"default_phonemizer: {LANGUAGE_PHONEMIZERS[selected[0]]}",
    ]
    write_text(os.path.join(out_dir, "character.yaml"), "\n".join(yml_lines) + "\n")

    dsconfig_root = (
        "phonemes: phonemes.txt\n"
        "acoustic: acoustic.onnx\n"
        "vocoder: rvc-local\n"
        "dur: dsdur/dur.onnx\n"
        "linguistic: dsdur/linguistic.onnx\n"
        "predict_dur: true\n"
        "sample_rate: 44100\n"
        "hop_size: 882\n"
        "win_size: 2048\n"
        "fft_size: 2048\n"
        "num_mel_bins: 128\n"
        "mel_fmin: 40\n"
        "mel_fmax: 16000\n"
        "mel_base: '10'\n"
        "mel_scale: slaney\n"
        "use_lang_id: false\n"
        "use_variable_depth: false\n"
        "use_continuous_acceleration: false\n"
    )
    write_text(os.path.join(out_dir, "dsconfig.yaml"), dsconfig_root)
    dsdur_cfg = (
        "phonemes: phonemes.txt\n"
        "linguistic: linguistic.onnx\n"
        "dur: dur.onnx\n"
        "predict_dur: true\n"
        "sample_rate: 44100\n"
        "hop_size: 882\n"
        "win_size: 2048\n"
        "fft_size: 2048\n"
        "num_mel_bins: 128\n"
        "mel_fmin: 40\n"
        "mel_fmax: 16000\n"
        "mel_base: '10'\n"
        "mel_scale: slaney\n"
        "use_lang_id: false\n"
    )
    write_text(os.path.join(out_dir, "dsdur", "dsconfig.yaml"), dsdur_cfg)
    voc_cfg = (
        "name: rvc-wrapper\n"
        "model: model.onnx\n"
        "sample_rate: 44100\n"
        "hop_size: 882\n"
        "win_size: 2048\n"
        "fft_size: 2048\n"
        "num_mel_bins: 128\n"
        "mel_fmin: 40\n"
        "mel_fmax: 16000\n"
        "mel_base: '10'\n"
        "mel_scale: slaney\n"
        "pitch_controllable: false\n"
    )
    write_text(os.path.join(out_dir, "dsvocoder", "vocoder.yaml"), voc_cfg)
    _copy_notice_files(out_dir, extra_readme)


def build_voicebank(out_dir, score2cv, rvc_onnx, rvc_index="", avatar="", portrait="",
                    meta=None, langs=None, extra_readme="", skip_models=False,
                    only="", use_knn=True, knn_ratio=0.75, protect=0.33):
    """Build one FP32 voicebank directory. Returns the output directory."""
    global SCORE2CV, RVC_ONNX, RVC_INDEX, RVC_AVATAR, RVC_PORTRAIT
    frontend_env = os.environ.get("RVCVB_FRONTEND_ONNX", "")
    SCORE2CV = os.path.abspath(frontend_env if frontend_env else score2cv)
    RVC_ONNX = os.path.abspath(rvc_onnx) if rvc_onnx else ""
    RVC_INDEX = os.path.abspath(rvc_index) if rvc_index else ""
    RVC_AVATAR = os.path.abspath(avatar) if avatar else ""
    RVC_PORTRAIT = os.path.abspath(portrait) if portrait else ""

    if not os.path.isfile(SCORE2CV):
        if frontend_env:
            raise FileNotFoundError(f"找不到自训练前端模型: {SCORE2CV}")
        raise FileNotFoundError(f"找不到 score2cv 模型: {SCORE2CV}（请先在 GUI/CLI 中同意协议并下载）")
    if not skip_models:
        if not RVC_ONNX or not os.path.isfile(RVC_ONNX):
            raise FileNotFoundError(f"找不到 RVC ONNX 模型: {RVC_ONNX}")
        if use_knn and (not RVC_INDEX or not os.path.isfile(RVC_INDEX)):
            raise FileNotFoundError(f"找不到 RVC KNN 索引 (.npy): {RVC_INDEX}")

    p2i = utai_g2p.load_tables()[0]
    vocab = [None] * VOCAB_SIZE
    for k, v in p2i.items():
        vocab[v] = k
    assert all(v is not None for v in vocab), [i for i, v in enumerate(vocab) if v is None]
    luts = build_luts(vocab)
    print("vocab:", len(vocab), "cons:", int(luts["cons"].sum()), "nucleus:", int(luts["nucleus"].sum()),
          "voiceless:", int(luts["voiceless"].sum()))

    out = os.path.abspath(out_dir)
    build_assets(vocab, luts, out, meta=meta, langs=langs, extra_readme=extra_readme)
    if skip_models:
        print("assets written to", out)
        return out

    only_set = {x.strip() for x in only.split(",") if x.strip()}
    def want(name):
        return not only_set or name in only_set

    if want("ling"):
        t = time.time()
        m = build_linguistic()
        onnx.save(m, os.path.join(out, "dsdur", "linguistic.onnx"))
        print(f"linguistic saved {time.time()-t:.1f}s size={os.path.getsize(os.path.join(out, 'dsdur', 'linguistic.onnx'))}")
    if want("dur"):
        t = time.time()
        m = build_dur(luts)
        onnx.save(m, os.path.join(out, "dsdur", "dur.onnx"))
        print(f"dur saved {time.time()-t:.1f}s size={os.path.getsize(os.path.join(out, 'dsdur', 'dur.onnx'))}")
    if want("acoustic"):
        t = time.time()
        m = build_acoustic(luts)
        onnx.save(m, os.path.join(out, "acoustic.onnx"))
        print(f"acoustic saved {time.time()-t:.1f}s size={os.path.getsize(os.path.join(out, 'acoustic.onnx'))}")
    if want("vocoder"):
        t = time.time()
        m = build_vocoder(use_knn=use_knn, index_ratio=knn_ratio, protect=protect)
        onnx.save(m, os.path.join(out, "dsvocoder", "model.onnx"))
        print(f"vocoder saved {time.time()-t:.1f}s size={os.path.getsize(os.path.join(out, 'dsvocoder', 'model.onnx'))}")
    print("done ->", out)
    return out


def main():
    ap = argparse.ArgumentParser(description="构建 OpenUtau DiffSinger 兼容的 RVC 音库（FP32）")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "RVC_Voicebank"))
    ap.add_argument("--score2cv", default=SCORE2CV)
    ap.add_argument("--rvc-onnx", default=RVC_ONNX)
    ap.add_argument("--rvc-index", default=RVC_INDEX)
    ap.add_argument("--avatar", default="")
    ap.add_argument("--portrait", default="")
    ap.add_argument("--extra-readme", default="")
    ap.add_argument("--name", default="RVC Voicebank")
    ap.add_argument("--author", default="RVC wrapper (no training)")
    ap.add_argument("--voice", default="")
    ap.add_argument("--version", default="1.0")
    ap.add_argument("--web", default="https://github.com/openutau/OpenUtau")
    ap.add_argument("--langs", default=",".join(LANGUAGES), help="逗号分隔: ja,zh,en,es,fr,de,ko")
    ap.add_argument("--skip-models", action="store_true")
    ap.add_argument("--only", default="", help="comma list: ling,dur,acoustic,vocoder")
    ap.add_argument("--no-knn", action="store_true")
    ap.add_argument("--knn-ratio", type=float, default=0.75)
    ap.add_argument("--protect", type=float, default=0.33)
    args = ap.parse_args()

    langs = [x.strip().lower() for x in args.langs.split(",") if x.strip()]
    meta = {
        "name": args.name,
        "author": args.author,
        "voice": args.voice,
        "version": args.version,
        "web": args.web,
        "avatar": args.avatar,
        "portrait": args.portrait,
    }
    build_voicebank(
        out_dir=args.out,
        score2cv=args.score2cv,
        rvc_onnx=args.rvc_onnx,
        rvc_index=args.rvc_index,
        avatar=args.avatar,
        portrait=args.portrait,
        meta=meta,
        langs=langs,
        extra_readme=args.extra_readme,
        skip_models=args.skip_models,
        only=args.only,
        use_knn=not args.no_knn,
        knn_ratio=args.knn_ratio,
        protect=args.protect,
    )


if __name__ == "__main__":
    main()