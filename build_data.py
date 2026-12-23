#!/usr/bin/env python3
"""
Build the architecture data for the explorer (data/<model>.js) and check it against local checkpoints.

Where each fact comes from (shown in the app as a status on every component):
  W  module path and weight shape read from the safetensors headers of the local checkpoints
     (diffusers layout), plus the matching key in the original single-file checkpoint.
  C  forward-pass behaviour read in the installed code: diffusers 0.43.0 and transformers 5.25.0
     Covers parameter-free ops: concat order, RoPE, residuals, gates, which
     encoder outputs the pipeline uses.
  I  inferred or taken from a model card, not checked in code or weights for this build.

Checks run on every build (the build fails if one does not pass):
  * every weight-bearing node's module path exists in the checkpoint, with the stated shape;
  * every tensor in each checkpoint is owned by some leaf node (nothing left out);
  * every original-checkpoint key named on a node exists and the stated row range fits.
The Q/K/V row ranges in the fused original weights (qkv, linear1) were also compared value by value
(FLUX: byte-identical; SD3.5: equal within BF16/F16 rounding), see README.md.

  python3 tools/arch_explorer/build_data.py           # build + check, write data/*.js
  python3 tools/arch_explorer/build_data.py --check   # check only
Stdlib only. Reads headers only (no tensor data); runs on CPU in about a second.
"""
import argparse
import glob
import json
import os
import struct
import sys
from math import prod

HERE = os.path.dirname(os.path.abspath(__file__))
# Local diffusers-format snapshots (with the original single-file checkpoint inside):
#   black-forest-labs/FLUX.1-dev, stabilityai/stable-diffusion-3.5-medium
FLUX_DIR = os.environ.get("FLUX1_DEV_PATH")
SD35_DIR = os.environ.get("SD35_MEDIUM_PATH")


# ----------------------------------------------------------------------------------------------
# safetensors headers
# ----------------------------------------------------------------------------------------------
def headers(pattern, prefix=""):
    out = {}
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no safetensors files match {pattern}")
    for p in files:
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                out[prefix + k] = v["shape"]
    return out


def config(path):
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------------------------------
# model builder
# ----------------------------------------------------------------------------------------------
class Model:
    def __init__(self, mid, title, weights, orig_weights):
        self.mid = mid
        self.title = title
        self.W = weights            # full module path -> shape (diffusers layout, all components)
        self.O = orig_weights       # original single-file checkpoint key -> shape
        self.nodes = {}
        self.layouts = {}
        self.errors = []
        self.buffers = set()          # tensors stored in the checkpoint that are fixed, not trained

    # -- nodes ---------------------------------------------------------------------------------
    def node(self, parent, key, title, kind, code=None, module=None, desc=None, facts=None,
             status=None, io=None, note=None, orig=None, stream=None, heads=None, sl=None,
             expect=None, own=False, layout=None, rep=None):
        nid = key if parent is None else f"{parent}/{key}"
        if nid in self.nodes:
            raise ValueError(f"duplicate id {nid}")
        n = {"id": nid, "parent": parent, "title": title, "kind": kind, "code": code or key}
        if module:
            n["module"] = module
        w = self.W.get(f"{module}.weight") if module else None
        if w is not None and not sl:
            n["shape"] = w
            if expect and list(expect) != list(w):
                self.errors.append(f"{nid}: expected {expect}, weights say {w}")
        elif expect and not sl:
            self.errors.append(f"{nid}: expected weight {module}.weight {expect}, not found")
        if status is None:
            status = "W" if (module and (w is not None or own)) else "C"
        n["status"] = status
        for k, v in (("desc", desc), ("facts", facts), ("io", io), ("note", note), ("orig", orig),
                     ("stream", stream), ("heads", heads), ("slice", sl), ("layout", layout),
                     ("rep", rep)):
            if v is not None:
                n[k] = v
        if own:
            n["own"] = True
        self.nodes[nid] = n
        if parent:
            self.nodes[parent].setdefault("children", []).append(nid)
        return nid

    def layout(self, key, place, edges=(), ports=None, frames=None):
        if key not in self.layouts:
            self.layouts[key] = {"place": place, "edges": [list(e) for e in edges],
                                 "ports": ports or {}, "frames": frames or []}
        return key

    # -- checks --------------------------------------------------------------------------------
    def finalize(self):
        nodes = self.nodes
        # leaves own the tensors under their module path
        def real_children(n):
            return [c for c in n.get("children", []) if not nodes[c].get("slice")]
        owners = [n for n in nodes.values() if n.get("module") and not n.get("slice")
                  and (not real_children(n) or n.get("own"))]
        for key in self.W:
            if not any(key == f"{n['module']}.weight" or key.startswith(n["module"] + ".")
                       or key == n["module"] for n in owners):
                self.errors.append(f"tensor not covered by any leaf: {key}")
        # params: module prefix sum where a module exists, else sum of children
        def count(n):
            if n.get("slice"):
                return None
            if n.get("module"):
                m = n["module"]
                return sum(prod(s) for k, s in self.W.items()
                           if (k == m or k.startswith(m + ".")) and k not in self.buffers)
            tot = 0
            for c in n.get("children", []):
                v = count(nodes[c])
                tot += v or 0
            return tot
        for n in nodes.values():
            v = count(n)
            if v:
                n["params"] = v
        # original keys exist and ranges fit
        for n in nodes.values():
            o = n.get("orig")
            if not o:
                continue
            base, rng = o.get("key"), o.get("rows") or o.get("cols")
            if o.get("whole"):
                if not any(k.startswith(base + ".") for k in self.O):
                    self.errors.append(f"{n['id']}: original prefix {base} not in original checkpoint")
                continue
            if base in self.O:
                o["tensor"] = True
            if base + ".weight" not in self.O and base not in self.O:
                self.errors.append(f"{n['id']}: original key {base} not in original checkpoint")
                continue
            shp = self.O.get(base + ".weight") or self.O.get(base)
            if rng:
                axis = 0 if o.get("rows") else 1
                if rng[1] > shp[axis]:
                    self.errors.append(f"{n['id']}: original range {rng} exceeds {shp}")
        return self.errors

    # -- output (strings interned to keep the file small) -------------------------------------
    def to_js(self, meta):
        texts, tindex = [], {}

        def intern(v):
            s = json.dumps(v, ensure_ascii=False, sort_keys=True)
            if s not in tindex:
                tindex[s] = len(texts)
                texts.append(v)
            return tindex[s]
        out = []
        for n in self.nodes.values():
            m = {k: v for k, v in n.items() if k not in ("children",)}
            for k in ("desc", "facts", "note"):
                if k in m:
                    m[k] = intern(m[k])
            out.append(m)
        data = dict(meta, id=self.mid, title=self.title, root=self.mid, nodes=out,
                    layouts=self.layouts, texts=texts)
        js = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        return ("// Generated by build_data.py. Do not edit by hand: edit build_data.py and rebuild.\n"
                "window.ARCH_MODELS=window.ARCH_MODELS||{};\n"
                f"window.ARCH_MODELS[{json.dumps(self.mid)}]={js};\n")


def fmt(n):
    return f"{n:,}"


# ----------------------------------------------------------------------------------------------
# shared building blocks
# ----------------------------------------------------------------------------------------------
def linear(M, parent, key, title, module, desc, *, stream=None, orig=None, heads=None, io=None,
           note=None, kind="linear", facts=None, expect=None, code=None):
    w = M.W.get(module + ".weight")
    f = list(facts or [])
    if w is not None and len(w) == 2:
        f = [["in → out", f"{fmt(w[1])} → {fmt(w[0])}"],
             ["bias", "yes" if module + ".bias" in M.W else "no"]] + f
    return M.node(parent, key, title, kind, code=code, module=module, desc=desc, facts=f,
                  stream=stream, orig=orig, heads=heads, io=io, note=note, expect=expect)


def op(M, parent, key, title, desc, *, facts=None, io=None, note=None, stream=None, code=None,
       module=None, status="C", kind="op"):
    return M.node(parent, key, title, kind, code=code, desc=desc, facts=facts, io=io, note=note,
                  stream=stream, module=module, status=status)


def slices(M, parent, module, names, size, *, orig_key=None, orig_order=None, desc_fmt=None):
    """Row-chunks of a modulation Linear (e.g. shift/scale/gate). orig_order maps chunk -> index
    in the original checkpoint when the order differs."""
    for i, nm in enumerate(names):
        j = orig_order[i] if orig_order else i
        orig = {"key": orig_key, "rows": [j * size, (j + 1) * size]} if orig_key else None
        M.node(parent, nm, nm, "slice", code=f"chunk {i}", module=module,
               sl={"axis": 0, "range": [i * size, (i + 1) * size]}, status="W",
               desc=desc_fmt(nm) if desc_fmt else f"Row block {i} of the modulation output: {nm}.",
               orig=orig)


def adaln(M, parent, key, title, module, chunks, D, *, stream, desc, orig_key=None,
          orig_order=None, continuous=False):
    """AdaLayerNormZero / Zero-Single / SD35 Zero-X / Continuous: SiLU -> Linear -> LayerNorm -> modulate."""
    k = M.node(parent, key, title, "mod", module=module, desc=desc, stream=stream,
               facts=[["chunks", ", ".join(chunks)], ["LayerNorm", "no affine, eps 1e-6"]],
               layout=f"adaln{len(chunks)}{'c' if continuous else ''}")
    op(M, k, "silu", "SiLU", "SiLU on the conditioning vector temb before the modulation Linear.",
       code="silu")
    lid = linear(M, k, "linear", "Modulation linear", module + ".linear",
                 f"Maps temb to {len(chunks)} vectors of size {D}: {', '.join(chunks)}. "
                 "The output is split with chunk() in this order.",
                 orig={"key": orig_key} if orig_key else None, code="linear",
                 expect=[len(chunks) * D, D], kind="mod")
    slices(M, lid, module + ".linear", chunks, D, orig_key=orig_key, orig_order=orig_order)
    op(M, k, "norm", "LayerNorm", "LayerNorm over the hidden size, no learned scale or bias "
       "(elementwise_affine=False, eps 1e-6).", code="norm", kind="norm")
    mods = [c for c in chunks if c.startswith("scale") and "mlp" not in c]
    op(M, k, "modulate", "Modulate", "x̂ = LayerNorm(x) · (1 + scale) + shift, per channel, "
       "with the same scale and shift for every token." + (
           " Two outputs: one for the joint attention (shift/scale_msa) and one for the extra "
           "image self-attention (shift/scale_msa2), both from the same LayerNorm." if len(mods) > 1 else ""),
       code="(1+scale)·x̂+shift")
    M.layout(f"adaln{len(chunks)}{'c' if continuous else ''}",
             place={"silu": [1, 0], "linear": [2, 0], "norm": [1, 1], "modulate": [3, 1]},
             ports={"temb": ["temb", 0, 0], "x": ["x", 0, 1], "out": ["x̂ (modulated)", 4, 1],
                    "gates": ["gates / MLP shift·scale" if not continuous else "—", 4, 0]}
             if not continuous else
             {"temb": ["temb", 0, 0], "x": ["x", 0, 1], "out": ["x̂ (modulated)", 4, 1]},
             edges=[["@temb", "silu", ""], ["silu", "linear", ""], ["linear", "modulate", "shift, scale", "cond"],
                    ["@x", "norm", ""], ["norm", "modulate", ""], ["modulate", "@out", ""]]
             + ([["linear", "@gates", "other chunks", "cond"]] if not continuous else []))
    return k


def feedforward(M, parent, key, title, module, D, hidden, *, stream, orig_fc1=None, orig_fc2=None):
    k = M.node(parent, key, title, "mlp", module=module, stream=stream,
               desc=f"FeedForward: Linear {D}→{hidden}, GELU (tanh approximation), Linear {hidden}→{D}. "
                    "diffusers module FeedForward(activation_fn='gelu-approximate'); net.1 is Dropout(p=0).",
               layout="ff")
    linear(M, k, "fc1", "Up projection", module + ".net.0.proj", f"First MLP Linear, {D}→{hidden}. "
           "In diffusers it sits inside the GELU module (net.0.proj).", stream=stream, code="net.0.proj",
           orig={"key": orig_fc1} if orig_fc1 else None, expect=[hidden, D])
    op(M, k, "gelu", "GELU (tanh)", "GELU with the tanh approximation (net.0 applies it after its proj).",
       code="net.0 act")
    linear(M, k, "fc2", "Down projection", module + ".net.2", f"Second MLP Linear, {hidden}→{D}.",
           stream=stream, code="net.2", orig={"key": orig_fc2} if orig_fc2 else None, expect=[D, hidden])
    M.layout("ff", place={"fc1": [1, 0], "gelu": [2, 0], "fc2": [3, 0]},
             ports={"in": ["x̂", 0, 0], "out": ["MLP out", 4, 0]},
             edges=[["@in", "fc1", ""], ["fc1", "gelu", ""], ["gelu", "fc2", ""], ["fc2", "@out", ""]])
    return k


MEANING = {"i2t": "how much each image position reads each text token",
           "i2i": "image positions reading other image positions",
           "t2i": "text tokens reading image positions",
           "t2t": "text tokens reading other text tokens"}


def quadrants(M, k, seq, n_heads):
    """Blocks of the (queries x keys) score matrix, one per (query part, key part).
    seq: parts in sequence order, dicts with name, n, q (Q source), k (K source), v (V source), sub, dead."""
    offs, o = {}, 0
    for p in seq:
        offs[p["name"]] = o
        o += p["n"]
    total = o
    cells = {}
    for qp in seq:
        for kp in seq:
            code = f"{qp['name'][0]}2{kp['name'][0]}"
            a, c = offs[qp["name"]], offs[kp["name"]]
            cells[code] = [qp["name"], kp["name"]]
            single = len(seq) == 1
            M.node(k, code, f"{qp['name']}->{kp['name']}", "quad", code=code, status="C", stream="joint",
                   desc=(f"Scores of the {qp['n']:,} {qp['name']} queries (rows {a}–{a + qp['n'] - 1}) against the "
                         f"{kp['n']:,} {kp['name']} keys (columns {c}–{c + kp['n'] - 1}), for each of the {n_heads} heads: "
                         f"{MEANING[code]}. "
                         + ("The softmax of each query row runs over these keys only." if single else
                            f"Each query row has one softmax over all {total:,} keys, so the weights in this block and in "
                            f"the other key block of the same rows sum to 1 together.")),
                   facts=[["query rows", f"{a}–{a + qp['n'] - 1} ({qp['n']:,} {qp['name']} tokens)"],
                          ["key columns", f"{c}–{c + kp['n'] - 1} ({kp['n']:,} {kp['name']} tokens)"],
                          ["size per head", f"{qp['n']:,} × {kp['n']:,}"],
                          ["Q from", qp["q"]], ["K from", kp["k"]], ["V read with these weights", kp["v"]]]
                         + ([["key sub-parts", ", ".join(f"{l} {n}" for l, n in kp["sub"])]] if kp.get("sub") else []),
                   note=qp.get("dead"))
            M.nodes[f"{k}/{code}"]["region"] = {"q": [a, a + qp["n"]], "k": [c, c + kp["n"]]}
    return {"parts": [{"name": p["name"], "n": p["n"], "sub": p.get("sub"), "dead": bool(p.get("dead"))} for p in seq],
            "cells": cells}


def sdpa(M, parent, key, *, n_heads, hd, n_q, n_k, desc, extra=None, quadrants=None, scale=None,
         mask=None, layout_key="sdpa", seq=None):
    sc = scale or f"1/√{hd}"
    f = [["heads", f"{n_heads} × {hd}"], ["scale", sc], ["mask", mask or "none"]] + (extra or [])
    if quadrants:
        f += [["blocks of the score matrix", quadrants]]
    k = M.node(parent, key, "Scaled dot-product attention", "op", code="SDPA", desc=desc, facts=f,
               status="C", layout=layout_key,
               io=f"Q [B, {n_heads}, {n_q}, {hd}], K/V [B, {n_heads}, {n_k}, {hd}] → [B, {n_q}, {n_heads * hd}]")
    op(M, k, "scores", "Scores QKᵀ", f"Dot products between every query and key, per head, times {sc}. "
       "The fused kernel (F.scaled_dot_product_attention / dispatch_attention_fn) never stores this "
       "matrix; to inspect it, recompute it from Q and K.", code="QKᵀ·scale",
       io=f"[B, {n_heads}, {n_q}, {n_k}]")
    op(M, k, "softmax", "Softmax over keys", "Softmax along the key axis, separately for each query and head."
       + (f" {mask}." if mask else ""), code="softmax")
    op(M, k, "weighted", "Weighted sum of V", "Attention weights times V; heads are then flattened back "
       f"to {n_heads * hd} channels.", code="·V")
    if seq:
        mx = globals()["quadrants"](M, k, seq, n_heads)
        lk = layout_key + "_m" + "".join(f"_{p['name']}{p['n']}" + ("x" if p.get("dead") else "") for p in seq)
        M.nodes[k]["layout"] = M.layout(lk, place={"scores": [1, 5.8], "softmax": [2, 5.8], "weighted": [3, 5.8]},
                 ports={"q": ["Q", 0, 5.4], "k": ["K", 0, 6.4], "v": ["V", 2, 6.9], "out": ["out", 4, 5.8]},
                 edges=[["@q", "scores", ""], ["@k", "scores", ""], ["scores", "softmax", ""],
                        ["softmax", "weighted", "weights"], ["@v", "weighted", ""], ["weighted", "@out", ""]])
        M.layouts[lk]["matrix"] = mx
        return k
    M.layout(layout_key, place={"scores": [1, 0], "softmax": [2, 0], "weighted": [3, 0]},
             ports={"q": ["Q", 0, 0], "k": ["K", 0, 1], "v": ["V", 2, 1], "out": ["out", 4, 0]},
             edges=[["@q", "scores", ""], ["@k", "scores", ""], ["scores", "softmax", ""],
                    ["softmax", "weighted", "weights"], ["@v", "weighted", ""], ["weighted", "@out", ""]])
    return k


def snake_grid(n, cols):
    pos = []
    for i in range(n):
        r, c = divmod(i, cols)
        if r % 2:
            c = cols - 1 - c
        pos.append([c, r])
    return pos


# ----------------------------------------------------------------------------------------------
# text encoders (transformers CLIPTextModel[WithProjection], T5EncoderModel) and the VAE
# ----------------------------------------------------------------------------------------------
def clip_text(M, parent, key, title, comp, cfg, *, desc, used, with_proj):
    D, L, H, F = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["intermediate_size"]
    hd = D // H
    act = cfg["hidden_act"]
    k = M.node(parent, key, title, "encoder", code=comp, module=comp, desc=desc,
               facts=[["layers", L], ["hidden", D], ["heads", f"{H} × {hd}"], ["MLP", f"{D}→{F}→{D}, {act}"],
                      ["context", "77 tokens"], ["used by the pipeline", used]],
               layout="clip_root" + ("_p" if with_proj else ""))
    e = M.node(k, "embeddings", "Embeddings", "embed", module=f"{comp}.text_model.embeddings",
               desc="Token embedding plus learned absolute position embedding (77 positions).",
               layout="chain2")
    M.node(e, "token_embedding", "Token embedding", "embed", module=f"{comp}.text_model.embeddings.token_embedding",
           desc="Lookup table, vocabulary 49,408.")
    M.node(e, "position_embedding", "Position embedding", "embed",
           module=f"{comp}.text_model.embeddings.position_embedding", desc="Learned, one vector per position 0–76.")
    op(M, e, "add", "Add", "token embedding + position embedding.", code="+")
    M.nodes[e]["layout"] = M.layout("clip_emb", place={"token_embedding": [1, 0], "position_embedding": [1, 1], "add": [2, 0.5]},
                                    ports={"ids": ["token ids", 0, 0], "out": [f"77×{D}", 3, 0.5]},
                                    edges=[["@ids", "token_embedding", ""], ["token_embedding", "add", ""],
                                           ["position_embedding", "add", ""], ["add", "@out", ""]])
    g = M.node(k, "layers", f"Encoder layers ×{L}", "group", code="encoder.layers", rep=L,
               desc=f"{L} identical pre-LN Transformer layers with causal self-attention.",
               layout=f"{comp}_layers")
    cols = 6 if L <= 12 else 8
    M.layout(f"{comp}_layers", place={str(i): p for i, p in enumerate(snake_grid(L, cols))},
             edges=[[str(i), str(i + 1), ""] for i in range(L - 1)],
             ports={})
    for i in range(L):
        base = f"{comp}.text_model.encoder.layers.{i}"
        lk = M.node(g, str(i), f"Layer {i}", "block", code=f"layers.{i}", module=base,
                    desc="Pre-LN layer: x + SelfAttn(LN1(x)), then x + MLP(LN2(x)).", layout="clip_layer",
                    note=(used_note := ("Output of this layer is hidden_states[-2], the per-token features "
                                        "the SD3.5 pipeline uses." if (i == L - 2 and with_proj) else None)))
        M.node(lk, "layer_norm1", "LayerNorm 1", "norm", module=f"{base}.layer_norm1", desc="LayerNorm with scale and bias.")
        a = M.node(lk, "self_attn", "Self-attention", "attention", module=f"{base}.self_attn",
                   desc=f"Causal multi-head self-attention, {H} heads × {hd}. Token t sees tokens 0..t only.",
                   layout="clip_attn")
        for nm, t in (("q_proj", "Q projection"), ("k_proj", "K projection"), ("v_proj", "V projection")):
            linear(M, a, nm, t, f"{base}.self_attn.{nm}", f"{t[0]} = x̂·Wᵀ + b. Rows are grouped by head: "
                   f"head h uses rows [h·{hd}, (h+1)·{hd}).", kind="qkv", heads={"n": H, "d": hd, "axis": 0})
        sdpa(M, a, "sdpa", n_heads=H, hd=hd, n_q=77, n_k=77, mask="causal mask (create_causal_mask)",
             desc="Causal attention over the 77 token positions.", layout_key="sdpa_clip")
        linear(M, a, "out_proj", "Output projection", f"{base}.self_attn.out_proj",
               f"Mixes the concatenated heads back to {D}. Head h feeds input columns [h·{hd}, (h+1)·{hd}).",
               heads={"n": H, "d": hd, "axis": 1})
        op(M, lk, "res1", "Residual add", "x + attention output.", code="+")
        M.node(lk, "layer_norm2", "LayerNorm 2", "norm", module=f"{base}.layer_norm2", desc="LayerNorm with scale and bias.")
        mlp = M.node(lk, "mlp", "MLP", "mlp", module=f"{base}.mlp", desc=f"fc1 {D}→{F}, {act}, fc2 {F}→{D}.",
                     layout="clip_mlp")
        linear(M, mlp, "fc1", "fc1", f"{base}.mlp.fc1", f"Up projection {D}→{F}.")
        op(M, mlp, "act", act, f"Activation: {act}" + (" (x·sigmoid(1.702x))." if act == "quick_gelu" else "."))
        linear(M, mlp, "fc2", "fc2", f"{base}.mlp.fc2", f"Down projection {F}→{D}.")
        op(M, lk, "res2", "Residual add", "x + MLP output.", code="+")
    M.layout("clip_layer", place={"layer_norm1": [1, 0], "self_attn": [2, 0], "res1": [3, 0],
                                  "layer_norm2": [4, 0], "mlp": [5, 0], "res2": [6, 0]},
             ports={"in": ["x", 0, 0], "out": ["x′", 7, 0]},
             edges=[["@in", "layer_norm1", ""], ["layer_norm1", "self_attn", ""], ["self_attn", "res1", ""],
                    ["@in", "res1", "residual", "res"], ["res1", "layer_norm2", ""], ["layer_norm2", "mlp", ""],
                    ["mlp", "res2", ""], ["res1", "res2", "residual", "res"], ["res2", "@out", ""]])
    M.layout("clip_attn", place={"q_proj": [1, 0], "k_proj": [1, 1], "v_proj": [1, 2], "sdpa": [2, 1],
                                 "out_proj": [3, 1]},
             ports={"in": ["x̂", 0, 1], "out": ["attn out", 4, 1]},
             edges=[["@in", "q_proj", ""], ["@in", "k_proj", ""], ["@in", "v_proj", ""], ["q_proj", "sdpa", "Q"],
                    ["k_proj", "sdpa", "K"], ["v_proj", "sdpa", "V"], ["sdpa", "out_proj", ""], ["out_proj", "@out", ""]])
    M.layout("clip_mlp", place={"fc1": [1, 0], "act": [2, 0], "fc2": [3, 0]},
             ports={"in": ["x̂", 0, 0], "out": ["out", 4, 0]},
             edges=[["@in", "fc1", ""], ["fc1", "act", ""], ["act", "fc2", ""], ["fc2", "@out", ""]])
    M.node(k, "final_layer_norm", "Final LayerNorm", "norm", module=f"{comp}.text_model.final_layer_norm",
           desc="Applied to the last layer's output. Feeds last_hidden_state and the pooled vector.")
    op(M, k, "pool", "Pool at EOS", "pooler_output = final-LayerNorm state at the EOS position "
       "(eos_token_id = 2 in this config, so the code takes argmax of the input ids, which is the EOS id 49407).",
       code="pooler")
    place = {"embeddings": [1, 0], "layers": [2, 0], "final_layer_norm": [3, 0], "pool": [4, 0]}
    edges = [["@ids", "embeddings", "77 ids"], ["embeddings", "layers", f"77×{D}"],
             ["layers", "final_layer_norm", ""], ["final_layer_norm", "pool", ""]]
    ports = {"ids": ["token ids", 0, 0]}
    if with_proj:
        linear(M, k, "text_projection", "Text projection", f"{comp}.text_projection",
               "Linear without bias applied to the pooled vector: text_embeds. SD3.5 uses this as its pooled input.")
        place["text_projection"] = [5, 0]
        edges += [["pool", "text_projection", ""], ["text_projection", "@pooled", f"text_embeds {D}"],
                  ["layers", "@hid", "hidden_states[-2]", "cond"]]
        ports.update({"pooled": ["pooled (used)", 6, 0], "hid": [f"penultimate 77×{D} (used)", 3, 1]})
    else:
        edges += [["pool", "@pooled", f"pooler_output {D}"]]
        ports.update({"pooled": ["pooled (used)", 5, 0]})
    M.layout("clip_root" + ("_p" if with_proj else ""), place=place, edges=edges, ports=ports)
    return k


def t5_encoder(M, parent, key, title, comp, cfg, *, desc, used, seq):
    D, L, H, dkv, F = cfg["d_model"], cfg["num_layers"], cfg["num_heads"], cfg["d_kv"], cfg["d_ff"]
    k = M.node(parent, key, title, "encoder", code=comp, module=comp, desc=desc, layout="t5_root",
               facts=[["layers", L], ["d_model", D], ["heads", f"{H} × {dkv}"], ["FFN", f"gated-GELU {D}→{F}→{D}"],
                      ["position", "relative bias (32 buckets, max distance 128), table only in block 0"],
                      ["tokens", seq], ["used by the pipeline", used]])
    M.node(k, "shared", "Token embedding", "embed", module=f"{comp}.shared", desc="Lookup table, vocabulary 32,128.")
    g = M.node(k, "blocks", f"Encoder blocks ×{L}", "group", code="encoder.block", rep=L,
               desc="Pre-norm blocks with RMS-style T5LayerNorm, self-attention without 1/√d scaling, gated-GELU FFN.",
               layout="t5_blocks")
    M.layout("t5_blocks", place={str(i): p for i, p in enumerate(snake_grid(L, 8))},
             edges=[[str(i), str(i + 1), ""] for i in range(L - 1)])
    for i in range(L):
        b = f"{comp}.encoder.block.{i}"
        bk = M.node(g, str(i), f"Block {i}", "block", code=f"block.{i}", module=b, layout="t5_block",
                    desc="x + SelfAttn(LN(x)); then x + FFN(LN(x)).")
        M.node(bk, "ln_attn", "T5LayerNorm (attn)", "norm", code="layer.0.layer_norm", module=f"{b}.layer.0.layer_norm",
               desc="RMS norm: scale only, no mean subtraction, no bias.")
        a = M.node(bk, "attn", "Self-attention", "attention", code="layer.0.SelfAttention",
                   module=f"{b}.layer.0.SelfAttention", layout="t5_attn" + ("0" if i == 0 else ""),
                   desc=f"Bidirectional self-attention over all {seq} positions, including padding: the pipeline "
                        "passes no attention mask. Scores get the relative position bias; no 1/√d scaling.")
        for nm, t in (("q", "Q projection"), ("k", "K projection"), ("v", "V projection")):
            linear(M, a, nm, t, f"{b}.layer.0.SelfAttention.{nm}", f"{t}, no bias. Head h uses rows [h·{dkv}, (h+1)·{dkv}).",
                   kind="qkv", heads={"n": H, "d": dkv, "axis": 0})
        if i == 0:
            M.node(a, "relative_attention_bias", "Relative position bias", "embed",
                   module=f"{b}.layer.0.SelfAttention.relative_attention_bias",
                   desc="Table of 32 distance buckets × 64 heads. Only block 0 has it; its bias is computed once "
                        "and reused by blocks 1–23.")
        sdpa(M, a, "sdpa", n_heads=H, hd=dkv, n_q=seq, n_k=seq, scale="1 (T5 does not scale)",
             mask="no mask from the pipeline; position bias is added to the scores",
             desc="Scores = QKᵀ + position bias, softmax, times V.", layout_key="sdpa_t5")
        linear(M, a, "o", "Output projection", f"{b}.layer.0.SelfAttention.o",
               f"No bias. Head h feeds input columns [h·{dkv}, (h+1)·{dkv}).", heads={"n": H, "d": dkv, "axis": 1})
        op(M, bk, "res1", "Residual add", "x + dropout(attention output); dropout is off at inference.", code="+")
        M.node(bk, "ln_ff", "T5LayerNorm (FFN)", "norm", code="layer.1.layer_norm", module=f"{b}.layer.1.layer_norm",
               desc="RMS norm: scale only.")
        ff = M.node(bk, "ff", "Gated-GELU FFN", "mlp", code="layer.1.DenseReluDense",
                    module=f"{b}.layer.1.DenseReluDense", layout="t5_ff",
                    desc="wo( gelu_new(wi_0·x) ⊙ (wi_1·x) ). No biases.")
        linear(M, ff, "wi_0", "Gate projection wi_0", f"{b}.layer.1.DenseReluDense.wi_0", f"{D}→{F}, goes through gelu_new.")
        linear(M, ff, "wi_1", "Linear projection wi_1", f"{b}.layer.1.DenseReluDense.wi_1", f"{D}→{F}, multiplied with the gate.")
        op(M, ff, "gate", "gelu_new(wi_0) ⊙ wi_1", "Element-wise product of the GELU-gated branch and the linear branch.")
        linear(M, ff, "wo", "Output projection wo", f"{b}.layer.1.DenseReluDense.wo", f"{F}→{D}.")
        op(M, bk, "res2", "Residual add", "x + dropout(FFN output).", code="+")
    M.layout("t5_block", place={"ln_attn": [1, 0], "attn": [2, 0], "res1": [3, 0], "ln_ff": [4, 0], "ff": [5, 0], "res2": [6, 0]},
             ports={"in": ["x", 0, 0], "out": ["x′", 7, 0]},
             edges=[["@in", "ln_attn", ""], ["ln_attn", "attn", ""], ["attn", "res1", ""], ["@in", "res1", "residual", "res"],
                    ["res1", "ln_ff", ""], ["ln_ff", "ff", ""], ["ff", "res2", ""], ["res1", "res2", "residual", "res"],
                    ["res2", "@out", ""]])
    for lk, has_bias in (("t5_attn0", True), ("t5_attn", False)):
        place = {"q": [1, 0], "k": [1, 1], "v": [1, 2], "sdpa": [2, 1], "o": [3, 1]}
        edges = [["@in", "q", ""], ["@in", "k", ""], ["@in", "v", ""], ["q", "sdpa", "Q"], ["k", "sdpa", "K"],
                 ["v", "sdpa", "V"], ["sdpa", "o", ""], ["o", "@out", ""]]
        ports = {"in": ["x̂", 0, 1], "out": ["attn out", 4, 1]}
        if has_bias:
            place["relative_attention_bias"] = [2, 2.2]
            edges.append(["relative_attention_bias", "sdpa", "position bias", "cond"])
        else:
            ports["bias"] = ["position bias from block 0", 2, 2.2]
            edges.append(["@bias", "sdpa", "", "cond"])
        M.layout(lk, place=place, edges=edges, ports=ports)
    M.layout("t5_ff", place={"wi_0": [1, 0], "wi_1": [1, 1], "gate": [2, 0.5], "wo": [3, 0.5]},
             ports={"in": ["x̂", 0, 0.5], "out": ["out", 4, 0.5]},
             edges=[["@in", "wi_0", ""], ["@in", "wi_1", ""], ["wi_0", "gate", "gelu_new"], ["wi_1", "gate", ""],
                    ["gate", "wo", ""], ["wo", "@out", ""]])
    M.node(k, "final_layer_norm", "Final T5LayerNorm", "norm", module=f"{comp}.encoder.final_layer_norm",
           desc="RMS norm on the last block output; its result is what the pipeline uses.")
    M.layout("t5_root", place={"shared": [1, 0], "blocks": [2, 0], "final_layer_norm": [3, 0]},
             ports={"ids": ["token ids", 0, 0], "out": [f"{seq}×{D} (used)", 4, 0]},
             edges=[["@ids", "shared", ""], ["shared", "blocks", f"{seq}×{D}"], ["blocks", "final_layer_norm", ""],
                    ["final_layer_norm", "@out", ""]])
    return k


def vae(M, parent, key, cfg, *, desc):
    comp = "vae"
    k = M.node(parent, key, "VAE (AutoencoderKL)", "encoder", code="vae", module=comp, desc=desc, layout="vae_root",
               facts=[["latent channels", cfg["latent_channels"]], ["downsampling", "8× (3 stride-2 convs)"],
                      ["block channels", ", ".join(map(str, cfg["block_out_channels"]))],
                      ["scaling_factor", cfg["scaling_factor"]], ["shift_factor", cfg["shift_factor"]],
                      ["quant_conv", "none (use_quant_conv=False)"]])
    ch = cfg["block_out_channels"]

    def resnet(par, rk, base, title):
        r = M.node(par, rk, title, "block", module=base, layout="chain",
                   desc="ResNet block: GroupNorm(32) → SiLU → 3×3 conv → GroupNorm → SiLU → 3×3 conv, plus skip "
                        "(1×1 conv_shortcut when channels change).")
        for nm, t, kd in (("norm1", "GroupNorm 1", "norm"), ("conv1", "Conv 3×3", "linear"),
                          ("norm2", "GroupNorm 2", "norm"), ("conv2", "Conv 3×3", "linear")):
            M.node(r, nm, t, kd, module=f"{base}.{nm}", desc=f"{t}.")
        sc = f"{base}.conv_shortcut.weight" in M.W
        if sc:
            M.node(r, "conv_shortcut", "Shortcut 1×1 conv", "linear", module=f"{base}.conv_shortcut",
                   desc="Matches channels on the skip path.")
        op(M, r, "add", "Residual add", "skip + conv2 output (diffusers output_scale_factor 1).", code="+")
        M.nodes[r]["layout"] = M.layout("resnet" + ("_sc" if sc else ""),
            place={"norm1": [1, 0], "conv1": [2, 0], "norm2": [3, 0], "conv2": [4, 0], "add": [5, 0],
                   **({"conv_shortcut": [3, 1]} if sc else {})},
            ports={"in": ["x", 0, 0], "out": ["out", 6, 0]},
            edges=[["@in", "norm1", ""], ["norm1", "conv1", "SiLU"], ["conv1", "norm2", ""], ["norm2", "conv2", "SiLU"],
                   ["conv2", "add", ""], ["add", "@out", ""]]
                  + ([["@in", "conv_shortcut", "skip", "res"], ["conv_shortcut", "add", "", "res"]] if sc
                     else [["@in", "add", "skip", "res"]]))
        return r

    def mid(par, base):
        m = M.node(par, "mid_block", "Mid block", "block", module=base, layout="chain",
                   desc="ResNet → single-head spatial self-attention → ResNet at the lowest resolution (512 channels).")
        resnet(m, "resnet0", f"{base}.resnets.0", "ResNet 0")
        a = M.node(m, "attn", "Spatial self-attention", "attention", module=f"{base}.attentions.0", layout="vae_attn",
                   desc="One head over all spatial positions (e.g. 128×128 = 16,384 for a 1024 image), residual added.")
        M.node(a, "group_norm", "GroupNorm", "norm", module=f"{base}.attentions.0.group_norm", desc="GroupNorm(32).")
        for nm, t in (("to_q", "Q projection"), ("to_k", "K projection"), ("to_v", "V projection")):
            linear(M, a, nm, t, f"{base}.attentions.0.{nm}", f"{t}, 512→512, single head.", kind="qkv")
        sdpa(M, a, "sdpa", n_heads=1, hd=ch[-1], n_q="H·W", n_k="H·W", desc="Single-head attention over spatial positions.",
             layout_key="sdpa_vae")
        linear(M, a, "to_out", "Output projection", f"{base}.attentions.0.to_out.0", "512→512, then residual add.",
               code="to_out.0")
        M.layout("vae_attn", place={"group_norm": [1, 1], "to_q": [2, 0], "to_k": [2, 1], "to_v": [2, 2], "sdpa": [3, 1],
                                    "to_out": [4, 1]},
                 ports={"in": ["x", 0, 1], "out": ["x + attn", 5, 1]},
                 edges=[["@in", "group_norm", ""], ["group_norm", "to_q", ""], ["group_norm", "to_k", ""],
                        ["group_norm", "to_v", ""], ["to_q", "sdpa", "Q"], ["to_k", "sdpa", "K"], ["to_v", "sdpa", "V"],
                        ["sdpa", "to_out", ""], ["to_out", "@out", ""], ["@in", "@out", "residual", "res"]])
        resnet(m, "resnet1", f"{base}.resnets.1", "ResNet 1")

    enc = M.node(k, "encoder", "Encoder", "block", module="vae.encoder", layout="chain",
                 desc="Image → latent mean and log-variance (32 = 2×16 channels). Used for image inputs "
                      "(image-to-image, training), not in plain text-to-image sampling.")
    M.node(enc, "conv_in", "Conv in", "linear", module="vae.encoder.conv_in", desc="3→128 channels.")
    for i in range(len(ch)):
        b = M.node(enc, f"down{i}", f"Down block {i}", "group", module=f"vae.encoder.down_blocks.{i}", layout="chain",
                   desc=f"{cfg['layers_per_block']} ResNets at {ch[i]} channels" + (", then stride-2 conv." if i < len(ch) - 1 else "."))
        for j in range(cfg["layers_per_block"]):
            resnet(b, f"resnet{j}", f"vae.encoder.down_blocks.{i}.resnets.{j}", f"ResNet {j}")
        if f"vae.encoder.down_blocks.{i}.downsamplers.0.conv.weight" in M.W:
            M.node(b, "down", "Downsample conv", "linear", module=f"vae.encoder.down_blocks.{i}.downsamplers.0.conv",
                   desc="3×3 conv, stride 2.")
    mid(enc, "vae.encoder.mid_block")
    M.node(enc, "conv_norm_out", "GroupNorm out", "norm", module="vae.encoder.conv_norm_out", desc="GroupNorm(32).")
    M.node(enc, "conv_out", "Conv out", "linear", module="vae.encoder.conv_out", desc="512→32: mean and log-variance of 16 latent channels.")
    op(M, enc, "scale", "Shift and scale", f"z = (sample − {cfg['shift_factor']}) × {cfg['scaling_factor']}, done in the "
       "image-to-image pipelines (e.g. pipeline_flux_img2img).")

    dec = M.node(k, "decoder", "Decoder", "block", module="vae.decoder", layout="chain",
                 desc="Latent → RGB image. This is the part used after sampling.")
    op(M, dec, "unscale", "Unscale", f"z / {cfg['scaling_factor']} + {cfg['shift_factor']}, done in the pipeline before vae.decode.")
    M.node(dec, "conv_in", "Conv in", "linear", module="vae.decoder.conv_in", desc="16→512 channels.")
    mid(dec, "vae.decoder.mid_block")
    rch = list(reversed(ch))
    for i in range(len(ch)):
        b = M.node(dec, f"up{i}", f"Up block {i}", "group", module=f"vae.decoder.up_blocks.{i}", layout="chain",
                   desc=f"{cfg['layers_per_block'] + 1} ResNets to {rch[i]} channels" + (", then 2× upsample + conv." if i < len(ch) - 1 else "."))
        for j in range(cfg["layers_per_block"] + 1):
            resnet(b, f"resnet{j}", f"vae.decoder.up_blocks.{i}.resnets.{j}", f"ResNet {j}")
        if f"vae.decoder.up_blocks.{i}.upsamplers.0.conv.weight" in M.W:
            M.node(b, "up", "Upsample conv", "linear", module=f"vae.decoder.up_blocks.{i}.upsamplers.0.conv",
                   desc="Nearest 2× upsample then 3×3 conv.")
    M.node(dec, "conv_norm_out", "GroupNorm out", "norm", module="vae.decoder.conv_norm_out", desc="GroupNorm(32).")
    M.node(dec, "conv_out", "Conv out", "linear", module="vae.decoder.conv_out", desc="128→3 RGB.")
    M.layout("vae_root", place={"encoder": [1, 0], "decoder": [3, 0]},
             ports={"img": ["image 3×1024×1024", 0, 0], "z": ["latent 16×128×128", 2, 0], "out": ["image", 4, 0]},
             edges=[["@img", "encoder", ""], ["encoder", "@z", ""], ["@z", "decoder", ""], ["decoder", "@out", ""]])
    return k


# ----------------------------------------------------------------------------------------------
# FLUX.1-dev
# ----------------------------------------------------------------------------------------------
def build_flux(root_dir):
    tcfg = config(f"{root_dir}/transformer/config.json")
    W = {}
    W.update(headers(f"{root_dir}/transformer/*.safetensors", "transformer."))
    W.update(headers(f"{root_dir}/text_encoder/*.safetensors", "text_encoder."))
    W.update(headers(f"{root_dir}/text_encoder_2/*.safetensors", "text_encoder_2."))
    W.update(headers(f"{root_dir}/vae/*.safetensors", "vae."))
    O = headers(f"{root_dir}/flux1-dev.safetensors")
    M = Model("flux1-dev", "FLUX.1-dev", W, O)
    H, hd = tcfg["num_attention_heads"], tcfg["attention_head_dim"]
    D = H * hd
    NT, NI = 512, 4096  # text tokens (max_sequence_length default), image tokens at 1024×1024
    hidden = 4 * D
    T = "transformer"

    R = M.node(None, "flux1-dev", "FLUX.1-dev", "model", code="FluxPipeline", layout="flux_root",
               desc="Black Forest Labs' 12-billion-parameter rectified-flow transformer for text-to-image, "
                    "trained with guidance distillation: the guidance scale is an input of the network, so each "
                    "sampling step is one forward pass, without classifier-free guidance.",
               facts=[["pipeline", "FluxPipeline (diffusers)"], ["text encoders", "CLIP ViT-L/14 text (pooled only), T5-XXL encoder"],
                      ["denoiser", "FluxTransformer2DModel: 19 double-stream + 38 single-stream blocks"],
                      ["hidden size", f"{D} = {H} heads × {hd}"], ["latent", "16 × H/8 × W/8, packed 2×2 into 64-dim tokens"],
                      ["sampling in the model card example", "50 steps, guidance 3.5"]])
    op(M, R, "tokenizer", "CLIP tokenizer", "CLIPTokenizer. Pads or truncates to 77 tokens (padding='max_length').", code="tokenizer")
    op(M, R, "tokenizer_2", "T5 tokenizer", f"T5TokenizerFast. Pads or truncates to {NT} tokens (max_sequence_length default 512).",
       code="tokenizer_2")
    clip_text(M, R, "text_encoder", "CLIP-L text encoder", "text_encoder", config(f"{root_dir}/text_encoder/config.json"),
              desc="OpenAI CLIP ViT-L/14 text tower (CLIPTextModel, no projection). FLUX uses only its pooled vector "
                   "(pooler_output, 768). Per-token outputs are not used.",
              used="pooler_output (768) → pooled_projections", with_proj=False)
    t5_encoder(M, R, "text_encoder_2", "T5-XXL encoder", "text_encoder_2", config(f"{root_dir}/text_encoder_2/config.json"),
               desc=f"google/t5-v1_1-xxl encoder (T5EncoderModel). Its {NT} per-token outputs (4096-dim) become the "
                    "DiT's text stream through context_embedder.",
               used=f"last_hidden_state {NT}×4096 → encoder_hidden_states", seq=NT)
    op(M, R, "pack", "Pack latents 2×2", f"_pack_latents: latent 16×128×128 → 64×64 patches of 2×2×16 = 64 values → "
       f"{NI} tokens × 64. Patchify happens here in the pipeline; the transformer has patch_size=1.",
       facts=[["img_ids", "(0, row, col) for each of the 64×64 positions"], ["txt_ids", f"all zeros, {NT}×3"]],
       io=f"[B, 16, 128, 128] → [B, {NI}, 64]", code="_pack_latents")
    build_flux_dit(M, R, tcfg, D, H, hd, NT, NI, hidden)
    op(M, R, "scheduler", "Flow-matching Euler scheduler", "FlowMatchEulerDiscreteScheduler: x ← x + (σ_next − σ)·v "
       "each step, where v is the transformer output.",
       facts=[["shift", "3.0 with dynamic shifting: μ grows with image token count (base 0.5 at 256 tokens, 1.15 at 4096)"],
              ["steps in the model card example", 50]], code="scheduler")
    op(M, R, "unpack", "Unpack latents", f"_unpack_latents: {NI}×64 → 16×128×128.", io=f"[B, {NI}, 64] → [B, 16, 128, 128]",
       code="_unpack_latents")
    vae(M, R, "vae", config(f"{root_dir}/vae/config.json"),
        desc="16-channel AutoencoderKL with 8× downsampling. In text-to-image sampling only the decoder runs, once, at the end.")
    M.layout("flux_root",
             place={"tokenizer": [1, 0], "text_encoder": [2, 0], "tokenizer_2": [1, 1], "text_encoder_2": [2, 1],
                    "pack": [2, 2], "transformer": [3, 0, 1, 3], "scheduler": [4, 1], "unpack": [4, 2], "vae": [5, 2]},
             ports={"prompt": ["prompt", 0, 0.5], "noise": ["latent x_t (noise at start)", 1, 2],
                    "tg": ["timestep t, guidance 3.5", 2, 3], "img": ["image", 6, 2]},
             frames=[["Text encoders", 1, 0, 2, 1]],
             edges=[["@prompt", "tokenizer", ""], ["@prompt", "tokenizer_2", ""], ["tokenizer", "text_encoder", "77 ids"],
                    ["tokenizer_2", "text_encoder_2", f"{NT} ids"], ["text_encoder", "transformer", "pooled 768"],
                    ["text_encoder_2", "transformer", f"{NT}×4096"], ["@noise", "pack", ""], ["pack", "transformer", f"{NI}×64"],
                    ["@tg", "transformer", "", "cond"], ["transformer", "scheduler", "velocity v"],
                    ["scheduler", "pack", "next x_t", "loop"], ["scheduler", "unpack", "final"], ["unpack", "vae", "decode"],
                    ["vae", "@img", ""]])
    return M


def build_flux_dit(M, R, tcfg, D, H, hd, NT, NI, hidden):
    T = "transformer"
    nd, ns = tcfg["num_layers"], tcfg["num_single_layers"]
    dit = M.node(R, "transformer", "DiT (FluxTransformer2DModel)", "dit", code="transformer", module=T, layout="flux_dit",
                 desc=f"Rectified-flow transformer. {nd} double-stream blocks keep separate weights for text and image "
                      f"tokens and meet only in joint attention; then {ns} single-stream blocks process the concatenated "
                      "[text; image] sequence with one set of weights.",
                 facts=[["hidden", f"{D} ({H} heads × {hd})"], ["double-stream blocks", nd], ["single-stream blocks", ns],
                        ["positions", "RoPE on Q and K, axes (16, 56, 56), θ = 10000"],
                        ["tokens at 1024²", f"text {NT} + image {NI} = {NT + NI}"], ["source", "diffusers transformer_flux.py"]])
    linear(M, dit, "x_embedder", "Image token embedder", f"{T}.x_embedder", "Projects each packed 64-dim latent token to the hidden size.",
           stream="image", orig={"key": "img_in"}, io=f"[B, {NI}, 64] → [B, {NI}, {D}]", expect=[D, 64])
    linear(M, dit, "context_embedder", "Text token embedder", f"{T}.context_embedder",
           "Projects T5 outputs (4096) to the hidden size; this starts the text stream.", stream="text",
           orig={"key": "txt_in"}, io=f"[B, {NT}, 4096] → [B, {NT}, {D}]", expect=[D, 4096])
    tt = M.node(dit, "time_text_embed", "Timestep + guidance + pooled embedding", "embed", module=f"{T}.time_text_embed",
                desc="CombinedTimestepGuidanceTextProjEmbeddings. temb = MLP(sin(t·1000)) + MLP(sin(guidance·1000)) + "
                     "MLP(pooled CLIP). temb conditions every block through AdaLN modulation.",
                stream="cond", layout="flux_tte", io=f"t, guidance, pooled [B, 768] → temb [B, {D}]")
    op(M, tt, "time_proj", "Sinusoidal projection", "Timesteps(256, flip_sin_to_cos=True, shift 0). Used for both "
       "the timestep and the guidance value (each multiplied by 1000 first in the forward pass).", code="time_proj")
    for key, title, orig in (("timestep_embedder", "Timestep MLP", ("time_in.in_layer", "time_in.out_layer")),
                             ("guidance_embedder", "Guidance MLP", ("guidance_in.in_layer", "guidance_in.out_layer")),
                             ("text_embedder", "Pooled-text MLP", ("vector_in.in_layer", "vector_in.out_layer"))):
        e = M.node(tt, key, title, "embed", module=f"{T}.time_text_embed.{key}", layout="mlp2",
                   desc="linear_1 → SiLU → linear_2." + (" Input is the CLIP pooled vector (768)." if key == "text_embedder" else
                                                         " Input is the 256-dim sinusoidal code."))
        linear(M, e, "linear_1", "linear_1", f"{T}.time_text_embed.{key}.linear_1", "First Linear.", orig={"key": orig[0]})
        op(M, e, "act", "SiLU", "SiLU activation.")
        linear(M, e, "linear_2", "linear_2", f"{T}.time_text_embed.{key}.linear_2", "Second Linear.", orig={"key": orig[1]})
    op(M, tt, "sum", "Sum", "temb = timestep_emb + guidance_emb + pooled_text_emb.", code="+")
    M.layout("mlp2", place={"linear_1": [1, 0], "act": [2, 0], "linear_2": [3, 0]}, ports={"in": ["in", 0, 0], "out": ["out", 4, 0]},
             edges=[["@in", "linear_1", ""], ["linear_1", "act", ""], ["act", "linear_2", ""], ["linear_2", "@out", ""]])
    M.layout("flux_tte", place={"time_proj": [1, 0.5], "timestep_embedder": [2, 0], "guidance_embedder": [2, 1],
                                "text_embedder": [2, 2], "sum": [3, 1]},
             ports={"t": ["timestep t", 0, 0], "g": ["guidance", 0, 1], "pooled": ["pooled CLIP 768", 0, 2], "out": ["temb", 4, 1]},
             edges=[["@t", "time_proj", ""], ["@g", "time_proj", ""], ["time_proj", "timestep_embedder", "256"],
                    ["time_proj", "guidance_embedder", "256"], ["@pooled", "text_embedder", ""], ["timestep_embedder", "sum", ""],
                    ["guidance_embedder", "sum", ""], ["text_embedder", "sum", ""], ["sum", "@out", ""]])
    pe = M.node(dit, "pos_embed", "Rotary position embedding (RoPE)", "embed", code="pos_embed", module=f"{T}.pos_embed",
                status="C", layout="flux_rope",
                desc="FluxPosEmbed: cos/sin tables from 3-axis position ids, computed once per forward and applied to "
                     "Q and K inside every attention layer (after QK-norm). No weights.",
                facts=[["axes", "16 + 56 + 56 = 128 = head dim"], ["θ", 10000], ["ids", "torch.cat((txt_ids, img_ids))"],
                       ["text tokens", "all ids 0 → identity rotation: text has no position signal in the DiT"]])
    op(M, pe, "ids", "Position ids", f"txt_ids: zeros [{NT}, 3]; img_ids: (0, row, col) for the 64×64 grid. Concatenated text first.")
    op(M, pe, "axis0", "Axis 0 (16 dims)", "Rotary frequencies on id[0]; it is 0 for every token in text-to-image.")
    op(M, pe, "axis1", "Axis 1 (56 dims)", "Rotary frequencies on the row index.")
    op(M, pe, "axis2", "Axis 2 (56 dims)", "Rotary frequencies on the column index.")
    M.layout("flux_rope", place={"ids": [0, 1], "axis0": [1, 0], "axis1": [1, 1], "axis2": [1, 2]},
             ports={"out": ["cos, sin [4608, 128]", 2, 1]},
             edges=[["ids", "axis0", ""], ["ids", "axis1", ""], ["ids", "axis2", ""], ["axis0", "@out", ""],
                    ["axis1", "@out", ""], ["axis2", "@out", ""]])

    # double-stream blocks
    gd = M.node(dit, "double_blocks", f"Double-stream blocks ×{nd}", "group", code="transformer_blocks", rep=nd,
                layout="flux_double_group", module=f"{T}.transformer_blocks",
                desc="FluxTransformerBlock ×19. Text and image tokens have separate norms, modulation, Q/K/V, output "
                     "projections and MLPs; they interact only in the joint attention.")
    M.layout("flux_double_group", place={str(i): p for i, p in enumerate(snake_grid(nd, 7))},
             edges=[[str(i), str(i + 1), ""] for i in range(nd - 1)],
             ports={})
    for i in range(nd):
        flux_double_block(M, gd, i, D, H, hd, NT, NI, hidden)
    gs = M.node(dit, "single_blocks", f"Single-stream blocks ×{ns}", "group", code="single_transformer_blocks", rep=ns,
                layout="flux_single_group", module=f"{T}.single_transformer_blocks",
                desc=f"FluxSingleTransformerBlock ×38 on the joint sequence [text; image] ({NT + NI} tokens). Attention and "
                     "MLP run in parallel from the same normalized input.")
    M.layout("flux_single_group", place={str(i): p for i, p in enumerate(snake_grid(ns, 8))},
             edges=[[str(i), str(i + 1), ""] for i in range(ns - 1)])
    for i in range(ns):
        flux_single_block(M, gs, i, D, H, hd, NT, NI, hidden, last=(i == ns - 1))
    op(M, dit, "drop_text", "Keep image tokens", f"After the last single block the {NT} text rows are dropped; only image tokens "
       "go to the output layer.", io=f"[B, {NT + NI}, {D}] → [B, {NI}, {D}]", code="split")
    no = adaln(M, dit, "norm_out", "Output AdaLN", f"{T}.norm_out", ["scale", "shift"], D, stream="image",
               desc="AdaLayerNormContinuous: LayerNorm(x)·(1 + scale) + shift from temb. No gate.",
               orig_key="final_layer.adaLN_modulation.1", orig_order=[1, 0], continuous=True)
    M.nodes[no]["note"] = ("Chunk order differs between formats: diffusers splits (scale, shift); the original BFL "
                           "checkpoint stores (shift, scale). Checked: diffusers rows 0–3071 equal original rows 3072–6143.")
    linear(M, dit, "proj_out", "Output projection", f"{T}.proj_out", "Maps each image token to 64 values = the predicted "
           "velocity for one packed 2×2×16 latent patch.", stream="image", orig={"key": "final_layer.linear"},
           io=f"[B, {NI}, {D}] → [B, {NI}, 64]", expect=[64, D])
    M.layout("flux_dit",
             place={"x_embedder": [1, 0], "context_embedder": [1, 1], "time_text_embed": [1, 2.6], "pos_embed": [1, 3.8],
                    "double_blocks": [2, 0, 1, 2], "single_blocks": [3, 0, 1, 2], "drop_text": [4, 0.5],
                    "norm_out": [5, 0.5], "proj_out": [6, 0.5]},
             ports={"lat": [f"packed latents {NI}×64", 0, 0], "txt": [f"T5 {NT}×4096", 0, 1],
                    "tg": ["t, guidance, pooled", 0, 2.6], "ids": ["txt_ids, img_ids", 0, 3.8], "out": [f"velocity {NI}×64", 7, 0.5]},
             frames=[["Embedding and conditioning", 1, 0, 1, 3.8]],
             edges=[["@lat", "x_embedder", ""], ["@txt", "context_embedder", ""], ["@tg", "time_text_embed", ""],
                    ["@ids", "pos_embed", ""], ["x_embedder", "double_blocks", f"image {NI}×{D}"],
                    ["context_embedder", "double_blocks", f"text {NT}×{D}"], ["time_text_embed", "double_blocks", "temb", "cond"],
                    ["time_text_embed", "single_blocks", "temb", "cond"], ["time_text_embed", "norm_out", "temb", "cond"],
                    ["pos_embed", "double_blocks", "RoPE", "cond"], ["pos_embed", "single_blocks", "RoPE", "cond"],
                    ["double_blocks", "single_blocks", "text + image"], ["single_blocks", "drop_text", f"{NT + NI}×{D}"],
                    ["drop_text", "norm_out", f"{NI}×{D}"], ["norm_out", "proj_out", ""], ["proj_out", "@out", ""]])


def flux_double_block(M, gd, i, D, H, hd, NT, NI, hidden):
    T = "transformer"
    b = f"{T}.transformer_blocks.{i}"
    ob = f"double_blocks.{i}"
    bk = M.node(gd, str(i), f"Double block {i}", "block", code=f"transformer_blocks.{i}", module=b, layout="flux_double",
                desc="Two parallel streams with their own weights (image: norm1, ff; text: norm1_context, ff_context) "
                     "joined by one joint attention over the concatenated sequence.",
                orig={"key": ob, "whole": True})
    six = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]
    adaln(M, bk, "norm1", "AdaLN-Zero (image)", f"{b}.norm1", six, D, stream="image",
          desc="AdaLayerNormZero for image tokens: 6 modulation vectors from temb.", orig_key=f"{ob}.img_mod.lin")
    adaln(M, bk, "norm1_context", "AdaLN-Zero (text)", f"{b}.norm1_context", six, D, stream="text",
          desc="AdaLayerNormZero for text tokens: its own 6 modulation vectors from temb.", orig_key=f"{ob}.txt_mod.lin")
    flux_joint_attention(M, bk, b, ob, D, H, hd, NT, NI)
    op(M, bk, "res_attn", "Gate + residual (image)", "x ← x + gate_msa ⊙ attn_out.", stream="image", code="+ gate_msa·")
    op(M, bk, "res_attn_ctx", "Gate + residual (text)", "c ← c + c_gate_msa ⊙ context_attn_out.", stream="text", code="+ c_gate_msa·")
    op(M, bk, "norm2", "LayerNorm (image)", "nn.LayerNorm without affine, eps 1e-6.", stream="image", code="norm2", kind="norm",
       module=f"{b}.norm2")
    op(M, bk, "mod2", "Modulate (image MLP)", "x̂ = norm2(x)·(1 + scale_mlp) + shift_mlp.", stream="image", code="(1+scale)·x̂+shift")
    feedforward(M, bk, "ff", "MLP (image)", f"{b}.ff", D, hidden, stream="image", orig_fc1=f"{ob}.img_mlp.0", orig_fc2=f"{ob}.img_mlp.2")
    op(M, bk, "res_ff", "Gate + residual (image)", "x ← x + gate_mlp ⊙ MLP(x̂).", stream="image", code="+ gate_mlp·")
    op(M, bk, "norm2_context", "LayerNorm (text)", "nn.LayerNorm without affine, eps 1e-6.", stream="text", code="norm2_context",
       kind="norm", module=f"{b}.norm2_context")
    op(M, bk, "mod2_ctx", "Modulate (text MLP)", "ĉ = norm2_context(c)·(1 + c_scale_mlp) + c_shift_mlp.", stream="text",
       code="(1+scale)·ĉ+shift")
    feedforward(M, bk, "ff_context", "MLP (text)", f"{b}.ff_context", D, hidden, stream="text",
                orig_fc1=f"{ob}.txt_mlp.0", orig_fc2=f"{ob}.txt_mlp.2")
    op(M, bk, "res_ff_ctx", "Gate + residual (text)", "c ← c + c_gate_mlp ⊙ MLP(ĉ).", stream="text", code="+ c_gate_mlp·")
    M.layout("flux_double",
             place={"norm1": [1, 0], "attn": [2, 0, 1, 3], "res_attn": [3, 0], "norm2": [4, 0], "mod2": [5, 0], "ff": [6, 0],
                    "res_ff": [7, 0], "norm1_context": [1, 2], "res_attn_ctx": [3, 2], "norm2_context": [4, 2],
                    "mod2_ctx": [5, 2], "ff_context": [6, 2], "res_ff_ctx": [7, 2]},
             ports={"img": [f"image {NI}×{D}", 0, 0], "temb": ["temb", 0, 1], "txt": [f"text {NT}×{D}", 0, 2],
                    "img_out": ["image out", 8, 0], "txt_out": ["text out", 8, 2]},
             frames=[["Image stream", 1, 0, 7, 0], ["Text stream", 1, 2, 7, 2]],
             edges=[["@img", "norm1", ""], ["@txt", "norm1_context", ""], ["@temb", "norm1", "", "cond"],
                    ["@temb", "norm1_context", "", "cond"], ["norm1", "attn", "x̂"], ["norm1_context", "attn", "ĉ"],
                    ["attn", "res_attn", "image out"], ["attn", "res_attn_ctx", "text out"],
                    ["@img", "res_attn", "residual", "res"], ["@txt", "res_attn_ctx", "residual", "res"],
                    ["norm1", "res_attn", "gate_msa", "cond"], ["norm1_context", "res_attn_ctx", "gate", "cond"],
                    ["res_attn", "norm2", ""], ["norm2", "mod2", ""], ["mod2", "ff", ""], ["ff", "res_ff", ""],
                    ["res_attn", "res_ff", "residual", "res"], ["norm1", "mod2", "shift/scale_mlp", "cond"],
                    ["res_attn_ctx", "norm2_context", ""], ["norm2_context", "mod2_ctx", ""], ["mod2_ctx", "ff_context", ""],
                    ["ff_context", "res_ff_ctx", ""], ["res_attn_ctx", "res_ff_ctx", "residual", "res"],
                    ["norm1_context", "mod2_ctx", "shift/scale", "cond"],
                    ["res_ff", "@img_out", ""], ["res_ff_ctx", "@txt_out", ""]])


def flux_joint_attention(M, bk, b, ob, D, H, hd, NT, NI):
    a = M.node(bk, "attn", "Joint attention", "attention", code="attn", module=f"{b}.attn", layout="flux_joint_attn",
               desc=f"FluxAttention with FluxAttnProcessor. Image and text tokens get their own Q/K/V projections and "
                    f"QK-norms, are concatenated as [text; image] ({NT + NI} tokens), RoPE is applied to Q and K, and one "
                    "attention runs over the whole sequence. The result is split back and each part gets its own output projection.",
               facts=[["heads", f"{H} × {hd}"], ["sequence order", "[text; image] (torch.cat([encoder_query, query]))"],
                      ["QK-norm", "RMSNorm over head dim (128), eps 1e-6, learned scale"], ["mask", "none"]])
    for s, (nm, tag) in enumerate((("to_q", "Q"), ("to_k", "K"), ("to_v", "V"))):
        linear(M, a, nm, f"{tag} projection (image)", f"{b}.attn.{nm}",
               f"{tag} for image tokens. Head h uses rows [h·{hd}, (h+1)·{hd}).", stream="image", kind="qkv",
               orig={"key": f"{ob}.img_attn.qkv", "rows": [s * D, (s + 1) * D]},
               heads={"n": H, "d": hd, "axis": 0, "orig": s * D}, io=f"[B, {NI}, {D}] → [B, {NI}, {D}]", expect=[D, D])
    for s, (nm, tag) in enumerate((("add_q_proj", "Q"), ("add_k_proj", "K"), ("add_v_proj", "V"))):
        linear(M, a, nm, f"{tag} projection (text)", f"{b}.attn.{nm}",
               f"{tag} for text tokens. Head h uses rows [h·{hd}, (h+1)·{hd}).", stream="text", kind="qkv",
               orig={"key": f"{ob}.txt_attn.qkv", "rows": [s * D, (s + 1) * D]},
               heads={"n": H, "d": hd, "axis": 0, "orig": s * D}, io=f"[B, {NT}, {D}] → [B, {NT}, {D}]", expect=[D, D])
    for nm, t, st, ok in (("norm_q", "QK-norm Q (image)", "image", f"{ob}.img_attn.norm.query_norm.scale"),
                          ("norm_k", "QK-norm K (image)", "image", f"{ob}.img_attn.norm.key_norm.scale"),
                          ("norm_added_q", "QK-norm Q (text)", "text", f"{ob}.txt_attn.norm.query_norm.scale"),
                          ("norm_added_k", "QK-norm K (text)", "text", f"{ob}.txt_attn.norm.key_norm.scale")):
        M.node(a, nm, t, "norm", module=f"{b}.attn.{nm}", stream=st, orig={"key": ok},
               desc="RMSNorm applied per head (over the 128 dims) after splitting into heads; learned scale, eps 1e-6.")
    op(M, a, "concat", "Concatenate [text; image]", f"Q, K and V of both streams are joined along the sequence: "
       f"text rows 0–{NT - 1}, image rows {NT}–{NT + NI - 1}.", io=f"→ [B, {NT + NI}, {H}, {hd}]", code="cat")
    op(M, a, "rope", "Apply RoPE to Q, K", "apply_rotary_emb on Q and K with the cos/sin from pos_embed. Text positions "
       "are 0, so text Q/K are unchanged; image Q/K are rotated by (row, col). V is not rotated.", code="apply_rotary_emb")
    sdpa(M, a, "sdpa", n_heads=H, hd=hd, n_q=NT + NI, n_k=NT + NI,
         desc="One attention over the joint sequence. Every token attends to every text and image token.",
         quadrants=f"text->text {NT}×{NT}, text->image {NT}×{NI}, image->text {NI}×{NT}, image->image {NI}×{NI}",
         layout_key="sdpa_joint",
         seq=[dict(name="text", n=NT, q="add_q_proj → norm_added_q (RoPE at position 0 = unchanged)",
                   k="add_k_proj → norm_added_k (RoPE at position 0 = unchanged)", v="add_v_proj"),
              dict(name="image", n=NI, q="to_q → norm_q → RoPE (row, col)", k="to_k → norm_k → RoPE (row, col)", v="to_v")])
    op(M, a, "split", "Split text / image", f"split_with_sizes([{NT}, {NI}]): first {NT} rows go to the text stream.", code="split")
    linear(M, a, "to_out", "Output projection (image)", f"{b}.attn.to_out.0", "Image-stream attention output projection "
           f"(to_out.0; to_out.1 is Dropout p=0). Head h feeds input columns [h·{hd}, (h+1)·{hd}).", stream="image",
           orig={"key": f"{ob}.img_attn.proj"}, heads={"n": H, "d": hd, "axis": 1}, code="to_out.0", expect=[D, D])
    linear(M, a, "to_add_out", "Output projection (text)", f"{b}.attn.to_add_out", "Text-stream attention output projection. "
           f"Head h feeds input columns [h·{hd}, (h+1)·{hd}).", stream="text", orig={"key": f"{ob}.txt_attn.proj"},
           heads={"n": H, "d": hd, "axis": 1}, expect=[D, D])
    M.layout("flux_joint_attn",
             place={"to_q": [1, 0], "to_k": [1, 1], "to_v": [1, 2], "add_q_proj": [1, 3.2], "add_k_proj": [1, 4.2],
                    "add_v_proj": [1, 5.2], "norm_q": [2, 0], "norm_k": [2, 1], "norm_added_q": [2, 3.2],
                    "norm_added_k": [2, 4.2], "concat": [3, 2.6], "rope": [4, 1.6], "sdpa": [5, 2.6], "split": [6, 2.6],
                    "to_out": [7, 1], "to_add_out": [7, 4.2]},
             ports={"img": ["image x̂", 0, 1], "txt": ["text ĉ", 0, 4.2], "pe": ["RoPE cos/sin", 4, 3.6],
                    "img_out": ["image attn out", 8, 1], "txt_out": ["text attn out", 8, 4.2]},
             frames=[["Image tokens", 1, 0, 2, 2], ["Text tokens", 1, 3.2, 2, 5.2]],
             edges=[["@img", "to_q", ""], ["@img", "to_k", ""], ["@img", "to_v", ""], ["@txt", "add_q_proj", ""],
                    ["@txt", "add_k_proj", ""], ["@txt", "add_v_proj", ""], ["to_q", "norm_q", ""], ["to_k", "norm_k", ""],
                    ["add_q_proj", "norm_added_q", ""], ["add_k_proj", "norm_added_k", ""], ["norm_q", "concat", "Q"],
                    ["norm_k", "concat", "K"], ["to_v", "concat", "V"], ["norm_added_q", "concat", "Q"],
                    ["norm_added_k", "concat", "K"], ["add_v_proj", "concat", "V"], ["concat", "rope", "Q, K"],
                    ["@pe", "rope", "", "cond"], ["rope", "sdpa", "Q, K"], ["concat", "sdpa", "V"], ["sdpa", "split", ""],
                    ["split", "to_out", "image rows"], ["split", "to_add_out", "text rows"], ["to_out", "@img_out", ""],
                    ["to_add_out", "@txt_out", ""]])


def flux_single_block(M, gs, i, D, H, hd, NT, NI, hidden, last):
    T = "transformer"
    b = f"{T}.single_transformer_blocks.{i}"
    ob = f"single_blocks.{i}"
    bk = M.node(gs, str(i), f"Single block {i}", "block", code=f"single_transformer_blocks.{i}", module=b, layout="flux_single",
                desc="One stream: x̂ = AdaLN(x); attention(x̂) and MLP(x̂) run in parallel; their outputs are concatenated "
                     "and projected by one Linear (proj_out); x ← x + gate ⊙ proj_out(…).",
                orig={"key": ob, "whole": True},
                note=("Last single block: its text rows are dropped right after it, so text-token queries here do not "
                      "reach the output (text keys and values still do, through image queries).") if last else None)
    op(M, bk, "concat_in", "Concatenate [text; image]", f"torch.cat([encoder_hidden_states, hidden_states]) → {NT + NI} tokens.",
       code="cat", stream="joint")
    adaln(M, bk, "norm", "AdaLN-Zero (single)", f"{b}.norm", ["shift_msa", "scale_msa", "gate_msa"], D, stream="joint",
          desc="AdaLayerNormZeroSingle: 3 modulation vectors; one shared shift/scale for the attention and MLP branches.",
          orig_key=f"{ob}.modulation.lin")
    a = M.node(bk, "attn", "Self-attention (joint sequence)", "attention", module=f"{b}.attn", layout="flux_single_attn",
               desc="FluxAttention(pre_only=True): Q/K/V + QK-norm + RoPE + attention, with no output projection of its own; "
                    "the output projection is the first 3072 input columns of proj_out.",
               facts=[["heads", f"{H} × {hd}"], ["tokens", f"{NT + NI} ([text; image])"], ["weights", "shared by text and image tokens"]],
               stream="joint")
    for s, (nm, tag) in enumerate((("to_q", "Q"), ("to_k", "K"), ("to_v", "V"))):
        linear(M, a, nm, f"{tag} projection", f"{b}.attn.{nm}", f"{tag} for all {NT + NI} tokens (one weight for text and image). "
               f"Head h uses rows [h·{hd}, (h+1)·{hd}).", stream="joint", kind="qkv",
               orig={"key": f"{ob}.linear1", "rows": [s * D, (s + 1) * D]},
               heads={"n": H, "d": hd, "axis": 0, "orig": s * D}, io=f"[B, {NT + NI}, {D}] → [B, {NT + NI}, {D}]", expect=[D, D],
               note=("In this last block only image-token rows of Q matter for the output." if (last and nm == "to_q") else None))
    for nm, t, ok in (("norm_q", "QK-norm Q", f"{ob}.norm.query_norm.scale"), ("norm_k", "QK-norm K", f"{ob}.norm.key_norm.scale")):
        M.node(a, nm, t, "norm", module=f"{b}.attn.{nm}", stream="joint", orig={"key": ok},
               desc="RMSNorm per head over 128 dims, learned scale, eps 1e-6.")
    op(M, a, "rope", "Apply RoPE to Q, K", "Same cos/sin as the double blocks; text positions are 0.", code="apply_rotary_emb")
    sdpa(M, a, "sdpa", n_heads=H, hd=hd, n_q=NT + NI, n_k=NT + NI, desc="Attention over the joint sequence.",
         quadrants=f"text->text {NT}×{NT}, text->image {NT}×{NI}, image->text {NI}×{NT}, image->image {NI}×{NI}",
         layout_key="sdpa_joint",
         seq=[dict(name="text", n=NT, q="to_q (shared) → norm_q, RoPE at position 0", k="to_k (shared) → norm_k, RoPE at position 0",
                   v="to_v (shared)",
                   dead=("Last single block: text rows are dropped right after this block, so these query rows do not "
                         "reach the output.") if last else None),
              dict(name="image", n=NI, q="to_q (shared) → norm_q → RoPE (row, col)", k="to_k (shared) → norm_k → RoPE (row, col)",
                   v="to_v (shared)")])
    M.layout("flux_single_attn",
             place={"to_q": [1, 0], "to_k": [1, 1], "to_v": [1, 2], "norm_q": [2, 0], "norm_k": [2, 1], "rope": [3, 0.5],
                    "sdpa": [4, 1]},
             ports={"in": ["x̂", 0, 1], "pe": ["RoPE cos/sin", 3, 2], "out": [f"attn out {D} (no out-proj)", 5, 1]},
             edges=[["@in", "to_q", ""], ["@in", "to_k", ""], ["@in", "to_v", ""], ["to_q", "norm_q", ""], ["to_k", "norm_k", ""],
                    ["norm_q", "rope", "Q"], ["norm_k", "rope", "K"], ["@pe", "rope", "", "cond"], ["rope", "sdpa", "Q, K"],
                    ["to_v", "sdpa", "V"], ["sdpa", "@out", ""]])
    linear(M, bk, "proj_mlp", "MLP up projection", f"{b}.proj_mlp", f"{D}→{hidden}, in parallel with attention.",
           stream="joint", orig={"key": f"{ob}.linear1", "rows": [3 * D, 3 * D + hidden]}, expect=[hidden, D])
    op(M, bk, "act_mlp", "GELU (tanh)", "nn.GELU(approximate='tanh').", code="act_mlp")
    op(M, bk, "concat_mid", "Concatenate [attn; MLP]", f"Channel concat: {D} + {hidden} = {D + hidden}.", code="cat")
    po = linear(M, bk, "proj_out", "Fused output projection", f"{b}.proj_out",
                f"{D + hidden}→{D}. Columns 0–{D - 1} act on the attention output (the attention out-projection); "
                f"columns {D}–{D + hidden - 1} act on the MLP hidden (the MLP down-projection).",
                stream="joint", orig={"key": f"{ob}.linear2"}, expect=[D, D + hidden])
    M.nodes[po]["layout"] = "proj_out_parts"
    M.node(po, "attn_part", "Attention out-projection part", "linear", code=f"weight[:, 0:{D}]", module=f"{b}.proj_out",
           sl={"axis": 1, "range": [0, D]}, status="W", stream="joint", orig={"key": f"{ob}.linear2", "cols": [0, D]},
           heads={"n": H, "d": hd, "axis": 1},
           desc=f"The {D} input columns that read the attention output. Plays the role of to_out in the double blocks. "
                f"Head h feeds columns [h·{hd}, (h+1)·{hd}). The bias of proj_out is shared with the MLP part.")
    M.node(po, "mlp_part", "MLP down-projection part", "linear", code=f"weight[:, {D}:{D + hidden}]", module=f"{b}.proj_out",
           sl={"axis": 1, "range": [D, D + hidden]}, status="W", stream="joint", orig={"key": f"{ob}.linear2", "cols": [D, D + hidden]},
           desc=f"The {hidden} input columns that read the GELU output of proj_mlp.")
    M.layout("proj_out_parts", place={"attn_part": [1, 0], "mlp_part": [1, 1]},
             ports={"a": [f"attn out {D}", 0, 0], "m": [f"MLP hidden {hidden}", 0, 1], "out": [f"sum + bias → {D}", 2, 0.5]},
             edges=[["@a", "attn_part", ""], ["@m", "mlp_part", ""], ["attn_part", "@out", ""], ["mlp_part", "@out", ""]])
    op(M, bk, "res", "Gate + residual", "x ← x + gate_msa ⊙ proj_out(…).", code="+ gate·")
    op(M, bk, "split", "Split text / image", f"First {NT} rows back to text, the rest to image.", code="split")
    M.layout("flux_single",
             place={"concat_in": [1, 1], "norm": [2, 1], "attn": [3, -1.7, 1, 2.7], "proj_mlp": [3, 2], "act_mlp": [4, 2],
                    "concat_mid": [5, 1], "proj_out": [6, 1], "res": [7, 1], "split": [8, 1]},
             ports={"img": [f"image {NI}×{D}", 0, 0.5], "txt": [f"text {NT}×{D}", 0, 1.5], "temb": ["temb", 1, 0],
                    "img_out": ["image out", 9, 0.5], "txt_out": ["text out", 9, 1.5]},
             edges=[["@img", "concat_in", ""], ["@txt", "concat_in", ""], ["concat_in", "norm", f"{NT + NI}×{D}"],
                    ["@temb", "norm", "", "cond"], ["norm", "attn", "x̂"], ["norm", "proj_mlp", "x̂"], ["proj_mlp", "act_mlp", ""],
                    ["attn", "concat_mid", f"{D}"], ["act_mlp", "concat_mid", f"{hidden}"], ["concat_mid", "proj_out", f"{D + hidden}"],
                    ["proj_out", "res", ""], ["concat_in", "res", "residual", "res"], ["norm", "res", "gate_msa", "cond"],
                    ["res", "split", ""], ["split", "@img_out", ""], ["split", "@txt_out", ""]])


# ----------------------------------------------------------------------------------------------
# Stable Diffusion 3.5 Medium
# ----------------------------------------------------------------------------------------------
def build_sd35(root_dir):
    tcfg = config(f"{root_dir}/transformer/config.json")
    W = {}
    W.update(headers(f"{root_dir}/transformer/*.safetensors", "transformer."))
    W.update(headers(f"{root_dir}/text_encoder/*.safetensors", "text_encoder."))
    W.update(headers(f"{root_dir}/text_encoder_2/*.safetensors", "text_encoder_2."))
    W.update(headers(f"{root_dir}/text_encoder_3/*.safetensors", "text_encoder_3."))
    W.update(headers(f"{root_dir}/vae/*.safetensors", "vae."))
    O = {k[len("model.diffusion_model."):]: v for k, v in headers(f"{root_dir}/sd3.5_medium.safetensors").items()
         if k.startswith("model.diffusion_model.")}
    M = Model("sd35-medium", "SD3.5 Medium", W, O)
    H, hd = tcfg["num_attention_heads"], tcfg["attention_head_dim"]
    D = H * hd
    NL = tcfg["num_layers"]
    dual = set(tcfg["dual_attention_layers"])
    NT5 = 256
    NT, NI = 77 + NT5, 4096
    hidden = 4 * D
    T = "transformer"
    R = M.node(None, "sd35-medium", "SD3.5 Medium", "model", code="StableDiffusion3Pipeline", layout="sd_root",
               desc="Stability AI's MMDiT-X text-to-image model (the model card says 2.5 billion parameters; the "
                    "transformer weights hold 2.24 billion trained parameters plus a fixed 0.23-billion-value position "
                    "table). Three text encoders; a 24-block "
                    "joint-attention transformer whose first 13 blocks add an extra image-only self-attention; "
                    "classifier-free guidance at sampling time.",
               facts=[["pipeline", "StableDiffusion3Pipeline (diffusers)"],
                      ["text encoders", "CLIP ViT-L/14, OpenCLIP ViT-bigG/14, T5-XXL"],
                      ["denoiser", f"SD3Transformer2DModel: {NL} joint blocks, blocks 0–12 with dual attention"],
                      ["hidden size", f"{D} = {H} heads × {hd}"], ["latent", "16 × H/8 × W/8, patchified 2×2 inside the transformer"],
                      ["sampling in the model card example", "40 steps, CFG 4.5"]],
               note="The model card says both 'dual attention blocks in the first 12 transformer layers' and 'self-attention "
                    "modules in the first 13 layers'. The config (dual_attention_layers 0–12) and the weights (attn2 in "
                    "blocks 0–12) agree with 13.")
    op(M, R, "tokenizer", "CLIP-L tokenizer", "CLIPTokenizer, 77 tokens (padding='max_length').", code="tokenizer")
    op(M, R, "tokenizer_2", "CLIP-G tokenizer", "CLIPTokenizer, 77 tokens.", code="tokenizer_2")
    op(M, R, "tokenizer_3", "T5 tokenizer", f"T5TokenizerFast, {NT5} tokens (max_sequence_length default 256).", code="tokenizer_3")
    clip_text(M, R, "text_encoder", "CLIP-L text encoder", "text_encoder", config(f"{root_dir}/text_encoder/config.json"),
              desc="CLIP ViT-L/14 text tower with projection (CLIPTextModelWithProjection). SD3.5 uses its penultimate "
                   "per-token states (hidden_states[-2], 77×768) and its projected pooled vector (text_embeds, 768).",
              used="hidden_states[-2] (77×768) and text_embeds (768)", with_proj=True)
    clip_text(M, R, "text_encoder_2", "CLIP-G text encoder", "text_encoder_2", config(f"{root_dir}/text_encoder_2/config.json"),
              desc="OpenCLIP ViT-bigG/14 text tower with projection. Used like CLIP-L: hidden_states[-2] (77×1280) and text_embeds (1280).",
              used="hidden_states[-2] (77×1280) and text_embeds (1280)", with_proj=True)
    for comp, L in (("text_encoder", 12), ("text_encoder_2", 32)):
        last = M.nodes[f"sd35-medium/{comp}/layers/{L - 1}"]
        last["note"] = ("Last layer: its output reaches SD3.5 only through the pooled vector (final LayerNorm → EOS → "
                        "text_projection). The per-token path stops at hidden_states[-2], the output of the layer before.")
    t5_encoder(M, R, "text_encoder_3", "T5-XXL encoder", "text_encoder_3", config(f"{root_dir}/text_encoder_3/config.json"),
               desc=f"google/t5-v1_1-xxl encoder. Its {NT5} per-token outputs (4096) form the second part of the text sequence.",
               used=f"last_hidden_state {NT5}×4096", seq=NT5)
    op(M, R, "assemble", "Build text inputs", "Per-token: cat(CLIP-L 768, CLIP-G 1280) on channels → 77×2048, zero-padded to "
       f"77×4096, then cat with T5 on the sequence → [CLIP 77; T5 {NT5}] = {NT}×4096. Pooled: cat(text_embeds L, G) → 2048.",
       facts=[["text rows", f"0–76 CLIP (L and G side by side), 77–{NT - 1} T5"], ["pooled", "768 + 1280 = 2048"]],
       io=f"→ encoder_hidden_states [B, {NT}, 4096], pooled [B, 2048]", code="encode_prompt")
    build_sd_dit(M, R, tcfg, D, H, hd, NL, dual, NT, NI, hidden)
    op(M, R, "cfg", "Classifier-free guidance", "Conditional and unconditional inputs run as one batch of 2 each step; "
       "v = v_uncond + 4.5 (v_cond − v_uncond).", facts=[["guidance scale in the model card example", 4.5],
       ["skip-layer guidance", "optional (skip_guidance_layers argument, off by default); the model card recommends it"]],
       code="guidance")
    op(M, R, "scheduler", "Flow-matching Euler scheduler", "FlowMatchEulerDiscreteScheduler, shift 3.0, no dynamic shifting.",
       facts=[["steps in the model card example", 40]], code="scheduler")
    vae(M, R, "vae", config(f"{root_dir}/vae/config.json"),
        desc="16-channel AutoencoderKL with 8× downsampling (same layout as FLUX's VAE, different weights and scaling).")
    M.layout("sd_root",
             place={"tokenizer": [1, 0], "text_encoder": [2, 0], "tokenizer_2": [1, 1], "text_encoder_2": [2, 1],
                    "tokenizer_3": [1, 2], "text_encoder_3": [2, 2], "assemble": [3, 1], "transformer": [4, 0, 1, 4],
                    "cfg": [5, 1.5], "scheduler": [5, 2.5], "vae": [6, 2.5]},
             ports={"prompt": ["prompt", 0, 1], "noise": ["latent x_t 16×128×128", 3, 3], "t": ["timestep t", 3, 2.2],
                    "img": ["image", 7, 2.5]},
             frames=[["Text encoders", 1, 0, 2, 2]],
             edges=[["@prompt", "tokenizer", ""], ["@prompt", "tokenizer_2", ""], ["@prompt", "tokenizer_3", ""],
                    ["tokenizer", "text_encoder", ""], ["tokenizer_2", "text_encoder_2", ""], ["tokenizer_3", "text_encoder_3", ""],
                    ["text_encoder", "assemble", "77×768, 768"], ["text_encoder_2", "assemble", "77×1280, 1280"],
                    ["text_encoder_3", "assemble", f"{NT5}×4096"], ["assemble", "transformer", f"{NT}×4096, pooled 2048"],
                    ["@noise", "transformer", "latents"], ["@t", "transformer", "", "cond"], ["transformer", "cfg", "v (×2)"],
                    ["cfg", "scheduler", "v"], ["scheduler", "@noise", "next x_t", "loop"], ["scheduler", "vae", "final"],
                    ["vae", "@img", ""]])
    return M


def build_sd_dit(M, R, tcfg, D, H, hd, NL, dual, NT, NI, hidden):
    T = "transformer"
    dit = M.node(R, "transformer", "DiT (SD3Transformer2DModel, MMDiT-X)", "dit", code="transformer", module=T, layout="sd_dit",
                 desc=f"{NL} JointTransformerBlocks. Image and text tokens keep separate weights in every block and meet in "
                      "joint attention. Blocks 0–12 add a second, image-only self-attention (attn2). Block 23 updates only "
                      "the image stream.",
                 facts=[["hidden", f"{D} ({H} heads × {hd})"], ["blocks", f"{NL}: 13 MMDiT-X (0–12), 10 MMDiT (13–22), 1 final (23)"],
                        ["positions", "fixed 2D sin-cos table added at the input; no RoPE"],
                        ["QK-norm", "RMSNorm (qk_norm='rms_norm')"], ["tokens at 1024²", f"image {NI} + text {NT}"],
                        ["source", "diffusers transformer_sd3.py, attention.py (JointTransformerBlock)"]])
    pe = M.node(dit, "pos_embed", "Patch embedding + positions", "embed", module=f"{T}.pos_embed", layout="sd_patch",
                stream="image", desc="PatchEmbed: 2×2 conv patchify to 1536 channels, flatten, then add a center crop of a "
                                     "fixed 384×384 sin-cos position table.",
                io=f"[B, 16, 128, 128] → [B, {NI}, {D}]")
    M.node(pe, "proj", "Patchify conv", "linear", module=f"{T}.pos_embed.proj", stream="image", orig={"key": "x_embedder.proj"},
           desc="Conv2d 16→1536, kernel 2, stride 2: one token per 2×2 latent patch.")
    M.node(pe, "table", "Position table", "embed", code="pos_embed.pos_embed", module=f"{T}.pos_embed.pos_embed", own=True,
           status="W", orig={"key": "pos_embed"},
           desc="Fixed 2D sin-cos table for a 384×384 grid (147,456 × 1536), stored in the checkpoint as a buffer.")
    M.nodes["sd35-medium/transformer/pos_embed/table"]["shape"] = M.W[f"{T}.pos_embed.pos_embed"]
    M.buffers.add(f"{T}.pos_embed.pos_embed")
    M.nodes["sd35-medium/transformer/pos_embed/table"]["facts"] = [
        ["values", f"{prod(M.W[f'{T}.pos_embed.pos_embed']):,} (fixed, not counted as parameters)"]]
    op(M, pe, "crop", "Center crop", "cropped_pos_embed: take the central (H/2)×(W/2) window, 64×64 at 1024².")
    op(M, pe, "add", "Add", "tokens + positions.", code="+")
    M.layout("sd_patch", place={"proj": [1, 0], "table": [1, 1], "crop": [2, 1], "add": [3, 0]},
             ports={"in": ["latent 16×128×128", 0, 0], "out": [f"image tokens {NI}×{D}", 4, 0]},
             edges=[["@in", "proj", ""], ["proj", "add", "flatten"], ["table", "crop", ""], ["crop", "add", ""], ["add", "@out", ""]])
    tt = M.node(dit, "time_text_embed", "Timestep + pooled embedding", "embed", module=f"{T}.time_text_embed", stream="cond",
                layout="sd_tte", io=f"t, pooled [B, 2048] → temb [B, {D}]",
                desc="CombinedTimestepTextProjEmbeddings: temb = MLP(sin(t)) + MLP(pooled CLIP-L+G). No guidance input.")
    op(M, tt, "time_proj", "Sinusoidal projection", "Timesteps(256, flip_sin_to_cos=True, shift 0).", code="time_proj")
    for key, title, ok in (("timestep_embedder", "Timestep MLP", "t_embedder.mlp"), ("text_embedder", "Pooled-text MLP", "y_embedder.mlp")):
        e = M.node(tt, key, title, "embed", module=f"{T}.time_text_embed.{key}", layout="mlp2",
                   desc="linear_1 → SiLU → linear_2.")
        linear(M, e, "linear_1", "linear_1", f"{T}.time_text_embed.{key}.linear_1", "First Linear.", orig={"key": f"{ok}.0"})
        op(M, e, "act", "SiLU", "SiLU activation.")
        linear(M, e, "linear_2", "linear_2", f"{T}.time_text_embed.{key}.linear_2", "Second Linear.", orig={"key": f"{ok}.2"})
    op(M, tt, "sum", "Sum", "temb = timestep_emb + pooled_text_emb.", code="+")
    M.layout("mlp2", place={"linear_1": [1, 0], "act": [2, 0], "linear_2": [3, 0]}, ports={"in": ["in", 0, 0], "out": ["out", 4, 0]},
             edges=[["@in", "linear_1", ""], ["linear_1", "act", ""], ["act", "linear_2", ""], ["linear_2", "@out", ""]])
    M.layout("sd_tte", place={"time_proj": [1, 0], "timestep_embedder": [2, 0], "text_embedder": [2, 1], "sum": [3, 0.5]},
             ports={"t": ["timestep t", 0, 0], "pooled": ["pooled 2048", 0, 1], "out": ["temb", 4, 0.5]},
             edges=[["@t", "time_proj", ""], ["time_proj", "timestep_embedder", "256"], ["@pooled", "text_embedder", ""],
                    ["timestep_embedder", "sum", ""], ["text_embedder", "sum", ""], ["sum", "@out", ""]])
    linear(M, dit, "context_embedder", "Text token embedder", f"{T}.context_embedder",
           "Projects the 4096-wide text sequence (CLIP part zero-padded) to the hidden size.", stream="text",
           orig={"key": "context_embedder"}, io=f"[B, {NT}, 4096] → [B, {NT}, {D}]", expect=[D, 4096])
    g = M.node(dit, "blocks", f"Joint blocks ×{NL}", "group", code="transformer_blocks", rep=NL, module=f"{T}.transformer_blocks",
               layout="sd_group",
               desc="One ModuleList of 24 JointTransformerBlocks in three kinds: 0–12 with dual attention (MMDiT-X), "
                    "13–22 standard MMDiT, 23 final (context_pre_only).")
    pos = {}
    for i in range(13):                       # MMDiT-X run, snake over 7 columns
        r, c = divmod(i, 7)
        pos[str(i)] = [c if r == 0 else 6 - c, r]
    for j, i in enumerate(range(13, 23)):     # MMDiT run
        r, c = divmod(j, 7)
        pos[str(i)] = [c if r == 0 else 6 - c, 2.4 + r]
    pos["23"] = [pos["22"][0], 4.8]
    M.layout("sd_group", place=pos, edges=[[str(i), str(i + 1), ""] for i in range(NL - 1)],
             frames=[["MMDiT-X: joint attention + image self-attention (blocks 0–12)", 0, 0, 6, 1],
                     ["MMDiT: joint attention (blocks 13–22)", 0, 2.4, 6, 3.4],
                     ["Final: context_pre_only (block 23)", pos["22"][0], 4.8, pos["22"][0], 4.8]])
    for i in range(NL):
        sd_block(M, g, i, D, H, hd, NT, NI, hidden, i in dual, i == NL - 1)
    no = adaln(M, dit, "norm_out", "Output AdaLN", f"{T}.norm_out", ["scale", "shift"], D, stream="image",
               desc="AdaLayerNormContinuous on image tokens: LayerNorm(x)·(1 + scale) + shift.",
               orig_key="final_layer.adaLN_modulation.1", orig_order=[1, 0], continuous=True)
    M.nodes[no]["note"] = "Chunk order: diffusers (scale, shift); original checkpoint (shift, scale)."
    linear(M, dit, "proj_out", "Output projection", f"{T}.proj_out", "Each image token → 2×2×16 = 64 values.", stream="image",
           orig={"key": "final_layer.linear"}, io=f"[B, {NI}, {D}] → [B, {NI}, 64]", expect=[64, D])
    op(M, dit, "unpatchify", "Unpatchify", "Reshape 64×64 tokens × (2, 2, 16) back to 16×128×128 (einsum nhwpqc→nchpwq).",
       io=f"[B, {NI}, 64] → [B, 16, 128, 128]", code="einsum")
    M.layout("sd_dit",
             place={"pos_embed": [1, 0], "context_embedder": [1, 1], "time_text_embed": [1, 2.4], "blocks": [2, 0, 1, 2],
                    "norm_out": [3, 0.5], "proj_out": [4, 0.5], "unpatchify": [5, 0.5]},
             ports={"lat": ["latent 16×128×128", 0, 0], "txt": [f"text {NT}×4096", 0, 1], "tp": ["t, pooled 2048", 0, 2.4],
                    "out": ["velocity 16×128×128", 6, 0.5]},
             frames=[["Embedding and conditioning", 1, 0, 1, 2.4]],
             edges=[["@lat", "pos_embed", ""], ["@txt", "context_embedder", ""], ["@tp", "time_text_embed", ""],
                    ["pos_embed", "blocks", f"image {NI}×{D}"], ["context_embedder", "blocks", f"text {NT}×{D}"],
                    ["time_text_embed", "blocks", "temb", "cond"], ["time_text_embed", "norm_out", "temb", "cond"],
                    ["blocks", "norm_out", f"image {NI}×{D}"], ["norm_out", "proj_out", ""], ["proj_out", "unpatchify", ""],
                    ["unpatchify", "@out", ""]])


def sd_block(M, g, i, D, H, hd, NT, NI, hidden, is_dual, is_last):
    T = "transformer"
    b = f"{T}.transformer_blocks.{i}"
    ob = f"joint_blocks.{i}"
    kind_name = "MMDiT-X block" if is_dual else ("Final block" if is_last else "MMDiT block")
    lay = "sd_block_dual" if is_dual else ("sd_block_last" if is_last else "sd_block")
    desc = {"sd_block_dual": "Joint attention over [image; text], then an extra self-attention over image tokens only "
                             "(attn2), then separate MLPs for each stream. norm1 makes 9 modulation vectors.",
            "sd_block": "Joint attention over [image; text], then separate MLPs for each stream.",
            "sd_block_last": "context_pre_only: text tokens still supply K and V to the joint attention, but the text "
                             "stream is not updated (no text output projection, no text MLP) and is discarded."}[lay]
    bk = M.node(g, str(i), f"{kind_name} {i}", "block", code=f"transformer_blocks.{i}", module=b, layout=lay, desc=desc,
                facts=[["kind", kind_name], ["dual attention", "yes" if is_dual else "no"],
                       ["context_pre_only", "yes" if is_last else "no"]], orig={"key": ob, "whole": True})
    if is_dual:
        nine = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp", "shift_msa2", "scale_msa2", "gate_msa2"]
        adaln(M, bk, "norm1", "AdaLN-Zero-X (image)", f"{b}.norm1", nine, D, stream="image",
              desc="SD35AdaLayerNormZeroX: 9 vectors from temb. One LayerNorm, modulated twice: (shift/scale_msa) for the "
                   "joint attention and (shift/scale_msa2) for attn2.", orig_key=f"{ob}.x_block.adaLN_modulation.1")
    else:
        six = ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]
        adaln(M, bk, "norm1", "AdaLN-Zero (image)", f"{b}.norm1", six, D, stream="image",
              desc="AdaLayerNormZero: 6 vectors from temb.", orig_key=f"{ob}.x_block.adaLN_modulation.1")
    if is_last:
        adaln(M, bk, "norm1_context", "AdaLN continuous (text)", f"{b}.norm1_context", ["scale", "shift"], D, stream="text",
              desc="AdaLayerNormContinuous: only scale and shift, no gates, because the text stream is not updated here.",
              orig_key=f"{ob}.context_block.adaLN_modulation.1", orig_order=[1, 0], continuous=True)
        M.nodes[f"{bk}/norm1_context"]["note"] = "Chunk order: diffusers (scale, shift); original (shift, scale). Checked on the weights."
    else:
        adaln(M, bk, "norm1_context", "AdaLN-Zero (text)", f"{b}.norm1_context",
              ["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"], D, stream="text",
              desc="AdaLayerNormZero for text tokens: 6 vectors from temb.", orig_key=f"{ob}.context_block.adaLN_modulation.1")
    sd_joint_attention(M, bk, b, ob, D, H, hd, NT, NI, is_last)
    op(M, bk, "res_attn", "Gate + residual (image)", "x ← x + gate_msa ⊙ attn_out.", stream="image", code="+ gate_msa·")
    if is_dual:
        a2 = M.node(bk, "attn2", "Image self-attention (attn2)", "attention", module=f"{b}.attn2", stream="image",
                    layout="sd_attn2",
                    desc=f"MMDiT-X extra attention over the {NI} image tokens only, from the second modulated copy of the "
                         "same LayerNorm (shift/scale_msa2). Added after the joint-attention residual with gate_msa2.",
                    facts=[["heads", f"{H} × {hd}"], ["tokens", f"image only ({NI})"], ["processor", "JointAttnProcessor2_0 without encoder states"]])
        for s, (nm, tag) in enumerate((("to_q", "Q"), ("to_k", "K"), ("to_v", "V"))):
            linear(M, a2, nm, f"{tag} projection (attn2)", f"{b}.attn2.{nm}", f"{tag} for the image-only attention. "
                   f"Head h uses rows [h·{hd}, (h+1)·{hd}).", stream="image", kind="qkv",
                   orig={"key": f"{ob}.x_block.attn2.qkv", "rows": [s * D, (s + 1) * D]},
                   heads={"n": H, "d": hd, "axis": 0, "orig": s * D}, expect=[D, D])
        for nm, t, ok in (("norm_q", "QK-norm Q", f"{ob}.x_block.attn2.ln_q"), ("norm_k", "QK-norm K", f"{ob}.x_block.attn2.ln_k")):
            M.node(a2, nm, t, "norm", module=f"{b}.attn2.{nm}", stream="image", orig={"key": ok},
                   desc="RMSNorm per head over 64 dims, learned scale, eps 1e-6.")
        sdpa(M, a2, "sdpa", n_heads=H, hd=hd, n_q=NI, n_k=NI, desc="image->image attention only.",
             quadrants=f"image->image {NI}×{NI}", layout_key="sdpa_img",
             seq=[dict(name="image", n=NI, q="attn2.to_q → attn2.norm_q", k="attn2.to_k → attn2.norm_k", v="attn2.to_v")])
        linear(M, a2, "to_out", "Output projection (attn2)", f"{b}.attn2.to_out.0",
               f"Head h feeds input columns [h·{hd}, (h+1)·{hd}).", stream="image", orig={"key": f"{ob}.x_block.attn2.proj"},
               heads={"n": H, "d": hd, "axis": 1}, code="to_out.0", expect=[D, D])
        M.layout("sd_attn2", place={"to_q": [1, 0], "to_k": [1, 1], "to_v": [1, 2], "norm_q": [2, 0], "norm_k": [2, 1],
                                    "sdpa": [3, 1], "to_out": [4, 1]},
                 ports={"in": ["x̂₂ (msa2)", 0, 1], "out": ["attn2 out", 5, 1]},
                 edges=[["@in", "to_q", ""], ["@in", "to_k", ""], ["@in", "to_v", ""], ["to_q", "norm_q", ""], ["to_k", "norm_k", ""],
                        ["norm_q", "sdpa", "Q"], ["norm_k", "sdpa", "K"], ["to_v", "sdpa", "V"], ["sdpa", "to_out", ""],
                        ["to_out", "@out", ""]])
        op(M, bk, "res_attn2", "Gate + residual (attn2)", "x ← x + gate_msa2 ⊙ attn2_out.", stream="image", code="+ gate_msa2·")
    op(M, bk, "norm2", "LayerNorm (image)", "nn.LayerNorm without affine, eps 1e-6.", stream="image", kind="norm", code="norm2",
       module=f"{b}.norm2")
    op(M, bk, "mod2", "Modulate (image MLP)", "x̂ = norm2(x)·(1 + scale_mlp) + shift_mlp.", stream="image", code="(1+scale)·x̂+shift")
    feedforward(M, bk, "ff", "MLP (image)", f"{b}.ff", D, hidden, stream="image", orig_fc1=f"{ob}.x_block.mlp.fc1",
                orig_fc2=f"{ob}.x_block.mlp.fc2")
    op(M, bk, "res_ff", "Gate + residual (image)", "x ← x + gate_mlp ⊙ MLP(x̂).", stream="image", code="+ gate_mlp·")
    if not is_last:
        op(M, bk, "res_attn_ctx", "Gate + residual (text)", "c ← c + c_gate_msa ⊙ context_attn_out.", stream="text", code="+ c_gate_msa·")
        op(M, bk, "norm2_context", "LayerNorm (text)", "nn.LayerNorm without affine, eps 1e-6.", stream="text", kind="norm",
           code="norm2_context", module=f"{b}.norm2_context")
        op(M, bk, "mod2_ctx", "Modulate (text MLP)", "ĉ = norm2_context(c)·(1 + c_scale_mlp) + c_shift_mlp.", stream="text",
           code="(1+scale)·ĉ+shift")
        feedforward(M, bk, "ff_context", "MLP (text)", f"{b}.ff_context", D, hidden, stream="text",
                    orig_fc1=f"{ob}.context_block.mlp.fc1", orig_fc2=f"{ob}.context_block.mlp.fc2")
        op(M, bk, "res_ff_ctx", "Gate + residual (text)", "c ← c + c_gate_mlp ⊙ MLP(ĉ).", stream="text", code="+ c_gate_mlp·")
    else:
        op(M, bk, "drop_text", "Text stream discarded", "encoder_hidden_states = None after this block.", stream="text", code="None")
    # layouts (one per block kind)
    x = 3 if not is_dual else 5
    place = {"norm1": [1, 0], "attn": [2, 0, 1, 3], "res_attn": [3, 0], "norm2": [x + 1, 0], "mod2": [x + 2, 0], "ff": [x + 3, 0],
             "res_ff": [x + 4, 0], "norm1_context": [1, 2]}
    edges = [["@img", "norm1", ""], ["@txt", "norm1_context", ""], ["@temb", "norm1", "", "cond"], ["@temb", "norm1_context", "", "cond"],
             ["norm1", "attn", "x̂"], ["norm1_context", "attn", "ĉ"], ["attn", "res_attn", "image out"],
             ["@img", "res_attn", "residual", "res"], ["norm1", "res_attn", "gate_msa", "cond"],
             ["norm2", "mod2", ""], ["mod2", "ff", ""], ["ff", "res_ff", ""], ["norm1", "mod2", "shift/scale_mlp", "cond"],
             ["res_ff", "@img_out", ""]]
    if is_dual:
        place.update({"attn2": [4, -1.7, 1, 2.7], "res_attn2": [5, 0]})
        edges += [["norm1", "attn2", "x̂₂ (msa2)"], ["attn2", "res_attn2", ""], ["res_attn", "res_attn2", "residual", "res"],
                  ["norm1", "res_attn2", "gate_msa2", "cond"], ["res_attn2", "norm2", ""], ["res_attn2", "res_ff", "residual", "res"]]
    else:
        edges += [["res_attn", "norm2", ""], ["res_attn", "res_ff", "residual", "res"]]
    ports = {"img": [f"image {NI}×{D}", 0, 0], "temb": ["temb", 0, 1], "txt": [f"text {NT}×{D}", 0, 2],
             "img_out": ["image out", x + 5, 0]}
    if not is_last:
        place.update({"res_attn_ctx": [3, 2], "norm2_context": [x + 1, 2], "mod2_ctx": [x + 2, 2], "ff_context": [x + 3, 2],
                      "res_ff_ctx": [x + 4, 2]})
        edges += [["attn", "res_attn_ctx", "text out"], ["@txt", "res_attn_ctx", "residual", "res"],
                  ["norm1_context", "res_attn_ctx", "gate", "cond"], ["res_attn_ctx", "norm2_context", ""],
                  ["norm2_context", "mod2_ctx", ""], ["mod2_ctx", "ff_context", ""], ["ff_context", "res_ff_ctx", ""],
                  ["res_attn_ctx", "res_ff_ctx", "residual", "res"], ["norm1_context", "mod2_ctx", "shift/scale", "cond"],
                  ["res_ff_ctx", "@txt_out", ""]]
        ports["txt_out"] = ["text out", x + 5, 2]
    else:
        place["drop_text"] = [3, 2]
        edges += [["attn", "drop_text", "(no text output)", "res"]]
    M.layout(lay, place=place, edges=edges, ports=ports,
             frames=[["Image stream", 1, 0, x + 4, 0], ["Text stream", 1, 2, x + 4, 2]])


def sd_joint_attention(M, bk, b, ob, D, H, hd, NT, NI, is_last):
    a = M.node(bk, "attn", "Joint attention", "attention", code="attn", module=f"{b}.attn",
               layout="sd_joint_attn" + ("_last" if is_last else ""),
               desc=f"Attention with JointAttnProcessor2_0. Separate Q/K/V and QK-norm per stream; Q, K, V are "
                    f"concatenated as [image; text] ({NI + NT} tokens), one attention runs, the result is split back. "
                    "No RoPE: positions were added at the input.",
               facts=[["heads", f"{H} × {hd}"], ["sequence order", "[image; text] (torch.cat([query, encoder_query]))"],
                      ["QK-norm", "RMSNorm over head dim (64), eps 1e-6"], ["mask", "none"]],
               note=("context_pre_only: the text rows of the result are discarded and there is no to_add_out. The text Q "
                     "projection (add_q_proj) is computed but cannot affect the output.") if is_last else None)
    for s, (nm, tag) in enumerate((("to_q", "Q"), ("to_k", "K"), ("to_v", "V"))):
        linear(M, a, nm, f"{tag} projection (image)", f"{b}.attn.{nm}", f"{tag} for image tokens. Head h uses rows "
               f"[h·{hd}, (h+1)·{hd}).", stream="image", kind="qkv",
               orig={"key": f"{ob}.x_block.attn.qkv", "rows": [s * D, (s + 1) * D]},
               heads={"n": H, "d": hd, "axis": 0, "orig": s * D}, io=f"[B, {NI}, {D}] → [B, {NI}, {D}]", expect=[D, D])
    for s, (nm, tag) in enumerate((("add_q_proj", "Q"), ("add_k_proj", "K"), ("add_v_proj", "V"))):
        linear(M, a, nm, f"{tag} projection (text)", f"{b}.attn.{nm}", f"{tag} for text tokens. Head h uses rows "
               f"[h·{hd}, (h+1)·{hd}).", stream="text", kind="qkv",
               orig={"key": f"{ob}.context_block.attn.qkv", "rows": [s * D, (s + 1) * D]},
               heads={"n": H, "d": hd, "axis": 0, "orig": s * D}, io=f"[B, {NT}, {D}] → [B, {NT}, {D}]", expect=[D, D],
               note=("Block 23: the outputs of these queries are discarded, so this weight has no effect on the image."
                     if (is_last and nm == "add_q_proj") else None))
    for nm, t, st, ok in (("norm_q", "QK-norm Q (image)", "image", f"{ob}.x_block.attn.ln_q"),
                          ("norm_k", "QK-norm K (image)", "image", f"{ob}.x_block.attn.ln_k"),
                          ("norm_added_q", "QK-norm Q (text)", "text", f"{ob}.context_block.attn.ln_q"),
                          ("norm_added_k", "QK-norm K (text)", "text", f"{ob}.context_block.attn.ln_k")):
        M.node(a, nm, t, "norm", module=f"{b}.attn.{nm}", stream=st, orig={"key": ok},
               desc="RMSNorm per head over 64 dims, learned scale, eps 1e-6.")
    op(M, a, "concat", "Concatenate [image; text]", f"Joined along the sequence: image rows 0–{NI - 1}, text rows "
       f"{NI}–{NI + NT - 1} (CLIP {NI}–{NI + 76}, T5 {NI + 77}–{NI + NT - 1}).", code="cat")
    sdpa(M, a, "sdpa", n_heads=H, hd=hd, n_q=NI + NT, n_k=NI + NT,
         desc="One attention over the joint sequence. The concatenation order does not change the result: there is no "
              "mask and no position term inside this attention (positions were added at the input).",
         quadrants=f"image->image {NI}×{NI}, image->text {NI}×{NT}, text->image {NT}×{NI}, text->text {NT}×{NT}",
         layout_key="sdpa_joint_sd",
         seq=[dict(name="image", n=NI, q="to_q → norm_q", k="to_k → norm_k", v="to_v"),
              dict(name="text", n=NT, q="add_q_proj → norm_added_q", k="add_k_proj → norm_added_k", v="add_v_proj",
                   sub=[["CLIP", 77], ["T5", NT - 77]],
                   dead=("Block 23 (context_pre_only): text query rows are discarded after attention, so this block has "
                         "no effect on the output.") if is_last else None)])
    op(M, a, "split", "Split image / text", f"First {NI} rows → image stream, last {NT} → text stream" +
       (" (discarded in this block)." if is_last else "."), code="split")
    linear(M, a, "to_out", "Output projection (image)", f"{b}.attn.to_out.0",
           f"to_out.0 (to_out.1 is Dropout p=0). Head h feeds input columns [h·{hd}, (h+1)·{hd}).", stream="image",
           orig={"key": f"{ob}.x_block.attn.proj"}, heads={"n": H, "d": hd, "axis": 1}, code="to_out.0", expect=[D, D])
    place = {"to_q": [1, 0], "to_k": [1, 1], "to_v": [1, 2], "add_q_proj": [1, 3.2], "add_k_proj": [1, 4.2], "add_v_proj": [1, 5.2],
             "norm_q": [2, 0], "norm_k": [2, 1], "norm_added_q": [2, 3.2], "norm_added_k": [2, 4.2], "concat": [3, 2.6],
             "sdpa": [4, 2.6], "split": [5, 2.6], "to_out": [6, 1]}
    edges = [["@img", "to_q", ""], ["@img", "to_k", ""], ["@img", "to_v", ""], ["@txt", "add_q_proj", ""], ["@txt", "add_k_proj", ""],
             ["@txt", "add_v_proj", ""], ["to_q", "norm_q", ""], ["to_k", "norm_k", ""], ["add_q_proj", "norm_added_q", ""],
             ["add_k_proj", "norm_added_k", ""], ["norm_q", "concat", "Q"], ["norm_k", "concat", "K"], ["to_v", "concat", "V"],
             ["norm_added_q", "concat", "Q"], ["norm_added_k", "concat", "K"], ["add_v_proj", "concat", "V"],
             ["concat", "sdpa", "Q, K, V"], ["sdpa", "split", ""], ["split", "to_out", "image rows"], ["to_out", "@img_out", ""]]
    ports = {"img": ["image x̂", 0, 1], "txt": ["text ĉ", 0, 4.2], "img_out": ["image attn out", 7, 1]}
    if not is_last:
        linear(M, a, "to_add_out", "Output projection (text)", f"{b}.attn.to_add_out",
               f"Head h feeds input columns [h·{hd}, (h+1)·{hd}).", stream="text", orig={"key": f"{ob}.context_block.attn.proj"},
               heads={"n": H, "d": hd, "axis": 1}, expect=[D, D])
        place["to_add_out"] = [6, 4.2]
        edges += [["split", "to_add_out", "text rows"], ["to_add_out", "@txt_out", ""]]
        ports["txt_out"] = ["text attn out", 7, 4.2]
    else:
        ports["drop"] = ["text rows discarded", 6, 4.2]
        edges += [["split", "@drop", "text rows", "res"]]
    M.layout("sd_joint_attn" + ("_last" if is_last else ""), place=place, edges=edges, ports=ports,
             frames=[["Image tokens", 1, 0, 2, 2], ["Text tokens", 1, 3.2, 2, 5.2]])


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify only, do not write files")
    ap.add_argument("--flux", default=FLUX_DIR)
    ap.add_argument("--sd35", default=SD35_DIR)
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    args = ap.parse_args()
    if not args.flux or not args.sd35:
        ap.error("give --flux and --sd35 (or set FLUX1_DEV_PATH and SD35_MEDIUM_PATH)")
    sources = {
        "flux1-dev": [
            ["Local checkpoint FLUX.1-dev: configs and safetensors headers", ""],
            ["diffusers 0.43.0: models/transformers/transformer_flux.py, pipelines/flux/pipeline_flux.py", ""],
            ["transformers 5.25.0: models/clip, models/t5", ""],
            ["Model card", "https://huggingface.co/black-forest-labs/FLUX.1-dev"],
            ["Reference code (original key names)", "https://github.com/black-forest-labs/flux"],
        ],
        "sd35-medium": [
            ["Local checkpoint stable-diffusion-3.5-medium: configs, safetensors headers, model card", ""],
            ["diffusers 0.43.0: transformer_sd3.py, attention.py (JointTransformerBlock), attention_processor.py "
             "(JointAttnProcessor2_0), normalization.py, pipeline_stable_diffusion_3.py", ""],
            ["transformers 5.25.0: models/clip, models/t5", ""],
            ["Model card", "https://huggingface.co/stabilityai/stable-diffusion-3.5-medium"],
            ["MMDiT paper: Esser et al. 2024, Scaling Rectified Flow Transformers for High-Resolution Image Synthesis",
             "https://arxiv.org/abs/2403.03206"],
        ],
    }
    failed = False
    for build, path in ((build_flux, args.flux), (build_sd35, args.sd35)):
        M = build(path)
        errs = M.finalize()
        n_params = M.nodes[M.mid]["params"]
        n_tensors = len(M.W)
        print(f"{M.title}: {len(M.nodes)} nodes, {n_tensors} tensors covered, {n_params / 1e9:.2f}B parameters, "
              f"{len(errs)} problems")
        for e in errs[:40]:
            print("   ", e)
        failed |= bool(errs)
        if not errs and not args.check:
            os.makedirs(args.out, exist_ok=True)
            meta = {"sources": sources[M.mid], "shapesAt": "1024×1024 image, batch B",
                    "origFile": {"flux1-dev": ["flux1-dev.safetensors (BFL format)", ""],
                                 "sd35-medium": ["sd3.5_medium.safetensors (SAI format)", "model.diffusion_model."]}[M.mid],
                    "statusKey": {"W": "Checked in the local weights", "C": "Checked in the code",
                                  "I": "Inferred, not checked"}}
            with open(os.path.join(args.out, f"{M.mid}.js"), "w") as f:
                f.write(M.to_js(meta))
            print(f"    wrote {os.path.join(args.out, M.mid + '.js')}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
