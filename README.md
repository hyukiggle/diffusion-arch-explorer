# Diffusion architecture explorer (FLUX.1-dev, SD3.5 Medium)

Clickable, hierarchical map of both pipelines, from the whole model down to single Q/K/V projections
and single attention heads. Components can be marked as research targets and exported as JSON or Python.

https://hyukiggle.github.io/diffusion-arch-explorer/

Open `index.html` in a browser (works from `file://`; no server needed).

Every attention box shows a small query × key score matrix (text->text, text->image, image->text, image->image).
Opening *Scaled dot-product attention* shows it full size; each block of the matrix can be selected and marked,
and its token rows and columns are exported with it (`region=dict(query_rows=[a, b], key_cols=[c, d])`).
The text band is drawn wider than its share of the sequence (FLUX 11.1%, SD3.5 7.5%) so it can be clicked;
the view says so. Blocks whose query rows are thrown away (FLUX single block 37 and SD3.5 block 23, text queries)
are drawn dashed and marked discarded.

**Layer groups.** To take the same part in many layers (e.g. `to_k` in layers 0–9 and 38–56), select it and press
*Select across layers…* (or `G`). Pick layers by clicking or dragging over the strip, with All / First N / Last N,
or a range such as `0-9, 15, 38-`. FLUX layers are numbered over all DiT blocks in order: double blocks 0–18, then
single blocks 19–56. Layers where the part does not exist (e.g. `add_k_proj` in single blocks, `attn2` in SD3.5
blocks 13–23) cannot be picked. Saved groups appear in the research list and are exported as `GROUPS`
(one module name per layer) with a `resolve_group(pipe, g)` helper.

## Files

| file | role |
|---|---|
| `build_data.py` | builds `data/<model>.js` from the local checkpoints and checks it (stdlib only, reads headers only) |
| `data/*.js` | generated hierarchy: nodes, diagram layouts, facts. Do not edit by hand |
| `app.js` | generic viewer; knows nothing model-specific |
| `index.html` | page and styles |

Rebuild after editing `build_data.py` (needs local diffusers-format snapshots of
`black-forest-labs/FLUX.1-dev` and `stabilityai/stable-diffusion-3.5-medium`, including the original
single-file checkpoints `flux1-dev.safetensors` and `sd3.5_medium.safetensors`; only headers are read):

```
export FLUX1_DEV_PATH=/path/to/FLUX.1-dev
export SD35_MEDIUM_PATH=/path/to/stable-diffusion-3.5-medium
python3 build_data.py           # build + check
python3 build_data.py --check   # check only
```

## What was checked (2026-12-23)

- **Module paths and shapes**: every weight-bearing node exists in the local safetensors headers with that shape,
  and every tensor of every component (transformer, text encoders, VAE) belongs to a leaf node.
  FLUX: 1,819 tensors, 16.87B parameters. SD3.5 Medium: 2,086 tensors, 7.91B parameters
  (transformer 2.24B trained + a fixed 0.23B-value position table, not counted).
- **Original checkpoint keys** (`flux1-dev.safetensors`, `sd3.5_medium.safetensors`): every key shown exists.
  The row ranges of Q, K and V inside the fused `qkv` / `linear1` weights were compared value by value:
  FLUX byte-identical (blocks 0, 18; single 0, 37), SD3.5 equal within BF16/F16 rounding (blocks 0, 12, 23;
  the wrong slices differ by ~100%).
- AdaLN output chunk order differs between formats for `norm_out` (both models) and SD3.5 block 23
  `norm1_context`: diffusers (scale, shift), original (shift, scale). Checked on the weights.
- **Forward-pass facts** (token order, RoPE, which encoder outputs are used, discarded outputs):
  read in diffusers 0.43.0 and transformers 5.25.0.

Each component shows its status in the app: *Checked in weights*, *Checked in code*, or *Inferred*.

## Notes worth knowing

- FLUX joint sequence is `[text; image]`; SD3.5 is `[image; text]`. FLUX text tokens get RoPE position 0
  (no position signal); SD3.5 has no RoPE at all (2D sin-cos table added at the input).
- FLUX single blocks have no attention output projection of their own: it is `proj_out.weight[:, 0:3072]`.
- SD3.5 blocks 0–12 have the extra image-only `attn2` (the model card says "first 12" in one place and
  "first 13" in another; config and weights say 0–12).
- SD3.5 block 23 (`context_pre_only`): `add_q_proj` is computed but cannot affect the output.
- Tensor shapes in the app assume a 1024×1024 image and the default text lengths (FLUX T5 512; SD3.5 77 + 256).

## Adding a model

Write a `build_<model>()` in `build_data.py` that creates nodes with `Model.node()` (module path = diffusers
`named_modules()` name prefixed by the pipeline component) and diagram layouts with `Model.layout()`; add it to
`main()` and a `<script src="data/<model>.js">` line to `index.html`. The checks run automatically.
