# Models and hardware

An attribution graph needs a model **and** transcoders trained for it. Only models with public transcoders can be graphed.

## Presets

| Preset | Base / chat model | Transcoders | circuit-tracer backend | Gated |
|---|---|---|---|---|
| `gemma-2-2b` | `google/gemma-2-2b`, `-it` | GemmaScope | TransformerLens | yes |
| `gemma-3-1b`, `4b`, `12b`, `27b` | `google/gemma-3-*-pt`, `-it` | `mwhanna/gemma-scope-2-*` | nnsight | yes |
| `qwen3-1.7b`, `4b`, `8b` | `Qwen/Qwen3-*` (one chat model) | `mwhanna/qwen3-*-transcoders` | TransformerLens | no |

Gemma-3 has two transcoder flavours you are likely to want, set with `variant`:
`"width_16k_l0_small"` (default) and `"width_16k_l0_big_affine"` (may leave less unexplained and uses more memory; unverified).

## Download sizes

Approximate sizes of the transcoder weights, measured from the repositories. Model weights come on top.

| Model | Transcoder weights |
|---|---|
| Gemma-3-1B | 3.7 GB |
| Gemma-3-4B | 10.6 GB |
| Gemma-3-12B | 22.5 GB |
| Qwen3-1.7B | 35 GB |
| Qwen3-4B | 56 GB |
| Qwen3-8B | 90 GB |

Activation examples are **not** downloaded in full: only the few kilobytes for each feature in your graph.

## Hardware

Treat these as estimates. Gemma-3-12B graphs have worked in Colab; 27B did not.

| Preset | GPU memory |
|---|---|
| Gemma-2-2B, Gemma-3-1B | about 15 GB (Colab T4) |
| Gemma-3-4B | 22 GB or more |
| Gemma-3-12B | about 40 GB |
| Gemma-3-27B | about 80 GB (did not work when tried) |
| Qwen3-4B / 8B graphs | large; not verified |

To use less memory:

- `lazy_encoder=True` reads encoders from disk when needed (automatic for 8B and larger). Slower.
- Smaller `max_feature_nodes` and `batch_size` reduce working memory.
- A smaller model.

## The Jacobian lens

Pre-fitted lenses are taken from [`neuronpedia/jacobian-lens`](https://huggingface.co/neuronpedia/jacobian-lens) and found
automatically (`llmscope.find_lens`). They exist for several Gemma, Qwen, Llama, OLMo and other models. For anything else, fit one with
`jlens.fit`.

## Vision-language models (MC-Lens notebook)

`mc_lens_colab.ipynb` uses its own presets (`mclens.PRESETS`). No transcoders are needed; the lens is fitted in the
notebook and cached.

| Preset | Model | GPU I would expect | Notes |
|---|---|---|---|
| `smolvlm-256m` | `HuggingFaceTB/SmolVLM-256M-Instruct` | T4 | fastest; for checking that the notebook runs |
| `smolvlm-500m` | `HuggingFaceTB/SmolVLM-500M-Instruct` | T4 | |
| `qwen3-vl-2b` | `Qwen/Qwen3-VL-2B-Instruct` | T4 / L4 | in the paper |
| `qwen3-vl-4b` | `Qwen/Qwen3-VL-4B-Instruct` | L4 / A100 | |
| `qwen3-vl-8b` | `Qwen/Qwen3-VL-8B-Instruct` | A100 | the paper's main model |
| `gemma-3-4b` | `google/gemma-3-4b-it` | L4 / A100 | in the paper; gated, needs `HF_TOKEN` |

Any other repo id that `AutoModelForImageTextToText` can open may work (`mclens.VLM.load("org/name")`); the decoder
layers, vision blocks and connector are found by name. Spatial V-Lens maps assume Qwen's 2×2 patch order or a square
row-major patch grid.

## Differences between model families

- **Activation examples:** Gemma-2 publishes *Top 1 %*, several *Subsample intervals* and *Bottom 1 %*. Gemma-3 publishes only the top
  examples, so the viewer shows strongest, middle and weakest *of those*, and labels them that way.
- **Main notebook:** every case study runs on every preset; feature groups are picked automatically. Qwen3 presets have a
  single model, so the base-versus-chat comparison is skipped.
