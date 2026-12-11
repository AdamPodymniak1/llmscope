# llmscope

Look inside a language model from a notebook, on Google Colab with open models. It has two parts:

- **Graph tools** (`llmscope`): type a prompt and get an interactive attribution graph of which internal features led to the
  answer, then test it by switching features off or swapping them. Built on Anthropic's
  [Jacobian lens](https://github.com/anthropics/jacobian-lens),
  [graph viewer](https://github.com/anthropics/attribution-graphs-frontend) and
  [circuit-tracer](https://github.com/safety-research/circuit-tracer).
- **MC-Lens for vision-language models** (`mclens`): see which words a model reads from an image at every stage, from the
  vision encoder to the language decoder. From [Huang & Wang (2026)](https://arxiv.org/abs/2611.26590).

> **Alpha research tooling.** Automatic feature names and groupings are heuristics. See [what is verified](#what-is-verified).

## Notebooks

Open one in Colab (*File → Upload notebook*, or from GitHub), then *Runtime → Change runtime type → GPU*.

| Notebook | What it is for |
|---|---|
| [`explore_graphs_colab.ipynb`](notebooks/explore_graphs_colab.ipynb) | **Start here for graphs.** Short prompts, graphs, multi-token views. Gemma-2-2B or Gemma-3. |
| [`interpretability_colab.ipynb`](notebooks/interpretability_colab.ipynb) | Long reproductions of two Anthropic papers on open models, plus extra tools. |
| [`mc_lens_image_explorer.ipynb`](notebooks/mc_lens_image_explorer.ipynb) | **Start here for images.** Upload a photo and see what MC-Lens reads from it at any stage. |
| [`mc_lens_colab.ipynb`](notebooks/mc_lens_colab.ipynb) | Reproduces the MC-Lens paper's figures. Qwen3-VL (2B/4B/8B), SmolVLM, Gemma-3-4B. |

Gemma models are gated: accept the licence on Hugging Face and add your token as a Colab secret named `HF_TOKEN`.

## Install with pip

```bash
pip install "git+https://github.com/AdamPodymniak1/llmscope.git"                  # llmscope and mclens
pip install "llmscope[vlm] @ git+https://github.com/AdamPodymniak1/llmscope.git"  # plus what MC-Lens needs
```

Add `@<commit>` or `@<tag>` to pin a version. Only `src/llmscope.py` and `src/mclens.py` are installed. The two MC-Lens
notebooks install `mclens` this way; the two graph notebooks carry their own copy of the library.

```python
import llmscope
llmscope.setup()                                       # installs jlens and circuit-tracer
cx = llmscope.Circuits.load_preset("gemma-2-2b")
cx.trace("The capital of France is", "france", target=" Paris")
```

```python
import mclens as mc
vlm = mc.VLM.load("qwen3-vl-2b")                       # see PRESETS in src/mclens.py
```

More in [docs/usage.md](docs/usage.md). How the lenses work: [Jacobian lens](docs/jacobian-lens.md) and
[MC-Lens](docs/mc-lens.md). Other docs: [reading the graphs](docs/reading-graphs.md),
[models and hardware](docs/models.md), [troubleshooting](docs/troubleshooting.md).

## What is verified

- **Worked in Colab, tested by hand:** graphs with Gemma-2-2B and Gemma-3-12B, multi-token generation, the influence map.
- **Not run:** the Jacobian-lens grid, the main notebook's case studies C1 and C3, Gemma-3 interventions, Qwen3 graphs.
- **Did not work:** Gemma-3-27B.
- **MC-Lens notebooks: not yet run.** They were written from the paper and only checked statically.

## Development

Edit only `src/llmscope.py` and `src/mclens.py`, then run `python scripts/sync_notebooks.py` to update the copies inside the
graph notebooks (`--check` is what CI runs). There is no automated test suite yet.

## Credits and licence

Built on work by Anthropic, the circuit-tracer authors, the GemmaScope and transcoder publishers, and Neuronpedia; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Not affiliated with or endorsed by any of them. Models keep their own licences.

**No licence has been chosen for this repository's own code yet**, so others have no permission to reuse it until a `LICENSE`
file is added.
