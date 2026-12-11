# llmscope

**Look inside a language model from a notebook.** Type a prompt, get an interactive *attribution graph* that shows which internal
features led to the answer, and test that explanation by switching features off or swapping them.

Built to run on Google Colab with open-weight models. It brings together Anthropic's
[Jacobian lens](https://github.com/anthropics/jacobian-lens), their
[attribution-graph viewer](https://github.com/anthropics/attribution-graphs-frontend) and
[circuit-tracer](https://github.com/safety-research/circuit-tracer) in a single file, [`src/llmscope.py`](src/llmscope.py).

> **Alpha.** This is research tooling. Automatic feature names and groupings are heuristics: check them against the examples before
> believing them. See [verification status](#verification-status).

## What you can do

- **Attribution graphs** for your own prompts, in the paper's viewer, inside the notebook (no server).
- **Readable subgraphs:** the strongest links back from the answer, grouped into supernodes, with an *unexplained* share.
- **Real top-activating examples** for every strong feature, fetched from the transcoder repository.
- **Jacobian-lens grid:** the repository's layer × position view of what the model has in mind, for any prompt, on the loaded model.
- **Follow generation:** graph each of the next *N* tokens, separately or combined, plus a map of which input words each one traces to.
- **Interventions:** swap concepts between prompts, suppress features, watch the answer change.
- **Model-agnostic tools** for any Hugging Face decoder: Jacobian lens, activation patching, layer attribution, saliency, steering
  vectors, linear probes.

## Quick start (Colab)

1. Open [`notebooks/explore_graphs_colab.ipynb`](notebooks/explore_graphs_colab.ipynb) in Colab (*File → Upload notebook*, or from
   GitHub as shown [below](#open-from-github)).
2. *Runtime → Change runtime type → GPU.* A T4 is enough for the default model.
3. Gemma models are gated: accept the licence on Hugging Face (for the default, [gemma-2-2b](https://huggingface.co/google/gemma-2-2b))
   and add your token as a Colab secret named `HF_TOKEN`.
4. Run the cells from the top, then:

```python
explore("The capital of France is", target=" Paris")
explore("The capital of France is", next_tokens=3, view="combined")
explore("The capital of France is", mode="lens")        # Jacobian-lens grid instead of a graph
swap("The capital of France is", "The capital of Italy is", pos=4, watch=[" Paris", " Rome"])
```

The two graph notebooks are self-contained: each writes its own copy of the library, so uploading the one file is enough. The MC-Lens
notebooks instead install `mclens` from this repository with pip (see below).

## Notebooks

| Notebook | What it is for |
|---|---|
| [`explore_graphs_colab.ipynb`](notebooks/explore_graphs_colab.ipynb) | **Start here.** Short prompts, graphs, multi-token views, experiments, and a guide to reading them. Gemma-2-2B or Gemma-3 (1B–27B). |
| [`interpretability_colab.ipynb`](notebooks/interpretability_colab.ipynb) | Long-form reproductions on open models of [*Verbalizable Representations Form a Global Workspace*](https://transformer-circuits.pub/2026/workspace/index.html) and [*On the Biology of a Large Language Model*](https://transformer-circuits.pub/2025/attribution-graphs/biology.html), plus the extra tools. |
| [`mc_lens_colab.ipynb`](notebooks/mc_lens_colab.ipynb) | **Vision-language models.** MC-Lens from [*Probing the "Conscious" Mind: Selective Access and Global Workspace in Vision-Language Models*](https://arxiv.org/abs/2611.26590): fit the lens, then reproduce its readability, selective-access, concept-set and intervention figures. Qwen3-VL (2B/4B/8B), SmolVLM (256M/500M), Gemma-3-4B. Library: [`src/mclens.py`](src/mclens.py). |
| [`mc_lens_image_explorer.ipynb`](notebooks/mc_lens_image_explorer.ipynb) | Upload any photo and see which words MC-Lens reads from it at any encoder, connector or decoder stage: a word per image region, top words for the whole image, and the rank of words you type across all stages. Reuses a lens fitted by the notebook above, or fits a small one. |

## Using the library

Install straight from GitHub (replace `AdamPodymniak1/LM-Analytics`; add `@v0.1.0` or a commit hash to pin a version):

```bash
pip install "git+https://github.com/AdamPodymniak1/LM-Analytics.git"                    # llmscope and mclens, no dependencies
pip install "llmscope[vlm] @ git+https://github.com/AdamPodymniak1/LM-Analytics.git"    # plus what MC-Lens needs
```

Only `src/llmscope.py` and `src/mclens.py` are installed; the notebooks, docs and scripts stay in the repository.

Put `src/llmscope.py` next to your notebook, or install it:

```bash
pip install -e ".[full]"        # from a clone of this repository
```

```python
import llmscope
llmscope.setup()                # installs jlens and circuit-tracer (clones them into the current folder)

# Attribution graphs
cx = llmscope.Circuits.load_preset("gemma-2-2b")      # model + transcoders + Jacobian lens
cx.trace("The capital of France is", "france", target=" Paris")

# Several generated tokens
cx.trace_next("The capital of France is", n_tokens=3)
cx.show_steps(cx.last_steps, view="influence")

# Tools for any Hugging Face decoder model
sc = llmscope.Scope.from_pretrained("gpt2")
sc.table("Fact: The capital of France is")            # logit lens vs Jacobian lens
heat = sc.patch_heatmap("The capital of France is", "The capital of Italy is", " Paris", " Rome")
llmscope.Scope.plot_patch(heat)

# Just the viewer: any circuit-tracer / Neuronpedia graph file, no GPU needed
llmscope.show("my_graph.json")
llmscope.save("my_graph.html", "my_graph.json")
```

More in [docs/usage.md](docs/usage.md).

## Models

| Preset | GPU I would expect | Hugging Face token |
|---|---|---|
| `gemma-2-2b` (default) | T4 (15 GB) | required |
| `gemma-3-1b` | T4 | required |
| `gemma-3-4b` | L4 (22 GB) or better | required |
| `gemma-3-12b` | 40 GB (worked in testing) | required |
| `gemma-3-27b` | did not work in testing | required |
| `qwen3-1.7b` / `4b` / `8b` | attribution graphs unverified | not needed |

Hardware needs are mostly estimates from file sizes. Details in [docs/models.md](docs/models.md).

## Documentation

- [Reading the graphs](docs/reading-graphs.md): panels, labels, supernodes, and what not to conclude
- [Library usage](docs/usage.md)
- [Models and hardware](docs/models.md)
- [Troubleshooting](docs/troubleshooting.md)

## Repository layout

```
├── src/llmscope.py            the whole library (single file on purpose, so it drops into any notebook)
├── src/mclens.py              MC-Lens for vision-language models (used by mc_lens_colab.ipynb)
├── notebooks/                 Colab notebooks (the graph ones self-contained, the MC-Lens ones pip-install mclens)
├── scripts/sync_notebooks.py  copies the library into the self-contained notebooks and checks all of them
├── docs/
├── .github/workflows/         static checks
├── pyproject.toml
└── THIRD_PARTY_NOTICES.md
```

## Development

Edit **only** `src/llmscope.py` and `src/mclens.py` (never the copy inside a notebook), then:

```bash
python scripts/sync_notebooks.py          # update the copies in the self-contained notebooks
python scripts/sync_notebooks.py --check  # what CI runs
```

The CI checks that the notebooks are in sync, that every code cell parses, and that the package installs and imports. There is **no
automated test suite yet**; contributions of tests for the pure-Python parts (labelling, grouping, graph merging) are welcome.

### Open from GitHub

After publishing, replace `AdamPodymniak1/LM-Analytics` in this address:

```
https://colab.research.google.com/github/AdamPodymniak1/LM-Analytics/blob/main/notebooks/explore_graphs_colab.ipynb
```

## Verification status

| Part | Status |
|---|---|
| Graphs with Gemma-2-2B in Colab | used by hand in Colab during development |
| Graph display with Gemma-3-4B in Colab | worked in an earlier, experimental form of this path |
| Subgraph and grouping logic | checked on a public Gemma-2-2B graph from Neuronpedia |
| Jacobian-lens and model tools | ran end to end on Qwen3-1.7B and tiny test models on CPU, with an earlier version of the code |
| Gemma-3 interventions and the main notebook on Gemma-3 | **not verified** |
| Gemma-3-12B graphs, multi-token generation and the influence map in Colab | worked, tested by hand |
| Other multi-token views and the current example sections | **not verified** |
| Jacobian-lens grid (`lens_slice`, `explore(mode="lens")`) | **not yet run** |
| Main notebook case studies C1 and C3, rewritten to run on any preset | **not yet run** |
| Gemma-3-27B | **did not work** when tried |
| Qwen3 attribution graphs | **not verified** |
| MC-Lens notebooks (`mc_lens_colab.ipynb`, `mc_lens_image_explorer.ipynb`), every model | **not yet run**: written from the paper, only checked statically |

## Limitations

- Graphs describe a *replacement model* (transcoders standing in for MLPs), not the model itself. Whatever the features miss appears as
  error nodes; the printed "unexplained" share tells you how much that is.
- Attention is frozen, so *why* the model attended somewhere is not explained.
- The open models here are far smaller than the Claude models in the papers. Many published effects are weaker or absent.

## Credits and licence

This project stands on work by others: Anthropic (Jacobian lens, graph viewer, both papers), the circuit-tracer authors, the
GemmaScope and transcoder publishers, and Neuronpedia. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). It is not affiliated
with or endorsed by any of them. Models keep their own licences.

**No licence has been chosen for this repository's own code yet.** Until a `LICENSE` file is added, others have no permission to reuse
it.
