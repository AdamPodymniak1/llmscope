# Library usage

`import llmscope` only needs the standard library. `torch`, `transformers`, `jlens` and `circuit_tracer` are imported when a tool
that needs them is first used. `llmscope.setup()` installs the last two.

## Attribution graphs: `Circuits`

```python
cx = llmscope.Circuits.load_preset("gemma-2-2b")          # see docs/models.md for preset names
```

Or wrap a `circuit_tracer.ReplacementModel` you loaded yourself: `llmscope.Circuits(replacement_model, lens)`.

### Trace a prompt

```python
cx.trace("The capital of France is", "france", target=" Paris")
```

| Argument | Meaning |
|---|---|
| `target` | next token to explain (leading space matters). Without it, the model's own top guesses are explained. A multi-token target uses its first token. |
| `node_threshold`, `edge_threshold` | pruning; lower gives a smaller graph |
| `max_feature_nodes` | upper limit on features attributed |
| `max_nodes` | size of the readable subgraph |
| `auto_group=False` | skip the readable subgraph and automatic supernodes |
| `supernodes` | your own groups instead, `{"name": [node ids]}` |
| `max_examples` | how many of the strongest features get activation examples and names |
| `offload` | `"auto"`, `"cpu"`, `"disk"` or `None` |
| `height` | frame height in pixels (default: fits the screen) |
| `show=False` | return the graph dictionary instead of displaying it |

Traced graphs are kept in `cx.graphs`, by name.

### Several tokens

```python
cx.trace_next("The capital of France is", n_tokens=3)     # temperature=0.8 samples instead of taking the likeliest
cx.show_steps(cx.last_steps, view="combined")
```

`view` is `"dropdown"`, `"combined"`, `"influence"`, `"table"`, `"all"`, or a list.

### The Jacobian-lens grid

```python
cx.lens_slice("Fact: the capital of the state containing Dallas is")      # displays the jacobian-lens "slice" page
cx.lens_slice(prompt, layers=(12, 30))                                    # only layers 12-30 (a pair, a range or a list)
cx.lens_slice(prompt, layer_stride=2, last_n_tokens=40, top_n=10)         # options for long prompts or deep models
```

A grid of one cell per (token, layer) with the word the Jacobian lens reads there, plus rank charts for the words you click. It
needs a pre-fitted lens (`cx.lens`) and shares the loaded weights, so it adds no memory. `show=False` returns the page's HTML.

### Interventions

```python
ivs = cx.swap_ivs("The capital of France is", "The capital of Italy is", pos=4)
cx.compare("The capital of France is", ivs, watch=[" Paris", " Rome"])

rows = cx.top_features("france", n=4)                     # strongest first
cx.compare("The capital of France is", cx.ivs_from(rows, -1.0), watch=" Paris")

cx.completion("The capital of France is", ivs, n=12)      # generate with the intervention applied
```

Others: `word_features` (features that promote a word), `contrast_features` (features active in one prompt and not another),
`chat` (chat formatting).

## Any Hugging Face decoder: `Scope`

```python
sc = llmscope.Scope.from_pretrained("gpt2")               # also loads a pre-fitted Jacobian lens if one exists
```

| Method | Question it answers |
|---|---|
| `table(prompt, pos=-1)` | logit lens vs Jacobian lens, layer by layer |
| `patch_heatmap(clean, corrupt, target, foil)` | at which layer and token is the needed information? |
| `layer_contributions(prompt, target, foil)` | which layers write the evidence? |
| `saliency(prompt)` | which input tokens drive the prediction? |
| `steering_vector(pos, neg, layer)`, `steer_generate(...)` | steer generation with a direction built from examples |
| `probe_layers(texts, labels)` | where is a concept linearly decodable? |
| `swap_fn`, `steer_fn`, `ablate_fn` with `edit(...)` | Jacobian-lens interventions |
| `decompose(h, layer)` | sparse decomposition of an activation into lens vectors |

Quantised or multi-device loading: pass `quantization_config=` or `device_map=` to `from_pretrained`. Pre-fitted lenses were fitted on
unquantised weights, so readings are then approximate.

## Viewer only

```python
llmscope.install_viewer()                    # once: downloads the frontend and its JavaScript libraries
llmscope.show("graph.json")                  # path, dictionary, or circuit-tracer Graph; several make a dropdown
llmscope.save("graphs.html", "graph.json")   # one standalone file
```

Related functions: `load_graph`, `label_nodes`, `fetch_feature_examples`, `simplify`, `auto_supernodes`, `set_supernodes`, `pin`,
`merge_graphs`, `token_influence`, `find_lens`, `preset`, `load_replacement`. Each has a docstring.
