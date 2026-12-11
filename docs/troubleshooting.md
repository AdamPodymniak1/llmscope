# Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'jlens'` (or `circuit_tracer`) | A running kernel does not see freshly installed editable packages. Run the cell that adds the cloned folders to `sys.path` (the notebooks' second setup cell), or use `llmscope.setup()`. |
| pip asks to restart the runtime | Restart, then continue with the cell **after** the install cell. |
| `401` / "gated repo" | Accept the model's licence on Hugging Face and set `HF_TOKEN` (in Colab: a secret with notebook access). The main notebook needs both the base and the chat model of a Gemma preset. |
| `Tensor on device cuda:0 is not on the expected device meta` / "the model is broken" | A trace was interrupted or failed while weights were offloaded. Restart the session and run from the top. Avoid stopping a trace midway. |
| Out of GPU memory | Restart; use `detail="simple"`, `lazy_encoder=True`, or a smaller model. |
| Out of system RAM during a trace | Pass `offload="disk"`. |
| Graph explains `a`, `the`, … instead of your answer | Pass `target=" Paris"`. |
| Odd results with a prompt ending in a space | Remove the trailing space and put it at the start of the target. |
| `target` is split into several tokens (numbers often are) | The grapher traces one step per token; elsewhere the first token is used. |
| `(no feature examples …)` | The feature data could not be fetched (network, or the repository has none). Graphs still work, with weaker names. |
| Subgraph is nearly empty | Few features had a recognisable pattern. Raise `max_nodes`, try another prompt, or use `auto_group=False`. |
| Viewer frame too tall or short | `height=650`, or use **Open in new tab**. |
| The frontend changed upstream (viewer error mentioning a patch) | The viewer is pinned to a tested commit; run `llmscope.install_viewer(force=True)`. |
| A notebook change is lost | Edit `src/llmscope.py`, not the copy inside a notebook, then run `python scripts/sync_notebooks.py`. |

When reporting a problem, include the model preset, the full error, and the call that produced it.
