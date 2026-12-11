# Reading the graphs

The viewer is the one from Anthropic's
[*Circuit Tracing*](https://transformer-circuits.pub/2025/attribution-graphs/methods.html#graphs-tutorial) paper; their tutorial applies.

## Panels

| Panel | Shows |
|---|---|
| **Link graph** (top left) | columns are tokens, rows are layers. Circles are features, squares are input tokens and outputs, diamonds are *error* nodes |
| **Subgraph** (bottom left) | the pinned nodes and supernodes, with the direct links between them |
| **Node connections** (top right) | inputs and outputs of the selected node, with weights |
| **Feature panel** (bottom right) | tokens the feature promotes and suppresses, and text where it activates |

Click to inspect a node. Ctrl/Cmd-click pins it. Hold **G** and click pinned nodes to group them; click a group's label to rename it.
The `<bos>` token is hidden from the picture, though the model still receives it.

## The readable subgraph

It starts at the explained output and repeatedly follows the strongest links backwards, keeping features whose examples show a
recognisable pattern, up to `max_nodes`. It is a *selection*: the link graph still contains everything.

## Labels

| Label | Evidence |
|---|---|
| `Texas` | it activates on that word |
| `Texas (context)` | the word appears around where it activates |
| `say “Austin”` | a late feature whose output tokens point to that word |
| `…?` | weak evidence |
| `unclear`, `start-of-text` | no usable pattern; left out of the subgraph |

Names beginning with `≈` are automatic groups: features on the same token that share a word.

## Do not over-read

- **Check the examples.** A name is a guess made from a handful of examples.
- **Watch the unexplained share.** It is the part of the answer carried by error nodes. If it is high, the features do not tell the story.
- **Test it.** A graph is a hypothesis. Swap or suppress the features you think matter and see whether the output changes as predicted.
- **Name your target.** Base models often rank filler words such as ` a` or ` the` first; without `target=` the graph explains those.
- **Expect noise.** Even the original authors report that graphs gave a satisfying account for only a fraction of prompts.

## Multi-token views

- **Combined:** the graphs for consecutive tokens are overlaid. The model is causal, so earlier tokens have the same features in every
  step. Each graph was pruned separately. No link joins an output to the matching input token: choosing a token is not part of the graph.
- **Influence map:** for each output, its incoming link weights are passed backwards until they reach input tokens or error nodes. It
  uses link sizes only (not signs) on the pruned graph, so read it as a rough guide.
