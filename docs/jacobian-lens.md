# The Jacobian lens (J-lens)

What the lens is, why it exists, and how `llmscope` uses it. The lens itself comes from Anthropic's
[`jlens`](https://github.com/anthropics/jacobian-lens) package; `llmscope` does not reimplement the fitting. (MC-Lens, which
extends the idea to images, is in [mc-lens.md](mc-lens.md) and does have its own fitting code.)

## The problem

A transformer keeps one vector per token position, the *residual stream* `h`, and every layer adds to it. After the last layer
the vector is normalised and multiplied by the unembedding matrix `W_U` to give a score for every word. You can ask what the model
"has in mind" at an earlier layer by reading out the earlier vector the same way.

## Logit lens and its weakness

The **logit lens** applies the final readout directly to a middle-layer vector:

```
logits = W_U · Norm(h_l)
```

This often works near the end of the model and is unreadable earlier, because a middle-layer vector is not written in the same
"basis" as the final layer. The layers in between still change it.

## What the Jacobian lens does

The **Jacobian lens** first maps the layer-`l` vector into the final layer's coordinates with a fixed matrix `J_l`, then reads it
out:

```
logits = W_U · Norm(J_l · h_l)
```

`J_l` is a `d_model x d_model` matrix: the **average Jacobian** of the final-layer residual with respect to the layer-`l`
residual. Row `i` says how much final-layer coordinate `i` changes when the layer-`l` vector is nudged, averaged over many
positions of many ordinary prompts. It is a linear stand-in for "what the rest of the network will do to this vector".

Two consequences:
- It is **fitted once per model** (a few hundred to a thousand short texts) and then reused on any prompt.
- It is linear, so it can also be turned around: `W_U · J_l` gives, for every word, a direction in layer-`l` space that the lens
  reads as that word. `llmscope` uses those directions for naming features and for interventions.

## Where `llmscope` uses it

| Call | What it does |
|---|---|
| `Scope.table(prompt)` | top words at each layer, logit lens next to the Jacobian lens |
| `Scope.lens_logits(ids, layers, pos)` | the lens logits at one position |
| `Scope.lens_vec(token_id, layer)` | the row of `W_U J_l` for a word: its direction at that layer |
| `Scope.best_rank(...)` | the best rank of a word over layers (the papers' pass@k) |
| `Circuits.trace(...)` | names the features and supernodes in an attribution graph with the lens words they read as |
| `lens_slice` / `explore(mode="lens")` | a grid of layer x position showing the word the lens reads in each cell |
| `Scope.patch_heatmap`, steering, probes | tools built on the same directions |

## Where the fitted lens comes from

`Scope.from_pretrained(...)` and `Circuits.load_preset(...)` download a pre-fitted lens from the Hugging Face repository
`neuronpedia/jacobian-lens` (revision `qwen-n1000`) when one exists for the model. If there is none you get a message, and the
tools that do not need a lens still work. To fit your own, use `jlens.fit(...)` and pass the result as `Scope(model, tok, lens)`.

## What to keep in mind

- The lens is **linear and averaged**. It shows what is readable at a layer on typical prompts, not an exact computation of what
  the model will do for this one.
- A word that reads high at a layer is evidence the information is *present* there, not proof the model *uses* it. The
  intervention tools (swap, suppress) are how you test use.
- Lens results on small open models are weaker than the published results on larger ones.
- Whether the Jacobian-lens grid view works in this repository has **not been verified** (see the README).
