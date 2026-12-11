# MC-Lens (Multimodal Concept Lens)

How `src/mclens.py` works. It follows Huang & Wang (2026), *Probing the "Conscious" Mind: Selective Access and Global Workspace
in Vision-Language Models* ([arXiv:2611.26590](https://arxiv.org/abs/2611.26590)), which extends the Jacobian lens
([jacobian-lens.md](jacobian-lens.md)) from text models to vision-language models (VLMs). Equation numbers below are the paper's.

> **Status:** written from the paper and checked statically only. It has **not been run**, so treat results, including whether
> they match the paper's figures, as unverified.

## What a VLM looks like to the lens

A VLM has three parts in a row, and MC-Lens fits a lens for **every stage** of all of them:

| Stage names | Part | What it holds |
|---|---|---|
| `E0, E1, ...` | vision-encoder blocks | one vector per image patch |
| `C:...` | connector steps | patch vectors being projected into the language model's space |
| `D0, D1, ...` | language-decoder layers | one vector per token, image tokens and text tokens |

The paper calls these the **V-Lens** (encoder), the **connector lenses** and the **L-Lens** (decoder). `D(0.5)` in the code means
the layer half-way through the decoder.

## Fitting (`mc.fit`, Eqs. 3-7)

1. Take example (image, question, answer) triples; the paper uses A-OKVQA, 1,000 of them, and reports that 100 are almost as good.
2. Run the model forward, then run backward passes with a one-hot "seed" on each final-layer text position. One backward pass gives
   one slice of the Jacobian of the final decoder layer with respect to **every** earlier stage at once, so the encoder and
   connector lenses come free. `d_model / dim_batch` backward passes cover every dimension per example.
3. Average:
   - **L-Lens:** over examples, text positions, and three token categories (image, text, template) with equal weight. A position
     only affects later ones, so only later text positions count. The first 16 and the last position are skipped.
   - **V-Lens and connector lenses:** over patches.
4. Save running sums every few examples, so an interrupted fit resumes (`path=`, `save_every=`).

Speed levers: a larger `dim_batch`, `enc_from` (skip the early encoder blocks, about half the cost), and keeping the sums on the
GPU. The fit time grows with `d_model` and with the number of stages; a 100-example fit of Qwen3-VL-8B takes hours.

## Reading out (`MC.logits`, Eqs. 8-13)

```
logits = W_U · Norm( J_l · (h - mu_l) )
```

`h` is a state at stage `l`. `mu_l` is the **reference mean**: the average state of ordinary photographs at that stage
(`R.reference_means(images)`). Subtracting it removes what every image shares, and the paper's Table S1 shows that without it
the mean image state reads out almost nothing. `MC.rank` gives the best rank of any set of word forms in that readout.

## Concept sets (Eqs. 14-23)

To say which *words* describe a concept, MC-Lens turns each word `w` into a direction `J_l^T u_w` in stage-`l` space. Two kinds of
set are built from those directions:

- **Word-form sets** (`word_forms`): a concept's spellings, plurals and translations.
- **Greedy J@k sets** (`MC.greedy`): pick the word direction best aligned with the concept's difference vector, refit
  non-negative weights over everything picked so far, subtract, and repeat up to `k`. This is orthogonal matching pursuit.
  `refit="nnls"` solves the paper's Eq. 22 exactly; `refit="ls"` is the Appendix A.2 least-squares shortcut used for interventions.
  `exclude` bans words (for example an answer's own tokens, the paper's "one-hop" rule).

`MC.recon` (ReconCov, Eq. 35) tells how much of a vector a set explains.

## Interventions (Eqs. 24-28)

Using the concept sets as a subspace `P`, `MC.op_*` edit the model's states during a forward pass:

| Operation | What it does |
|---|---|
| `op_pairswap` | swap a concept between two examples |
| `op_subrep` | `h' = (I - P) h_source + P h_target`: replace only the concept's subspace |
| `op_abin` | ablate-and-inject: scale the concept's component (`alpha = 0.5`) |
| `op_fullrep` | replace the whole state |

The paper's metrics (NR, SR, NSR, cosines, AUC; Eqs. 29-36) measure how much the answer moves, and `exp_*` / `plot_*` functions
in the file reproduce one experiment each. `mc_lens_colab.ipynb` runs them in order.

## The image explorer

`ImageProbe` and `explorer` (used by `mc_lens_image_explorer.ipynb`) apply the readout to one uploaded image:

- **Top word per region:** states averaged in each cell of a grid, then read out.
- **Where each word wins** (the paper's Example 4): each patch is coloured by the highest-scoring of the words you list. Scores are
  made relative to each word's average over the image, and a word only counts if it is in the top *cut-off* of that patch's readout.
  Add background words (grass, sky, wall), otherwise every patch must pick one of the few words you gave.
- **Rank at every stage:** where along the model a word becomes readable.
- **Grid size:** the map has one cell per vision patch, so `IMAGE_SIZE` sets its detail (Qwen uses 16 px patches: 448 gives 28x28,
  1024 gives 64x64). The lens was fitted at smaller sizes, so readouts can shift.
- **Hover:** the pictures under the figure show the top words of a region or patch.

The decoder is causal and the image comes first in the message, so image-token states never see the prompt; only the text and
pre-answer positions react to it.

## Models and files

Presets (`mc.PRESETS`): `smolvlm-256m`, `smolvlm-500m`, `qwen3-vl-2b`, `qwen3-vl-4b`, `qwen3-vl-8b`, `gemma-3-4b`. Fitted lenses are
`*.pt` files in `SAVE_DIR` (`mclens_out`, or `MyDrive/mclens` with `USE_DRIVE`); `mc.find_lens` finds one for a model, and an
unfinished fit resumes if the settings are the same. Hardware needs are in [models.md](models.md).
