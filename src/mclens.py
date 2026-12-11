"""mclens - MC-Lens (Multimodal Concept Lens) for vision-language models, in one file.

An implementation of Huang & Wang (2026), "Probing the 'Conscious' Mind: Selective Access and Global Workspace in
Vision-Language Models" (arXiv:2611.26590), built on the Jacobian lens of Gurnee et al. (2026).

    import mclens as mc
    vlm  = mc.VLM.load("qwen3-vl-2b")                        # or "qwen3-vl-4b", "qwen3-vl-8b", "smolvlm-256m", ...
    data = mc.aokvqa(16, split="train")                       # (image, question, answer) fitting examples
    lens = mc.fit(vlm, data)                                  # L-Lens + V-Lens + connector lenses, Eqs. 3-7
    R    = mc.MC(vlm, lens)                                   # readout, concept sets, interventions
    R.logits("D25", h)                                        # softmax(W_U Norm[J_l (h - mu)]), Eqs. 9 and 13

What is in here, by paper section:
    2.1  fit()                    Jacobian averaged over examples, positions and (for the L-Lens) token categories
    2.2  MC.logits / MC.rank      vocabulary readout, single-position or mean readout, reference centring
    2.3  word_forms / MC.greedy   word-form concept sets F_<=j and greedy J@k sets (OMP-style, NNLS refit)
    2.4  MC.op_*                  PairSwap, SubRep, AbIn, FullRep interventions
    3-7  exp_* / plot_*           one function per experiment, each returning a DataFrame, plus its figure

Where the paper leaves a detail open, the choice made here is written in the docstring ("Choice:"). The THINGS image set
needs registration, so object concepts come from COCO images in which one category dominates.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import os
import random
import re
import time
import unicodedata
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
from torch import nn

__version__ = "0.1.0"

# ============================================================================================ models
PRESETS: dict[str, dict] = {
    # tiny models: for checking that the pipeline runs (fit in minutes on a T4); they know little about flags
    "smolvlm-256m": dict(repo="HuggingFaceTB/SmolVLM-256M-Instruct", image_size=512, fit_size=512, n_fit=48, gpu="T4"),
    "smolvlm-500m": dict(repo="HuggingFaceTB/SmolVLM-500M-Instruct", image_size=512, fit_size=512, n_fit=32, gpu="T4"),
    # the paper's main family
    "qwen3-vl-2b": dict(repo="Qwen/Qwen3-VL-2B-Instruct", image_size=448, fit_size=320, n_fit=24, gpu="T4 / L4"),
    "qwen3-vl-4b": dict(repo="Qwen/Qwen3-VL-4B-Instruct", image_size=448, fit_size=320, n_fit=16, gpu="L4 / A100"),
    "qwen3-vl-8b": dict(repo="Qwen/Qwen3-VL-8B-Instruct", image_size=448, fit_size=320, n_fit=16, gpu="A100"),
    # also in the paper; gated on Hugging Face (accept the licence, set HF_TOKEN)
    "gemma-3-4b": dict(repo="google/gemma-3-4b-it", image_size=896, fit_size=896, n_fit=12, gpu="L4 / A100"),
}

# Palette: fixed categorical order (validated for colour-vision deficiency), text inks, sequential and diverging ramps.
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#efefef"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f9c0c0", "#ec4647", "#a51d1e"]


def _gain(norm: nn.Module) -> torch.Tensor:
    """Per-channel gain of the final RMSNorm (Gemma stores w and multiplies by 1 + w)."""
    w = norm.weight.detach().float()
    return (1.0 + w) if "gemma" in type(norm).__name__.lower() else w


def _bnd(t: torch.Tensor, B: int) -> torch.Tensor:
    """Any captured activation as [B, n, d] (Qwen's vision tower keeps patches flat, [B*n, d])."""
    return t if t.dim() == 3 else t.reshape(B, -1, t.shape[-1])


def _oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


@dataclass
class Enc:
    """One processed input: model inputs on the device, token ids, image-token positions."""
    inputs: dict
    ids: list[int]
    img: torch.Tensor                 # positions of image tokens in the decoder sequence
    text: str
    question: str = ""
    answer: str | None = None

    @property
    def T(self) -> int:
        return len(self.ids)

    @property
    def last(self) -> int:
        """Pre-answer position: the last token of the prompt (for encodings made without an answer)."""
        return self.T - 1

    @property
    def edit_from(self) -> int:
        """First position where two runs that differ only in the image can differ."""
        return int(self.img.min()) if len(self.img) else 0


class VLM:
    """A Hugging Face vision-language model with its stages (encoder blocks, connector steps, decoder layers) found."""

    def __init__(self, model, processor, name: str = "model", image_size: int = 448, fit_size: int | None = None):
        self.model = model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.proc = processor
        self.tok = getattr(processor, "tokenizer", processor)
        self.name = name
        self.image_size = image_size
        self.fit_size = fit_size or image_size
        self.base = getattr(model, "model", model)          # the trunk without the LM head
        self._find_layout()
        cfg = model.config
        self.image_token_id = next((getattr(cfg, k) for k in ("image_token_id", "image_token_index")
                                    if isinstance(getattr(cfg, k, None), int)), None)
        if self.image_token_id is None:
            for t in ("<|image_pad|>", "<image_soft_token>", "<image>"):
                i = self.tok.convert_tokens_to_ids(t)
                if isinstance(i, int) and i != self.tok.unk_token_id:
                    self.image_token_id = i
                    break
        self.n_vocab = min(len(self.tok), self.lm_head.weight.shape[0])
        self.gain = _gain(self.final_norm).to(self.device)
        special = set(self.tok.all_special_ids) | set(self.tok.get_added_vocab().values())
        self.special = special
        self._letters: torch.Tensor | None = None
        self._letter_pos: torch.Tensor | None = None
        self._letter_set: set[int] | None = None

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, name: str, dtype=None, device_map: str | None = None, **kw) -> "VLM":
        """Load a preset (see PRESETS) or any Hugging Face repo id that AutoModelForImageTextToText can open."""
        import transformers
        p = PRESETS.get(name, {"repo": name})
        dtype = dtype or (torch.bfloat16 if torch.cuda.is_available() else torch.float32)
        device_map = device_map or ("cuda" if torch.cuda.is_available() else "cpu")
        proc = transformers.AutoProcessor.from_pretrained(p["repo"])
        ip = getattr(proc, "image_processor", None)
        if ip is not None and hasattr(ip, "do_image_splitting"):
            ip.do_image_splitting = False              # SmolVLM: one square image, no tiles, so patches form one grid
        Auto = getattr(transformers, "AutoModelForImageTextToText", None) or transformers.AutoModelForVision2Seq
        try:
            model = Auto.from_pretrained(p["repo"], dtype=dtype, device_map=device_map, **kw)
        except TypeError:                              # transformers < 4.56 calls it torch_dtype
            model = Auto.from_pretrained(p["repo"], torch_dtype=dtype, device_map=device_map, **kw)
        return cls(model, proc, name=name, image_size=p.get("image_size", 448), fit_size=p.get("fit_size"))

    def _find_layout(self) -> None:
        mods = dict(self.model.named_modules())
        vis = lambda n: any(k in n.lower() for k in ("vision", "visual"))
        lists = [(n, m) for n, m in mods.items() if isinstance(m, nn.ModuleList) and len(m) >= 2]
        text = [(n, m) for n, m in lists if n.endswith("layers") and not vis(n)]
        if not text:
            raise RuntimeError("could not find the decoder layers")
        tname, self.layers = max(text, key=lambda x: len(x[1]))
        self.final_norm = getattr(mods[tname.rsplit(".", 1)[0]], "norm")
        self.lm_head = self.model.get_output_embeddings()
        venc = [(n, m) for n, m in lists if vis(n) and n.split(".")[-1] in ("blocks", "layers") and "merger" not in n]
        self.vis_blocks = max(venc, key=lambda x: len(x[1]))[1] if venc else None
        conn = [m for n, m in mods.items() if n.endswith(("visual.merger", "connector", "multi_modal_projector", "mm_projector"))]
        self.connector = conn[0] if conn else None

        st: dict[str, nn.Module] = {}
        if self.vis_blocks is not None:
            for i, b in enumerate(self.vis_blocks):
                st[f"E{i}"] = b
        if self.connector is not None:
            leaves = [(n, m) for n, m in self.connector.named_modules() if n and not list(m.children())]
            keep = lambda m: isinstance(m, nn.Linear) or any(k in type(m).__name__ for k in ("Norm", "GELU", "SiLU", "Act"))
            leaves = [(n, m) for n, m in leaves if keep(m)]
            for n, m in leaves:
                st[f"C:{n}"] = m
            if not leaves or not isinstance(leaves[-1][1], nn.Linear):
                st["C:out"] = self.connector
        for i, l in enumerate(self.layers):
            st[f"D{i}"] = l
        self.stage_modules = st
        self.enc_stages = [s for s in st if s.startswith("E")]
        self.conn_stages = [s for s in st if s.startswith("C")]
        self.dec_stages = [s for s in st if s.startswith("D")]
        self.final_stage = self.dec_stages[-1]

    def __repr__(self) -> str:
        return (f"VLM({self.name}: {len(self.enc_stages)} encoder blocks, connector steps {self.conn_stages}, "
                f"{len(self.dec_stages)} decoder layers, d_model={self.d_model}, image token id {self.image_token_id})")

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def d_model(self) -> int:
        return self.lm_head.weight.shape[1]

    @property
    def n_layers(self) -> int:
        return len(self.dec_stages)

    def D(self, frac: float) -> str:
        """Decoder stage at a fraction of depth (the paper's D32 of 36 layers is D(32/35))."""
        return f"D{round(frac * (self.n_layers - 1))}"

    # ------------------------------------------------------------------ tokens
    def single_ids(self, strings: Iterable[str]) -> set[int]:
        out = set()
        for s in strings:
            ids = self.tok(s, add_special_tokens=False).input_ids
            if len(ids) == 1:
                out.add(ids[0])
        return out

    def first_subtokens(self, strings: Iterable[str]) -> set[int]:
        out = set()
        for s in strings:
            ids = self.tok(s, add_special_tokens=False).input_ids
            if len(ids) > 1 and any(ch.isalpha() for ch in self.tok.decode(ids[:1])):
                out.add(ids[0])
        return out

    def dec(self, t: int) -> str:
        return self.tok.decode([int(t)])

    def letters(self) -> torch.Tensor:
        """V': ids of tokens whose text has at least one letter (the candidates for greedy selection)."""
        if self._letters is None:
            texts = self.tok.batch_decode([[i] for i in range(self.n_vocab)])
            keep = [i for i, s in enumerate(texts) if any(ch.isalpha() for ch in s) and i not in self.special]
            self._letters = torch.tensor(keep, dtype=torch.long, device=self.device)
            pos = torch.full((self.lm_head.weight.shape[0],), -1, dtype=torch.long, device=self.device)
            pos[self._letters] = torch.arange(len(keep), device=self.device)
            self._letter_pos = pos
            self._letter_set = set(keep)
        return self._letters

    # ------------------------------------------------------------------ inputs
    def prep(self, image, size: int | None = None):
        """RGB, squashed to a square (keeps every object and its left/middle/right position; equal token counts)."""
        s = size or self.image_size
        return image.convert("RGB").resize((s, s), resample=3)

    def grey(self, size: int | None = None):
        from PIL import Image
        s = size or self.image_size
        return Image.new("RGB", (s, s), (128, 128, 128))

    def encode(self, question: str, image=None, answer: str | None = None, size: int | None = None,
               text_first: bool = False) -> Enc:
        pic = [{"type": "image"}] if image is not None else []
        content = ([{"type": "text", "text": question}] + pic) if text_first else (pic + [{"type": "text", "text": question}])
        msgs = [{"role": "user", "content": content}]
        if answer is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=answer is None, tokenize=False)
        kw: dict[str, Any] = dict(text=[text], return_tensors="pt", add_special_tokens=False)
        if image is not None:
            kw["images"] = [self.prep(image, size)]
        inputs = dict(self.proc(**kw))
        for k, v in inputs.items():
            if torch.is_tensor(v):
                v = v.to(self.device)
                inputs[k] = v.to(self.model.dtype) if v.is_floating_point() else v
        ids = inputs["input_ids"][0].tolist()
        img = torch.tensor([i for i, t in enumerate(ids) if t == self.image_token_id], dtype=torch.long)
        return Enc(inputs, ids, img, text, question, answer)

    def categories(self, enc: Enc, spans: Sequence[str]) -> dict[str, torch.Tensor]:
        """Token categories of the L-Lens fit: img (image tokens), txt (question and answer text), tpl (the rest)."""
        pieces = [self.tok.decode([i]) for i in enc.ids]
        starts, pos = [], 0
        for p in pieces:
            starts.append(pos)
            pos += len(p)
        full = "".join(pieces)
        in_text = torch.zeros(enc.T, dtype=torch.bool)
        for j, s in enumerate(s for s in spans if s):
            a = full.rfind(s) if j else full.find(s)          # question: first occurrence; answer: last
            if a < 0:
                continue
            b = a + len(s)
            for i, (st, p) in enumerate(zip(starts, pieces)):
                if st < b and st + len(p) > a:
                    in_text[i] = True
        img = torch.zeros(enc.T, dtype=torch.bool)
        img[enc.img] = True
        special = torch.tensor([i in self.special for i in enc.ids])
        txt = in_text & ~img & ~special
        return {"img": img, "txt": txt, "tpl": ~img & ~txt}

    # ------------------------------------------------------------------ running
    @contextlib.contextmanager
    def capture(self, stages: Sequence[str] = (), grad: bool = False, edits: dict[str, Callable] | None = None):
        """Record stage outputs (and optionally replace them with edits[stage](t) -> t or None)."""
        rec: dict[str, torch.Tensor] = {}
        edits = edits or {}
        want = set(stages)
        handles = []
        for s in dict.fromkeys([*stages, *edits]):
            def hook(mod, inp, out, s=s):
                t = out if torch.is_tensor(out) else out[0]
                new = t
                if s in edits:
                    r = edits[s](t)
                    new = t if r is None else r
                if grad and not new.requires_grad and new.is_floating_point():
                    new.requires_grad_(True)           # first captured stage roots the autograd graph
                if s in want:
                    rec[s] = new if grad else new.detach()
                if new is t:
                    return None
                return new if torch.is_tensor(out) else (new, *out[1:])
            handles.append(self.stage_modules[s].register_forward_hook(hook))
        try:
            yield rec
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def run(self, enc: Enc, stages: Sequence[str], edits: dict | None = None) -> dict[str, torch.Tensor]:
        """Stage outputs for one input, each [n, d] float32 (n = tokens, or patches for encoder stages)."""
        with self.capture(stages, edits=edits) as rec:
            self.base(**enc.inputs, use_cache=False)
        return {s: _bnd(rec[s], 1)[0].float() for s in stages}

    @torch.no_grad()
    def unembed(self, z: torch.Tensor) -> torch.Tensor:
        """W_U Norm[z] in float32, over the tokenizer's vocabulary."""
        x = self.final_norm(z.to(self.device, self.lm_head.weight.dtype))
        return self.lm_head(x).float()[..., : self.n_vocab]

    @torch.no_grad()
    def generate(self, enc: Enc, max_new_tokens: int = 8, edits: dict | None = None) -> tuple[str, torch.Tensor]:
        """Greedy answer and the first step's raw logits. Edits act on the prompt pass only (the KV cache keeps them)."""
        with self.capture((), edits=edits):
            out = self.model.generate(**enc.inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, repetition_penalty=1.0, output_logits=True,
                                      return_dict_in_generate=True)
        new = out.sequences[0, enc.T:]
        self.last_ids = new.tolist()
        return self.tok.decode(new, skip_special_tokens=True).strip(), out.logits[0][0].float()[: self.n_vocab]

    def patch_grid(self, enc: Enc) -> tuple[int, int, torch.Tensor]:
        """(rows, cols, rc) with rc[i] = row * cols + col of encoder patch i."""
        g = enc.inputs.get("image_grid_thw")
        if g is not None:                                   # Qwen: patches come in 2x2 merge windows
            _, h, w = (int(x) for x in g[0])
            m = int(getattr(getattr(self.model.config, "vision_config", None), "spatial_merge_size", 2))
            order = [(br * m + ir) * w + (bc * m + ic) for br in range(h // m) for bc in range(w // m)
                     for ir in range(m) for ic in range(m)]
            return h, w, torch.tensor(order)
        return None, None, None                             # row-major square grid; size known after a run


def _replicate(inputs: dict, B: int) -> dict:
    return {k: (torch.cat([v] * B, 0) if torch.is_tensor(v) else v) for k, v in inputs.items()}


# ============================================================================================ the lens
class MCLens:
    """Fitted Jacobians: J[stage] maps that stage's state to the final decoder state (d_model x d_stage)."""

    def __init__(self, J: dict[str, torch.Tensor], n: int, meta: dict | None = None):
        self.J = J
        self.n = n
        self.meta = meta or {}

    def __repr__(self) -> str:
        return f"MCLens({len(self.J)} stages, fitted on {self.n} examples)"

    def save(self, path: str | os.PathLike) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"J": {k: v.to("cpu", torch.float16) for k, v in self.J.items()}, "n": self.n, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str | os.PathLike, device="cuda", dtype=torch.bfloat16) -> "MCLens":
        d = torch.load(path, map_location="cpu")
        return cls({k: v.to(device, dtype) for k, v in d["J"].items()}, d["n"], d.get("meta"))


def _from_progress(path: str, device="cuda", dtype=torch.bfloat16) -> MCLens:
    """A usable lens from an unfinished fit: the running sums in a progress file divided by the examples done."""
    st = torch.load(path, map_location="cpu")
    n = int(st["n"])
    return MCLens({k: (v / n).to(device, dtype) for k, v in st["acc"].items()}, n, {"partial": True})


def find_lens(model: str, dirs: Sequence[str], log: Callable = print, min_examples: int = 0,
              use_unfinished: bool = True) -> MCLens | None:
    """Load the best saved lens for a model from the given folders and say what was found. A finished lens
    (<model>_mclens_n<N>.pt, largest N) is preferred; otherwise the progress file of an unfinished fit
    (<model>_fit_progress_n*.pt) is used, with however many examples it had completed.
    min_examples: ignore finished lenses fitted on fewer examples. use_unfinished=False: never use a progress file
    (so that the caller fits, which resumes it)."""
    import glob
    seen = []
    for d in dirs:
        ok = os.path.isdir(d)
        names = sorted(os.listdir(d)) if ok else []
        log(f"  {d}: " + (", ".join(names) if names else ("empty" if ok else "folder not found")))
        seen += [os.path.join(d, n) for n in names]
    pre = f"{model}_"
    done = [f for f in seen if os.path.basename(f).startswith(pre + "mclens_n") and f.endswith(".pt")]
    part = [f for f in seen if os.path.basename(f).startswith(pre + "fit_progress_n") and f.endswith(".pt")]
    num = lambda f: int(re.search(r"_n(\d+)", os.path.basename(f)).group(1))
    small = [f for f in done if num(f) < min_examples]
    done = [f for f in done if num(f) >= min_examples]
    if small and not done:
        log(f"found only lenses with fewer than {min_examples} examples: {[os.path.basename(f) for f in small]}")
    full = lambda f: bool(re.search(r"_n\d+\.pt$", f))        # a lens fitted without skipping encoder blocks
    if done:
        best = max(done, key=lambda f: (full(f), num(f)))
        log(f"loaded finished lens {best}")
        return MCLens.load(best)
    if part and use_unfinished:
        best = max(part, key=lambda f: os.path.getmtime(f))
        lens = _from_progress(best)
        log(f"no finished lens; using the unfinished fit {best} ({lens.n} examples done). "
            "It is usable but noisier than a full fit; finish the fit when you can.")
        return lens
    return None


def fit(vlm: VLM, examples: Sequence[dict], *, dim_batch: int = 8, skip_first: int = 16, size: int | None = None,
        vision: bool = True, enc_from: float = 0.0, path: str | None = None, save_every: int = 4,
        snapshot: str | None = None, log: Callable = print) -> MCLens:
    """Fit MC-Lens (Eqs. 3-7) on examples [{image, question, answer}].

    For each example: one forward on dim_batch copies, then ceil(d_model / dim_batch) backward passes, each seeding a
    one-hot cotangent at every final-layer text position q (Q_i: not image, not padding, not the first `skip_first`
    positions, not the last). One backward yields rows of J for every stage at once, so the V-Lens and connector
    lenses cost no extra passes.
      L-Lens (decoder):  rows = sum_c 1/|K| * mean_{p in C_c} grad[p], categories K = {img, txt, tpl} (Eq. 6); the
                         restriction q >= p holds by causality.
      V-Lens (encoder) and connector lenses: rows = mean over patches (Eq. 7).
    Choice: like Eq. 3, the Jacobian is summed over q; the readout normalises, so the overall scale does not matter.
    `path` saves progress every `save_every` examples and resumes from it; `snapshot` (a stage) keeps J after
    1, 2, 4, ... examples for the fitting-set-size check (paper, Appendix B.1).

    Speed: `dim_batch` copies of the input go through one backward pass, so larger is faster until memory runs out
    (it is halved automatically on an out-of-memory error). `enc_from` in [0, 1) skips that fraction of the vision
    encoder's early blocks: no lens is fitted for them, and backward passes stop before reaching them (the encoder is
    about half the cost). `vision=False` skips the encoder and connector altogether. Running sums stay on the GPU
    when they fit, which avoids a GPU-to-CPU copy per stage per pass.
    """
    skip = set(vlm.enc_stages[: int(enc_from * len(vlm.enc_stages))])
    stages = [s for s in vlm.stage_modules if (vision or s.startswith("D")) and s not in skip]
    final = vlm.final_stage
    sources = [s for s in stages if s != final]
    d = vlm.d_model
    acc: dict[str, torch.Tensor] = {}
    n_done, snaps = 0, {}
    on_gpu = False
    if torch.cuda.is_available() and vlm.device.type == "cuda":
        need = len(sources) * d * d * 4                      # upper bound: every stage as wide as the decoder
        on_gpu = need < 0.25 * torch.cuda.mem_get_info(vlm.device)[0]
    adev = vlm.device if on_gpu else torch.device("cpu")
    if path and Path(path).exists():
        st = torch.load(path, map_location="cpu")
        acc, n_done, snaps = {k: v.to(adev) for k, v in st["acc"].items()}, st["n"], st.get("snaps", {})
        log(f"resuming from {path}: {n_done} examples already done")
    sync = torch.cuda.synchronize if adev.type == "cuda" else (lambda: None)
    B = dim_batch
    t0, n_start = time.time(), n_done
    for i, ex in enumerate(examples):
        if i < n_done:
            continue
        enc = vlm.encode(ex["question"], ex["image"], answer=ex["answer"], size=size or vlm.fit_size)
        cats = vlm.categories(enc, [ex["question"], ex["answer"]])
        valid = torch.zeros(enc.T, dtype=torch.bool)
        valid[skip_first: enc.T - 1] = True
        Q = (valid & ~cats["img"]).nonzero().squeeze(1)
        w = torch.zeros(enc.T)
        K = [c for c in cats.values() if (c & valid).any()]
        for c in K:
            idx = c & valid
            w[idx] += 1.0 / (len(K) * idx.sum())
        if len(Q) == 0:
            log(f"example {i}: sequence too short, skipped")
            continue
        start, oom = 0, False
        while start < d:
            try:
                with torch.enable_grad(), vlm.capture(stages, grad=True) as rec:
                    sync(); t_f = time.time()
                    vlm.base(**_replicate(enc.inputs, B), use_cache=False)
                    sync(); t_f = time.time() - t_f
                    out = rec[final]
                    srcs = [rec[s] for s in sources]
                    cot = torch.zeros_like(out)
                    Qd = Q.to(out.device)
                    b = torch.arange(B, device=out.device)
                    while start < d:
                        n = min(B, d - start)
                        cot.zero_()
                        cot[b[:n, None], Qd[None, :], start + b[:n, None]] = 1.0
                        t_b = time.time()
                        grads = torch.autograd.grad(out, srcs, cot, retain_graph=start + n < d, allow_unused=True)
                        upd = {}                    # added to the sums only when every stage succeeded (no double counting)
                        for s, g in zip(sources, grads):
                            if g is None:
                                continue
                            g = _bnd(g, B)[:n].float()
                            upd[s] = torch.einsum("btd,t->bd", g, w.to(g.device)) if s.startswith("D") else g.mean(1)
                        for s, r in upd.items():
                            if s not in acc:
                                acc[s] = torch.zeros(d, r.shape[-1], device=adev)
                            acc[s][start: start + n] += r.to(adev)
                        del grads, upd
                        if i == n_start and start == 0:
                            sync()
                            log(f"  timing: forward {t_f:.1f}s on {B} copies, one backward pass {time.time() - t_b:.2f}s; "
                                f"{math.ceil(d / B)} passes per example, sums on {'GPU' if on_gpu else 'CPU'}")
                        start += n
            except RuntimeError as e:
                if not _oom(e) or B == 1:
                    raise
                oom = True
            if oom:                                  # leave the except block first, so the failed graph can be freed
                oom = False
                out = srcs = cot = grads = rec = None
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                B //= 2
                log(f"out of GPU memory: dim_batch -> {B}")
        n_done = i + 1
        if snapshot and snapshot in acc and (n_done & (n_done - 1)) == 0:
            snaps[n_done] = (acc[snapshot] / n_done).cpu().clone()
        if n_done == 1 or n_done % save_every == 0 or n_done == len(examples):
            el = time.time() - t0
            per = el / max(1, n_done - n_start)
            log(f"  {n_done}/{len(examples)} examples, {el / 60:.1f} min so far, ~{per * (len(examples) - n_done) / 60:.1f} min to go"
                f" (dim_batch {B}, {enc.T} tokens)")
            if path:
                tmp = str(path) + ".tmp"
                torch.save({"acc": {k: v.cpu() for k, v in acc.items()}, "n": n_done, "snaps": snaps}, tmp)
                os.replace(tmp, path)
    J = {s: (a / n_done).to(vlm.device, torch.bfloat16) for s, a in acc.items()}
    meta = dict(model=vlm.name, n=n_done, size=size or vlm.fit_size, skip_first=skip_first, enc_from=enc_from,
                snaps={k: v.to(torch.float16) for k, v in snaps.items()}, snapshot=snapshot)
    return MCLens(J, n_done, meta)


# ============================================================================================ readout, concepts, edits
class MC:
    """Readout (Eqs. 8-13), vocabulary directions and concept sets (Eqs. 14-23), interventions (Eqs. 24-28)."""

    def __init__(self, vlm: VLM, lens: MCLens):
        self.vlm, self.lens = vlm, lens
        self._phi: tuple | None = None
        self.mu: dict[str, torch.Tensor] = {}          # reference means of mean-image states (centring)
        self.workspace: tuple[int, int] | None = None  # decoder-layer range, for shading the plots

    # ------------------------------------------------------------------ readout
    def J(self, stage: str) -> torch.Tensor | None:
        if stage == self.vlm.final_stage:
            return None
        if stage not in self.lens.J:
            raise KeyError(f"no lens was fitted for stage {stage} (the lens skipped the early encoder: "
                           f"enc_from={self.lens.meta.get('enc_from')}); use a later stage or refit with enc_from=0")
        return self.lens.J[stage]

    def transport(self, stage: str, h: torch.Tensor, mu: torch.Tensor | None = None) -> torch.Tensor:
        h = h.float().to(self.vlm.device)
        if mu is not None:
            h = h - mu.float().to(h.device)
        J = self.J(stage)
        return h if J is None else h @ J.float().T

    @torch.no_grad()
    def logits(self, stage: str, h: torch.Tensor, mu: torch.Tensor | None = None) -> torch.Tensor:
        """Lens logits W_U Norm[J_l (h - mu)] (Eq. 13); without mu this is Eq. 9."""
        return self.vlm.unembed(self.transport(stage, h, mu))

    @torch.no_grad()
    def logit_lens(self, h: torch.Tensor) -> torch.Tensor:
        return self.vlm.unembed(h.float())

    @staticmethod
    def rank(logits: torch.Tensor, ids: Iterable[int]) -> torch.Tensor:
        """Best (1-based) rank over a set of token ids, for each row of logits [..., V]."""
        ids = torch.tensor(sorted(ids), dtype=torch.long, device=logits.device)
        if len(ids) == 0:
            return torch.full(logits.shape[:-1], -1, dtype=torch.long, device=logits.device)
        best = logits[..., ids].max(-1).values
        return (logits > best[..., None]).sum(-1) + 1

    def top(self, logits: torch.Tensor, k: int = 10) -> list[str]:
        return [self.vlm.dec(i) for i in logits.topk(k).indices.tolist()]

    @torch.no_grad()
    def reference_means(self, images: Sequence, stages: Sequence[str] | None = None, size: int | None = None,
                        prompt: str = "Describe this image.") -> dict[str, torch.Tensor]:
        """mu_l (Eq. 11): mean over natural reference photos of the mean image state at each stage."""
        stages = list(stages or self.vlm.stage_modules)
        tot: dict[str, torch.Tensor] = {}
        for im in images:
            enc = self.vlm.encode(prompt, im, size=size)
            for s, h in self.vlm.run(enc, stages).items():
                v = image_mean(self.vlm, enc, s, h)
                tot[s] = tot.get(s, 0) + v
        self.mu = {s: v / len(images) for s, v in tot.items()}
        return self.mu

    # ------------------------------------------------------------------ vocabulary directions
    def phi_bar(self, stage: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Unit vocabulary directions phi_bar_{l,w} = J_l^T u_w / ||.|| over V' (Eq. 15). Returns (Phi [V', d], ids)."""
        if self._phi is not None and self._phi[0] == stage:
            return self._phi[1], self._phi[2]
        self._phi = None
        torch.cuda.empty_cache()
        ids = self.vlm.letters()
        W = self.vlm.lm_head.weight
        J = self.J(stage)
        out = torch.empty(len(ids), J.shape[1] if J is not None else W.shape[1], dtype=torch.bfloat16, device=W.device)
        g = self.vlm.gain.to(W.dtype)
        for a in range(0, len(ids), 16384):
            rows = W[ids[a: a + 16384]] * g
            rows = rows.float() if J is None else (rows @ J.to(W.dtype)).float()
            out[a: a + 16384] = (rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(torch.bfloat16)
        self._phi = (stage, out, ids)
        return out, ids

    def dirs(self, stage: str, ids: Iterable[int], unit: bool = True) -> torch.Tensor:
        """phi_{l,w} (or unit phi_bar) for given tokens, [m, d] float32."""
        ids = torch.tensor(sorted(ids), dtype=torch.long, device=self.vlm.device)
        rows = self.vlm.lm_head.weight[ids].float() * self.vlm.gain
        J = self.J(stage)
        if J is not None:
            rows = rows @ J.float()
        return rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12) if unit else rows

    # ------------------------------------------------------------------ concept sets
    @torch.no_grad()
    def greedy(self, stage: str, DZ: torch.Tensor, k: int, exclude: Iterable[int] | Sequence[Iterable[int]] | None = None,
               refit: str = "ls") -> list[list[int]]:
        """J@k (Eqs. 20-23) for each row of DZ [C, d]: pick the unit direction best aligned with the residual, refit
        non-negative coefficients, repeat; stop at k or when no direction has a positive inner product.
        refit="nnls" solves Eq. 22 exactly (scipy); refit="ls" is the paper's Appendix A.2 shortcut used for the
        interventions (least squares, negative coefficients set to zero)."""
        P, ids = self.phi_bar(stage)
        DZ = DZ.float().to(P.device)
        C = DZ.shape[0]
        ban = torch.zeros(C, P.shape[0], dtype=torch.bool, device=P.device)
        if exclude is not None:
            ex = list(exclude)
            per = ex if ex and not isinstance(ex[0], int) else [ex] * C
            for c, e in enumerate(per):
                e = torch.tensor(sorted(e), dtype=torch.long, device=P.device)
                if len(e):
                    j = self.vlm._letter_pos[e]
                    ban[c, j[j >= 0]] = True
        chosen = torch.zeros(C, 0, dtype=torch.long, device=P.device)
        active = torch.ones(C, dtype=torch.bool, device=P.device)
        E = DZ.clone()
        for _ in range(k):
            corr = (E.to(P.dtype) @ P.T).float().masked_fill(ban, -float("inf"))
            best, j = corr.max(1)
            active &= best > 0
            if not active.any():
                break
            j = torch.where(active, j, torch.full_like(j, -1))
            chosen = torch.cat([chosen, j[:, None]], 1)
            ban[active, j[active]] = True
            A = active.nonzero().squeeze(1)
            idx = chosen[A]                                            # active rows have no -1 entries
            Bm = P[idx].float()                                        # [a, t, d]
            if refit == "nnls":
                beta = torch.stack([_nnls(Bm[i].T, DZ[a]) for i, a in enumerate(A.tolist())])
            else:
                beta = torch.linalg.lstsq(Bm.transpose(1, 2), DZ[A][..., None]).solution[..., 0].clamp_min(0)
            E[A] = DZ[A] - torch.einsum("at,atd->ad", beta, Bm)
        ids = ids.tolist()
        return [[ids[i] for i in row if i >= 0] for row in chosen.tolist()]

    def recon(self, stage: str, dz: torch.Tensor, ids: Iterable[int]) -> float:
        """ReconCov (Eq. 35): share of ||dz||^2 explained by a non-negative combination of the set's unit directions."""
        ids = list(ids)
        if not ids:
            return 0.0
        Bm = self.dirs(stage, ids).T
        dz = dz.float().to(Bm.device)
        beta = _nnls(Bm, dz)
        return float(1 - (dz - Bm @ beta).pow(2).sum() / dz.pow(2).sum())

    # ------------------------------------------------------------------ interventions (edit functions per stage)
    def op_subrep(self, stage: str, ids: Iterable[int], h_t: torch.Tensor, positions: slice, T: int):
        """SubRep (Eq. 27): h' = (I - P) h_s + P h_t, P = B B^+ over the union set's unit directions."""
        Bm = self.dirs(stage, ids).T                                    # d x m
        Bp = torch.linalg.pinv(Bm)
        ht = h_t[positions].float().to(Bm.device)
        Pht = (ht @ Bp.T) @ Bm.T

        def f(t):
            if t.shape[-2] != T:
                return None
            h = t[:, positions].float()
            t = t.clone()
            t[:, positions] = (h - (h @ Bp.T) @ Bm.T + Pht).to(t.dtype)
            return t
        return f

    def op_pairswap(self, stage: str, id_s: int, id_t: int, positions: slice, T: int):
        """PairSwap (Eqs. S1-S2): swap the coordinates on raw phi_s, phi_t."""
        V = self.dirs(stage, [id_s], unit=False)[0], self.dirs(stage, [id_t], unit=False)[0]
        V = torch.stack(V, 1)                                           # d x 2
        Vp = torch.linalg.pinv(V)

        def f(t):
            if t.shape[-2] != T:
                return None
            h = t[:, positions].float()
            a = h @ Vp.T
            t = t.clone()
            t[:, positions] = (h + (a.flip(-1) - a) @ V.T).to(t.dtype)
            return t
        return f

    def op_abin(self, stage: str, ids_s: Iterable[int], ids_t: Iterable[int], h_s0: torch.Tensor, positions: slice,
                T: int, alpha: float = 0.5):
        """AbIn (Eqs. S5-S8): remove the source subspace, add alpha * r * mean target direction,
        r = ||P_s h_s0|| at the unedited last prefix position."""
        Bs = self.dirs(stage, ids_s).T
        Bp = torch.linalg.pinv(Bs)
        v = self.dirs(stage, ids_t).mean(0)
        r = (Bs @ (Bp @ h_s0.float().to(Bs.device))).norm()
        add = alpha * r * v

        def f(t):
            if t.shape[-2] != T:
                return None
            h = t[:, positions].float()
            t = t.clone()
            t[:, positions] = (h - (h @ Bp.T) @ Bs.T + add).to(t.dtype)
            return t
        return f

    @staticmethod
    def op_fullrep(h_t: torch.Tensor, positions: slice, T: int):
        """FullRep (Eq. S9): replace the whole state with the target's."""
        def f(t):
            if t.shape[-2] != T:
                return None
            t = t.clone()
            t[:, positions] = h_t[positions].to(t.device, t.dtype)
            return t
        return f


def _nnls(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """argmin_{x >= 0} ||A x - b||  (scipy's Lawson-Hanson; A [d, m])."""
    from scipy.optimize import nnls
    x, _ = nnls(A.double().cpu().numpy(), b.double().cpu().numpy(), maxiter=50 * A.shape[1] + 100)
    return torch.tensor(x, dtype=torch.float32, device=A.device)


def _nnls_batch(G: torch.Tensor, r: torch.Tensor, iters: int = 400) -> torch.Tensor:
    """Batched NNLS in Gram form: argmin_{x>=0} 1/2 x'Gx - r'x, G [m, m], r [n, m]. FISTA from the clipped LS start."""
    L = torch.linalg.eigvalsh(G).max().clamp_min(1e-8)
    x = (r @ torch.linalg.pinv(G)).clamp_min(0)
    y, tk = x.clone(), 1.0
    for _ in range(iters):
        xn = (y - (y @ G - r) / L).clamp_min(0)
        tn = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        y = xn + (tk - 1) / tn * (xn - x)
        x, tk = xn, tn
    return x


def image_mean(vlm: VLM, enc: Enc, stage: str, h: torch.Tensor) -> torch.Tensor:
    """Mean readout state over the image: all patches (encoder, connector) or the image tokens (decoder)."""
    if stage.startswith("D"):
        return h[enc.img.to(h.device)].mean(0)
    return h.mean(0)


# ============================================================================================ word forms
def _variants(word: str) -> list[str]:
    forms = {word, word.lower(), word.capitalize(), word.upper(), word.title()}
    return [p + f for f in forms for p in ("", " ")]


def _inflect(word: str) -> list[str]:
    w = word.lower()
    out = [w + "s", w + "es"]
    if w.endswith("y"):
        out.append(w[:-1] + "ies")
    return out


def word_forms(vlm: VLM, name: str, aliases: Sequence[str] = (), translations: Sequence[str] = (),
               inflect: bool = True) -> dict[str, set[int]]:
    """Word-form concept sets (Eq. 17): F0 = the name token; F<=1 + case and spacing variants; F<=2 + inflections,
    aliases and translations; F<=3 + first sub-tokens of multi-token forms. Only tokens in V' are kept."""
    vlm.letters()
    letters = vlm._letter_set
    f0 = vlm.single_ids([" " + name]) or vlm.single_ids([name])
    f1 = vlm.single_ids(_variants(name))
    more = list(aliases) + list(translations)
    if inflect:
        more += [i for a in [name, *aliases] if a.isalpha() for i in _inflect(a)]
    f2 = vlm.single_ids([v for m in more for v in _variants(m)])
    f3 = vlm.first_subtokens([v for m in [name, *more] for v in _variants(m)])
    F = {"F0": f0, "F≤1": f0 | f1, "F≤2": f0 | f1 | f2, "F≤3": f0 | f1 | f2 | f3}
    return {k: v & letters for k, v in F.items()}


# ============================================================================================ data
COCO_NAMES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
              "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
              "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
              "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
              "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
              "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
              "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
              "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]

# COCO category -> names a model might use (first = the one we ask about). Categories not listed are not used.
OBJ_NAMES = {
    "bicycle": ["bicycle", "bike"], "car": ["car"], "motorcycle": ["motorcycle", "motorbike"],
    "airplane": ["airplane", "plane", "aircraft", "jet"], "bus": ["bus"], "train": ["train"], "truck": ["truck"],
    "boat": ["boat", "ship"], "bench": ["bench"], "bird": ["bird"], "cat": ["cat", "kitten"], "dog": ["dog", "puppy"],
    "horse": ["horse"], "sheep": ["sheep"], "cow": ["cow", "cattle"], "elephant": ["elephant"], "bear": ["bear"],
    "zebra": ["zebra"], "giraffe": ["giraffe"], "backpack": ["backpack"], "umbrella": ["umbrella"],
    "suitcase": ["suitcase", "luggage"], "frisbee": ["frisbee"], "kite": ["kite"], "skateboard": ["skateboard"],
    "surfboard": ["surfboard"], "bottle": ["bottle"], "cup": ["cup", "mug"], "bowl": ["bowl"], "banana": ["banana"],
    "apple": ["apple"], "sandwich": ["sandwich"], "orange": ["orange"], "broccoli": ["broccoli"], "carrot": ["carrot"],
    "pizza": ["pizza"], "donut": ["donut", "doughnut"], "cake": ["cake"], "chair": ["chair"], "couch": ["couch", "sofa"],
    "bed": ["bed"], "dining table": ["table"], "toilet": ["toilet"], "tv": ["television", "tv"],
    "laptop": ["laptop", "computer"], "keyboard": ["keyboard"], "sink": ["sink"], "oven": ["oven"],
    "microwave": ["microwave"], "refrigerator": ["refrigerator", "fridge"], "book": ["book"], "clock": ["clock"],
    "vase": ["vase"], "scissors": ["scissors"], "toothbrush": ["toothbrush"], "cell phone": ["phone", "cellphone"],
    "fire hydrant": ["hydrant"], "potted plant": ["plant"], "sports ball": ["ball"], "tie": ["tie"],
    "handbag": ["handbag", "bag", "purse"], "mouse": ["mouse"], "remote": ["remote"], "wine glass": ["glass"],
    "tennis racket": ["racket"],
}


def object_ids(vlm: VLM, category: str) -> set[int]:
    """Complete single-token name forms of a COCO category (case, spacing, plural)."""
    names = OBJ_NAMES[category]
    return vlm.single_ids([v for n in names for m in (n, *_inflect(n)[:1]) for v in _variants(m)])


def _small(img, side: int = 640):
    img = img.convert("RGB")
    img.thumbnail((side, side))
    return img


def aokvqa(n: int, split: str = "validation", one_word: bool = False, skip: int = 0) -> list[dict]:
    """A-OKVQA examples (streamed): image, question, answer (most common direct answer), rationale."""
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceM4/A-OKVQA", split=split, streaming=True)
    out, seen = [], 0
    for r in ds:
        da = r["direct_answers"]
        da = ast.literal_eval(da) if isinstance(da, str) else da
        if not da:
            continue
        ans = Counter(a.strip() for a in da).most_common(1)[0][0]
        if one_word and not re.fullmatch(r"[A-Za-z]+", ans):
            continue
        seen += 1
        if seen <= skip:
            continue
        out.append(dict(image=_small(r["image"]), question=r["question"], answer=ans,
                        rationale=(r.get("rationales") or [""])[0]))
        if len(out) >= n:
            break
    return out


def coco_pools(n_cats: int = 32, per_cat: int = 4, n_triplets: int = 100, max_scan: int = 5000, cache: str | None = None,
               log: Callable = print) -> dict:
    """Two pools from COCO val (streamed): `dominant` = [(image, category)] where one category covers >= 20 % of the
    image and twice the area of any other (stand-in for THINGS), and `triplets` = [(image, [(category, region)] x 3)]
    with one clearly largest object of a different category in the left, middle and right third (Section 4.1)."""
    import pickle
    if cache and Path(cache).exists():
        return pickle.loads(Path(cache).read_bytes())
    from datasets import load_dataset
    ds = load_dataset("detection-datasets/coco", split="val", streaming=True)
    rows, fmt = [], None
    dom: dict[str, list] = {}
    trip: list = []
    regions = ["left", "middle", "right"]

    def boxes(r):
        W, H = r["width"], r["height"]
        out = []
        for c, b in zip(r["objects"]["category"], r["objects"]["bbox"]):
            x0, y0, a, bb = b
            x1, y1 = (a, bb) if fmt == "xyxy" else (x0 + a, y0 + bb)
            name = COCO_NAMES[c] if isinstance(c, int) else c
            out.append((name, x0 / W, y0 / H, x1 / W, y1 / H))
        return out

    def handle(r):
        bx = boxes(r)
        area: Counter = Counter()
        for name, x0, y0, x1, y1 in bx:
            area[name] += max(0, x1 - x0) * max(0, y1 - y0)
        ranked = area.most_common(2)
        if ranked and ranked[0][0] in OBJ_NAMES and ranked[0][1] >= 0.2 and (len(ranked) < 2 or ranked[0][1] >= 2 * ranked[1][1]):
            c = ranked[0][0]
            if len(dom.get(c, [])) < per_cat and (c in dom or len(dom) < n_cats):
                dom.setdefault(c, []).append(_small(r["image"]))
        if len(trip) < n_triplets:
            pick = []
            for k in range(3):
                inside = sorted(((x1 - x0) * (y1 - y0), name) for name, x0, y0, x1, y1 in bx
                                if name in OBJ_NAMES and int(min(2, (x0 + x1) / 2 * 3)) == k)
                inside = [(a, n) for a, n in inside if a >= 0.015][::-1]
                if not inside:
                    break
                others = [a for a, n in inside[1:] if n != inside[0][1]]
                if others and others[0] > 0.75 * inside[0][0]:
                    break
                pick.append((inside[0][1], regions[k]))
            if len(pick) == 3 and len({n for n, _ in pick}) == 3:
                trip.append((_small(r["image"]), pick))

    for i, r in enumerate(ds):
        if i >= max_scan:
            break
        if fmt is None:                         # learn the box format from the first rows (xywh vs xyxy)
            rows.append(r)
            if len(rows) < 40:
                continue
            xywh = xyxy = 0
            for q in rows:
                for x0, y0, a, b in q["objects"]["bbox"]:
                    xywh += (a < x0 or b < y0)
                    xyxy += (x0 + a > q["width"] + 2 or y0 + b > q["height"] + 2)
            fmt = "xywh" if xywh > xyxy else "xyxy"
            log(f"COCO boxes look like {fmt}")
            for q in rows:
                handle(q)
            rows = []
            continue
        handle(r)
        if len(trip) >= n_triplets and sum(len(v) for v in dom.values()) >= n_cats * per_cat:
            break
    dominant = [(im, c) for c, ims in dom.items() if len(ims) == per_cat for im in ims]
    out = {"dominant": dominant, "triplets": trip}
    log(f"COCO: {len(dominant) // per_cat} concepts x {per_cat} images, {len(trip)} three-object images")
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_bytes(pickle.dumps(out))
    return out


# ------------------------------------------------------------------ flags
# name | iso2 | iso3 | capital(s) | currency name(s) | currency code | continent(s) | tld | calling code | demonym |
# aliases | translations (French, German, Spanish, Russian, Chinese; only those that differ from the English name)
_COUNTRIES = """
Canada|CA|CAN|Ottawa|dollar|CAD|North America|ca|1|Canadian||Kanada,Canadá,Канада,加拿大
Australia|AU|AUS|Canberra|dollar|AUD|Oceania/Australia|au|61|Australian|Aussie|Australie,Australien,Австралия,澳大利亚
Japan|JP|JPN|Tokyo|yen|JPY|Asia|jp|81|Japanese|Nippon|Japon,Japón,Япония,日本
China|CN|CHN|Beijing/Peking|yuan/renminbi|CNY|Asia|cn|86|Chinese|PRC|Chine,Китай,中国
India|IN|IND|New Delhi/Delhi|rupee|INR|Asia|in|91|Indian|Bharat|Inde,Indien,Индия,印度
Brazil|BR|BRA|Brasília/Brasilia|real|BRL|South America|br|55|Brazilian|Brasil|Brésil,Brasilien,Бразилия,巴西
France|FR|FRA|Paris|euro|EUR|Europe|fr|33|French||Frankreich,Francia,Франция,法国
Germany|DE|DEU|Berlin|euro|EUR|Europe|de|49|German|Deutschland|Allemagne,Alemania,Германия,德国
Italy|IT|ITA|Rome/Roma|euro|EUR|Europe|it|39|Italian|Italia|Italie,Italien,Италия,意大利
Spain|ES|ESP|Madrid|euro|EUR|Europe|es|34|Spanish|España|Espagne,Spanien,Испания,西班牙
Mexico|MX|MEX|Mexico City|peso|MXN|North America|mx|52|Mexican|México|Mexique,Mexiko,Мексика,墨西哥
Russia|RU|RUS|Moscow|ruble/rouble|RUB|Europe/Asia|ru|7|Russian|Rossiya|Russie,Russland,Rusia,Россия,俄罗斯
Sweden|SE|SWE|Stockholm|krona|SEK|Europe|se|46|Swedish|Sverige|Suède,Schweden,Suecia,Швеция,瑞典
Norway|NO|NOR|Oslo|krone|NOK|Europe|no|47|Norwegian|Norge|Norvège,Norwegen,Noruega,Норвегия,挪威
Finland|FI|FIN|Helsinki|euro|EUR|Europe|fi|358|Finnish|Suomi|Finlande,Finnland,Finlandia,Финляндия,芬兰
Denmark|DK|DNK|Copenhagen|krone|DKK|Europe|dk|45|Danish|Danmark|Danemark,Dänemark,Dinamarca,Дания,丹麦
Poland|PL|POL|Warsaw|zloty/złoty|PLN|Europe|pl|48|Polish|Polska|Pologne,Polen,Polonia,Польша,波兰
Greece|GR|GRC|Athens|euro|EUR|Europe|gr|30|Greek|Hellas|Grèce,Griechenland,Grecia,Греция,希腊
Turkey|TR|TUR|Ankara|lira|TRY|Asia/Europe|tr|90|Turkish|Türkiye|Turquie,Türkei,Turquía,Турция,土耳其
Egypt|EG|EGY|Cairo|pound|EGP|Africa|eg|20|Egyptian|Misr|Égypte,Ägypten,Egipto,Египет,埃及
Israel|IL|ISR|Jerusalem|shekel|ILS|Asia|il|972|Israeli||Israël,Израиль,以色列
Ireland|IE|IRL|Dublin|euro|EUR|Europe|ie|353|Irish|Eire|Irlande,Irland,Irlanda,Ирландия,爱尔兰
Portugal|PT|PRT|Lisbon/Lisboa|euro|EUR|Europe|pt|351|Portuguese||Португалия,葡萄牙
Argentina|AR|ARG|Buenos Aires|peso|ARS|South America|ar|54|Argentine|Argentinian|Argentinien,Аргентина,阿根廷
Chile|CL|CHL|Santiago|peso|CLP|South America|cl|56|Chilean||Chili,Чили,智利
Peru|PE|PER|Lima|sol|PEN|South America|pe|51|Peruvian|Perú|Pérou,Перу,秘鲁
Colombia|CO|COL|Bogotá/Bogota|peso|COP|South America|co|57|Colombian||Colombie,Kolumbien,Колумбия,哥伦比亚
Cuba|CU|CUB|Havana/La Habana|peso|CUP|North America|cu|53|Cuban||Kuba,Куба,古巴
Jamaica|JM|JAM|Kingston|dollar|JMD|North America|jm||Jamaican||Jamaïque,Jamaika,Ямайка,牙买加
Kenya|KE|KEN|Nairobi|shilling|KES|Africa|ke|254|Kenyan||Kenia,Кения,肯尼亚
Nigeria|NG|NGA|Abuja|naira|NGN|Africa|ng|234|Nigerian||Nigéria,Нигерия,尼日利亚
Ghana|GH|GHA|Accra|cedi|GHS|Africa|gh|233|Ghanaian||Гана,加纳
Vietnam|VN|VNM|Hanoi|dong|VND|Asia|vn|84|Vietnamese|Viet Nam|Viêt Nam,Вьетнам,越南
Thailand|TH|THA|Bangkok|baht|THB|Asia|th|66|Thai|Siam|Thaïlande,Tailandia,Таиланд,泰国
Korea|KR|KOR|Seoul|won|KRW|Asia|kr|82|Korean|South Korea|Corée,Corea,Корея,韩国
Pakistan|PK|PAK|Islamabad|rupee|PKR|Asia|pk|92|Pakistani||Pakistán,Пакистан,巴基斯坦
Iran|IR|IRN|Tehran|rial|IRR|Asia|ir|98|Iranian|Persia|Irán,Иран,伊朗
Ukraine|UA|UKR|Kyiv/Kiev|hryvnia|UAH|Europe|ua|380|Ukrainian||Ucrania,Украина,乌克兰
Switzerland|CH|CHE|Bern/Berne|franc|CHF|Europe|ch|41|Swiss|Helvetia|Suisse,Schweiz,Suiza,Швейцария,瑞士
Austria|AT|AUT|Vienna/Wien|euro|EUR|Europe|at|43|Austrian|Österreich|Autriche,Австрия,奥地利
Belgium|BE|BEL|Brussels|euro|EUR|Europe|be|32|Belgian||Belgique,Belgien,Bélgica,Бельгия,比利时
Netherlands|NL|NLD|Amsterdam|euro|EUR|Europe|nl|31|Dutch|Holland|Pays-Bas,Niederlande,Países Bajos,Нидерланды,荷兰
Tunisia|TN|TUN|Tunis|dinar|TND|Africa|tn|216|Tunisian||Tunisie,Tunesien,Túnez,Тунис,突尼斯
Morocco|MA|MAR|Rabat|dirham|MAD|Africa|ma|212|Moroccan||Maroc,Marokko,Marruecos,Марокко,摩洛哥
Indonesia|ID|IDN|Jakarta|rupiah|IDR|Asia|id|62|Indonesian||Indonésie,Indonesien,Индонезия,印度尼西亚
Philippines|PH|PHL|Manila|peso|PHP|Asia|ph|63|Filipino|Philippine|Philippinen,Filipinas,Филиппины,菲律宾
Nepal|NP|NPL|Kathmandu|rupee|NPR|Asia|np|977|Nepali|Nepalese|Népal,Непал,尼泊尔
Hungary|HU|HUN|Budapest|forint|HUF|Europe|hu|36|Hungarian|Magyar|Hongrie,Ungarn,Hungría,Венгрия,匈牙利
Iceland|IS|ISL|Reykjavik/Reykjavík|krona/króna|ISK|Europe|is|354|Icelandic|Ísland|Islande,Island,Islandia,Исландия,冰岛
Venezuela|VE|VEN|Caracas|bolivar/bolívar|VES|South America|ve|58|Venezuelan||Венесуэла,委内瑞拉
Lebanon|LB|LBN|Beirut|pound/lira|LBP|Asia|lb|961|Lebanese||Liban,Libanon,Líbano,Ливан,黎巴嫩
Bangladesh|BD|BGD|Dhaka|taka|BDT|Asia|bd|880|Bangladeshi||Bangladesch,Бангладеш,孟加拉国
"""

QUESTIONS = {
    "country": "Which country's flag is this? Answer with the country name only.",
    "iso3": "What is the three-letter ISO 3166 code of the country whose flag is shown? Answer with the code only.",
    "capital": "What is the capital city of the country whose flag is shown? Answer with the city name only.",
    "currency": "What is the official currency of the country whose flag is shown? Answer with the currency name only.",
    "continent": "On which continent is the country whose flag is shown? Answer with the continent name only.",
    "domain": "What is the internet country-code top-level domain of the country whose flag is shown? "
              "Answer with the domain only.",
    "calling": "What is the international dialling code of the country whose flag is shown? Answer with the number only.",
}


def countries() -> list[dict]:
    rows = [ln.split("|") for ln in _COUNTRIES.strip().splitlines()]
    out = []
    for name, iso2, iso3, cap, cur, code, cont, tld, call, dem, ali, tr in rows:
        out.append(dict(name=name, iso2=iso2, iso3=iso3, capital=cap.split("/"), currency=cur.split("/"), cur_code=code,
                        continent=cont.split("/"), tld=tld, calling=call, demonym=dem,
                        aliases=[a for a in ali.split(",") if a], translations=[t for t in tr.split(",") if t]))
    by_cur: dict[str, set] = {}
    for c in out:
        for n in c["currency"]:
            by_cur.setdefault(n, set()).add(c["cur_code"])
    for c in out:   # a bare currency name counts only if every country using that name has the same currency
        bare = [n for n in c["currency"] if len(by_cur[n]) == 1]
        c["answers"] = {
            "country": [c["name"], *c["aliases"]],
            "iso3": [c["iso3"]],
            "capital": c["capital"],
            "currency": [c["cur_code"], *bare, *(f"{c['demonym']} {n}" for n in c["currency"])],
            "continent": c["continent"],
            "domain": [c["tld"]],
            "calling": [c["calling"]] if c["calling"] else [],
        }
    return out


def _norm_words(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[a-z0-9]+", s))


def matches(answer: str, accepted: Sequence[str]) -> bool:
    """True if the answer contains one of the accepted forms as whole words (accents, case and punctuation ignored)."""
    a = " " + _norm_words(answer) + " "
    return any(f" {_norm_words(x)} " in a for x in accepted if _norm_words(x))


def flag_image(iso2: str, cache: str = "flags"):
    """Flag image: Noto's region-flags PNG (falls back to flagcdn.com). Transparency is flattened onto white."""
    from PIL import Image
    p = Path(cache) / f"{iso2}.png"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urls = [f"https://raw.githubusercontent.com/googlefonts/noto-emoji/main/third_party/region-flags/png/{iso2}.png",
                f"https://flagcdn.com/w640/{iso2.lower()}.png"]
        for u in urls:
            try:
                with urllib.request.urlopen(u, timeout=30) as r:
                    p.write_bytes(r.read())
                break
            except Exception:
                continue
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert("RGB")


# ============================================================================================ plotting helpers
def use_cjk_font() -> str | None:
    """Make matplotlib able to draw Chinese/Japanese/Korean tokens, if a Noto CJK font is installed
    (Colab: apt-get install fonts-noto-cjk). Returns the font name or None."""
    import glob
    import matplotlib as mpl
    from matplotlib import font_manager as fm
    for f in glob.glob("/usr/share/fonts/**/NotoSansCJK*", recursive=True):
        fm.fontManager.addfont(f)
    names = {f.name for f in fm.fontManager.ttflist}
    for n in ("Noto Sans CJK JP", "Noto Sans CJK SC", "Noto Sans CJK KR", "Noto Sans CJK TC"):
        if n in names:
            mpl.rcParams["font.sans-serif"] = [n, *mpl.rcParams["font.sans-serif"]]
            return n
    return None


def set_style() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.labelsize": 9.5, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
        "legend.fontsize": 8.5, "lines.linewidth": 2.0, "font.size": 9.5, "axes.prop_cycle": mpl.cycler(color=PAL),
    })


def _cmap(colors, name):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


def _ci(x: np.ndarray, stat=np.median, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Statistic with a 95 % bootstrap interval."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bs = stat(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _shade_ws(ax, ws, offset: int = 0) -> None:
    if ws:
        ax.axvspan(ws[0] + offset - 0.5, ws[1] + offset + 0.5, color=SHADE, zorder=0, lw=0)
        ax.text(ws[0] + offset - 0.3, 1.0, "workspace", transform=ax.get_xaxis_transform(), va="top", ha="left",
                color=INK2, fontsize=8)


def _bars(ax, groups: Sequence[str], series: dict[str, Sequence[float]], ylabel: str = "", pct: bool = True,
          labels: bool = True) -> None:
    """Grouped bars with thin gaps and direct value labels on top of each bar."""
    k = len(series)
    width = 0.8 / k
    x = np.arange(len(groups))
    for i, (name, vals) in enumerate(series.items()):
        v = np.asarray(vals, dtype=float) * (100 if pct else 1)
        b = ax.bar(x + (i - (k - 1) / 2) * width, v, width * 0.92, label=name, color=PAL[i % len(PAL)], lw=0)
        if labels and k * len(groups) <= 24:
            ax.bar_label(b, fmt="%.0f", fontsize=7.5, color=INK2, padding=1)
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    if pct:
        ax.set_ylim(0, 108)
    ax.grid(axis="x", visible=False)
    if k > 1:
        ax.legend(ncol=min(k, 4), loc="upper left", bbox_to_anchor=(0, 1.14))


# ============================================================================================ experiments
# Each exp_* returns a pandas DataFrame (tidy rows); each plot_* draws one figure from it and returns the figure.

def _ans_ids(vlm: VLM, word: str) -> set[int]:
    return vlm.single_ids(_variants(word))


@torch.no_grad()
def exp_evidence(R: MC, cases: Sequence[dict], size: int | None = None) -> "pd.DataFrame":
    """Section 3.1 / Fig. 7: is the answer readable at the pre-answer position, with image and/or text evidence?
    Choice: 'image' = the real photo (otherwise a grey image of the same size); 'text' = an A-OKVQA rationale given as a
    hint before the question. The rationale often names the answer, so 'text' is an easy case."""
    import pandas as pd
    vlm, rows = R.vlm, []
    for i, c in enumerate(cases):
        ids = _ans_ids(vlm, c["answer"])
        if not ids:
            continue
        for cond, (use_img, use_txt) in {"neither": (0, 0), "image": (1, 0), "text": (0, 1), "both": (1, 1)}.items():
            q = (f"Hint: {c['rationale']}\n" if use_txt else "") + f"{c['question']} Answer with one word."
            enc = vlm.encode(q, c["image"] if use_img else vlm.grey(size), size=size)
            H = vlm.run(enc, vlm.dec_stages)
            for s in vlm.dec_stages:
                rk = int(R.rank(R.logits(s, H[s][enc.last]), ids))
                rows.append(dict(case=i, answer=c["answer"], cond=cond, layer=int(s[1:]), rank=rk))
    return pd.DataFrame(rows)


def plot_evidence(df, layer: int, ws=None):
    import matplotlib.pyplot as plt
    conds = ["neither", "image", "text", "both"]
    d = df[df.layer == layer]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1, 1.3]))
    _bars(axs[0], conds, {f"top-{k}": [(d[d.cond == c]["rank"] <= k).mean() for c in conds] for k in (1, 5, 10)},
          ylabel="% of cases")
    axs[0].set_title(f"Answer readable at the pre-answer position (layer D{layer})", loc="left", pad=22)
    ax = axs[1]
    _shade_ws(ax, ws)
    for i, c in enumerate(conds):
        g = df[df.cond == c].groupby("layer")["rank"].apply(lambda r: (r <= 10).mean() * 100)
        ax.plot(g.index, g.values, color=PAL[i], label=c)
        ax.annotate(c, (g.index[-1], g.values[-1]), xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=8, va="center")
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("top-10 (% of cases)")
    ax.set_ylim(0, 105)
    ax.set_title("Top-10 readability by layer", loc="left")
    fig.tight_layout()
    return fig


@torch.no_grad()
def exp_objects(R: MC, items: Sequence[tuple], size: int | None = None, per_token_stage: str | None = None) -> "pd.DataFrame":
    """Section 3.3 / Fig. 9 and Table S1: how readable is an object's name from the whole-image state at every stage
    (encoder -> connector -> decoder)? Mean image state, with and without reference centring; at `per_token_stage`
    also the per-token maximum (Table S1). Needs R.mu from R.reference_means(...)."""
    import pandas as pd
    vlm, rows = R.vlm, []
    stages = list(vlm.stage_modules)
    for i, (img, cat) in enumerate(items):
        ids = object_ids(vlm, cat)
        if not ids:
            continue
        enc = vlm.encode("Describe this image.", img, size=size)
        H = vlm.run(enc, stages)
        for j, s in enumerate(stages):
            h = image_mean(vlm, enc, s, H[s])
            for centred in (False, True):
                mu = R.mu.get(s) if centred else None
                if centred and mu is None:
                    continue
                rows.append(dict(img=i, concept=cat, stage=s, idx=j, centred=centred, readout="mean",
                                 rank=int(R.rank(R.logits(s, h, mu), ids))))
            if s == per_token_stage:
                Ht = H[s][enc.img.to(H[s].device)]
                for centred in (False, True):
                    mu = R.mu.get(s) if centred else None
                    lg = torch.stack([R.logits(s, Ht[a: a + 64], mu).max(0).values for a in range(0, len(Ht), 64)]).max(0).values
                    rows.append(dict(img=i, concept=cat, stage=s, idx=j, centred=centred, readout="per-token max",
                                     rank=int(R.rank(lg, ids))))
    return pd.DataFrame(rows)


def plot_objects(df, stages: Sequence[str], ws=None):
    import matplotlib.pyplot as plt
    d = df[(df.readout == "mean")]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    n_enc = sum(s.startswith("E") for s in stages)
    n_con = sum(s.startswith("C") for s in stages)
    for ax, (what, stat, ylab) in zip(axs, [("median rank", np.median, "median target rank (log)"),
                                           ("pass@10", lambda x, axis=None: np.mean(x <= 10, axis=axis) * 100, "Pass@10 (%)")]):
        _shade_ws(ax, ws, offset=n_enc + n_con)
        for k, centred in enumerate((False, True)):
            g = d[d.centred == centred]
            if g.empty:
                continue
            xs, m, lo, hi = [], [], [], []
            for j in sorted(g.idx.unique()):
                r = g[g.idx == j]["rank"].values
                a, b, c = _ci(r, stat)
                xs.append(j); m.append(a); lo.append(b); hi.append(c)
            col = PAL[k]
            ax.fill_between(xs, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(xs, m, color=col, label="centred" if centred else "uncentred")
        for b in (n_enc, n_enc + n_con):
            ax.axvline(b - 0.5, color="#bbbbbb", lw=1, ls="--")
        ax.set_xticks([n_enc / 2, n_enc + n_con / 2, n_enc + n_con + (len(stages) - n_enc - n_con) / 2],
                      ["vision encoder", "conn.", "language decoder"])
        ax.set_ylabel(ylab)
        if what == "median rank":
            ax.set_yscale("log")
            ax.invert_yaxis()
        ax.set_title(f"Object name from the whole-image state: {what}", loc="left")
        ax.legend(loc="lower right" if what != "median rank" else "lower right")
    fig.tight_layout()
    return fig


def table_s1(df):
    """Pass@10 (%) at the per-token stage: mean image state vs per-token max, uncentred vs centred."""
    d = df[df.stage == df[df.readout == "per-token max"].stage.iloc[0]]
    t = d.groupby(["readout", "centred"])["rank"].apply(lambda r: round((r <= 10).mean() * 100, 1)).unstack()
    t.columns = ["uncentred" if not c else "centred" for c in t.columns]
    return t


@torch.no_grad()
def plot_spatial(R: MC, image, categories: Sequence[str], stages: Sequence[str], size: int | None = None,
                 max_rank: int = 10000):
    """Example 4: V-Lens readout per patch. Each patch shows the candidate object whose name scores highest; white
    when that name is not within the top `max_rank` tokens. Centred on R.mu."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    vlm = R.vlm
    enc = vlm.encode("Describe this image.", image, size=size)
    H = vlm.run(enc, list(stages))
    cats = list(categories)[:3]
    idsets = [object_ids(vlm, c) for c in cats]
    fig, axs = plt.subplots(1, len(stages) + 1, figsize=(3.4 * (len(stages) + 1), 3.6))
    axs[0].imshow(vlm.prep(image, size))
    axs[0].set_title("image", loc="left")
    axs[0].axis("off")
    for ax, s in zip(axs[1:], stages):
        h = H[s]
        win, ok = [], []
        for a in range(0, len(h), 64):
            lg = R.logits(s, h[a: a + 64], R.mu.get(s))
            sc = torch.stack([lg[:, sorted(i)].max(1).values for i in idsets], 1)
            best, w = sc.max(1)
            rank = (lg > best[:, None]).sum(1) + 1
            win.append(w.cpu()); ok.append((rank <= max_rank).cpu())
        win, ok = torch.cat(win), torch.cat(ok)
        n = len(win)
        rows, cols, order = vlm.patch_grid(enc)
        if order is None:
            rows = cols = int(math.isqrt(n))
            order = torch.arange(rows * cols)
        grid = torch.full((rows * cols,), len(cats), dtype=torch.long)
        val = torch.where(ok, win, torch.full_like(win, len(cats)))
        grid[order[:n]] = val[: len(order)]
        ax.imshow(grid.view(rows, cols).numpy(), cmap=ListedColormap(PAL[: len(cats)] + ["#ffffff"]),
                  vmin=-0.5, vmax=len(cats) + 0.5, interpolation="nearest")
        ax.set_title(f"V-Lens {s}", loc="left")
        ax.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=PAL[i], label=c) for i, c in enumerate(cats)] +
               [Patch(facecolor="#ffffff", edgecolor="#bbbbbb", label=f"winner outside top {max_rank:,}")],
               loc="lower center", ncol=len(cats) + 1)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


@torch.no_grad()
def exp_selective(R: MC, triplets: Sequence[tuple], size: int | None = None) -> "pd.DataFrame":
    """Section 4.1 / Fig. 10: selective access. For an image with three objects (left, middle, right), ask for each
    object by position; a query succeeds at a layer when the requested name scores above the other two in the L-Lens
    readout at the pre-answer position. Same questions on a grey image as the control.
    Choice: objects are named by image third; scores are the best over each object's single-token forms."""
    import pandas as pd
    vlm, rows = R.vlm, []
    for i, (img, objs) in enumerate(triplets):
        idsets = [object_ids(vlm, c) for c, _ in objs]
        if not all(idsets):
            continue
        for cond, im in (("image", img), ("blank", vlm.grey(size))):
            ok = torch.ones(vlm.n_layers, dtype=torch.bool)
            for k, (cat, region) in enumerate(objs):
                enc = vlm.encode(f"What is the main object in the {region} part of the image? Answer with one word.",
                                 im, size=size)
                H = vlm.run(enc, vlm.dec_stages)
                for li, s in enumerate(vlm.dec_stages):
                    lg = R.logits(s, H[s][enc.last])
                    sc = [lg[sorted(ids)].max() for ids in idsets]
                    ok[li] &= bool(sc[k] > max(x for j, x in enumerate(sc) if j != k))
            for li in range(vlm.n_layers):
                rows.append(dict(img=i, cond=cond, layer=li, success=bool(ok[li])))
    return pd.DataFrame(rows)


def plot_selective(df, ws=None):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for k, cond in enumerate(("image", "blank")):
        g = df[df.cond == cond]
        xs = sorted(g.layer.unique())
        st = [_ci(g[g.layer == l].success.values.astype(float), np.mean) for l in xs]
        m, lo, hi = (np.array([s[i] for s in st]) * 100 for i in range(3))
        axs[0].fill_between(xs, lo, hi, color=PAL[k], alpha=0.18, lw=0)
        axs[0].plot(xs, m, color=PAL[k], label="original image" if cond == "image" else "grey image")
    _shade_ws(axs[0], ws)
    axs[0].set_ylabel("selective sensitivity (%)")
    axs[0].set_xlabel("decoder layer")
    axs[0].set_ylim(0, 105)
    axs[0].legend(loc="upper left")
    axs[0].set_title("All three queries pick the requested object", loc="left")
    p = df.pivot_table(index="layer", columns="cond", values="success", aggfunc="mean") * 100
    diff = p["image"] - p["blank"]
    _shade_ws(axs[1], ws)
    axs[1].plot(diff.index, diff.values, color=PAL[2])
    axs[1].axhline(0, color="#bbbbbb", lw=1)
    axs[1].set_ylabel("image minus grey (pp)")
    axs[1].set_xlabel("decoder layer")
    axs[1].set_title("Gain from the image", loc="left")
    fig.tight_layout()
    return fig


@torch.no_grad()
def plot_generation_access(R: MC, image, categories: Sequence[str], prompt: str = "List the objects you see in this image.",
                           max_new_tokens: int = 24, size: int | None = None):
    """Section 4.2 / Example 8: while the model writes its answer, how readable is each object's name at every layer?
    Heatmap per object: generation step (x) by decoder layer (y); dark = high rank."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    vlm = R.vlm
    full = vlm.encode(prompt, image, size=size)
    text, _ = vlm.generate(full, max_new_tokens=max_new_tokens)
    gen_ids = [t for t in vlm.last_ids if t not in vlm.special] or vlm.last_ids
    inputs = dict(full.inputs)
    extra = torch.tensor([gen_ids], device=vlm.device)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], extra], 1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    for k in ("token_type_ids", "mm_token_type_ids"):
        if k in inputs:
            inputs[k] = torch.cat([inputs[k], torch.zeros_like(extra)], 1)
    seq = Enc(inputs, inputs["input_ids"][0].tolist(), full.img, full.text)
    H = vlm.run(seq, vlm.dec_stages)
    pos = list(range(full.last, seq.T - 1))                  # the state that predicts each generated token
    labels = [vlm.dec(t) for t in gen_ids][: len(pos)]
    cats = [c for c in categories if object_ids(vlm, c)][:4]
    fig, axs = plt.subplots(len(cats), 1, figsize=(min(14, 2 + 0.42 * len(pos)), 2.3 * len(cats)), squeeze=False)
    for ax, c in zip(axs[:, 0], cats):
        ids = object_ids(vlm, c)
        M = np.zeros((vlm.n_layers, len(pos)))
        for li, s in enumerate(vlm.dec_stages):
            M[li] = R.rank(R.logits(s, H[s][pos]), ids).cpu().numpy()
        im = ax.imshow(M, aspect="auto", origin="lower", cmap=_cmap(SEQ[::-1], "rank"), norm=LogNorm(1, 1e4))
        ax.set_yticks([0, vlm.n_layers - 1], ["D0", f"D{vlm.n_layers - 1}"])
        ax.set_xticks(range(len(labels)), [repr(l)[1:-1] for l in labels], rotation=90, fontsize=7.5)
        ax.grid(False)
        ax.set_title(f"rank of '{OBJ_NAMES[c][0]}' while generating", loc="left")
        fig.colorbar(im, ax=ax, label="rank (log)", pad=0.01)
    fig.tight_layout()
    print("model wrote:", text)
    return fig


# ------------------------------------------------------------------ flags: clean runs, concept sets, interventions
class Flags:
    """Flag-image suite for Sections 3.2 and 5: clean answers, pre-answer states and concept sets per question type."""

    def __init__(self, R: MC, qtypes: Sequence[str] = ("country", "capital"), n: int | None = None,
                 size: int | None = None, cache: str = "flags", log: Callable = print):
        self.R, self.vlm, self.size, self.log = R, R.vlm, size or 384, log
        cs = [c for c in countries() if word_forms(self.vlm, c["name"])["F0"]]
        self.countries = cs[:n] if n else cs
        self.images = {c["name"]: flag_image(c["iso2"], cache) for c in self.countries}
        self.qtypes = list(qtypes)
        self.answer: dict = {}     # (qtype, name) -> generated answer
        self.ok: dict = {}         # (qtype, name) -> correct?
        self.state: dict = {}      # (qtype, name) -> [n_layers, d] pre-answer states (fp16, cpu)
        self.sets: dict = {}       # (key, name) -> {layer: [token ids]} greedy, key = (qtype, excluded?)
        self.forms = {c["name"]: word_forms(self.vlm, c["name"], c["aliases"] + [c["demonym"], c["demonym"] + "s"],
                                            c["translations"], inflect=False) for c in self.countries}
        self._aids: dict = {}
        self.cap_forms = {c["name"]: word_forms(self.vlm, c["capital"][0], c["capital"][1:], inflect=False)
                          for c in self.countries}

    def enc(self, qtype: str, name: str | None):
        im = self.images[name] if name else self.vlm.grey(self.size)
        return self.vlm.encode(QUESTIONS[qtype], im, size=self.size)

    def answers(self, qtype: str, name: str) -> list[str]:
        return next(c for c in self.countries if c["name"] == name)["answers"][qtype]

    def answer_ids(self, qtype: str, names: Iterable[str] | None = None) -> set[int]:
        out = set()
        for n in names or [c["name"] for c in self.countries]:
            if (qtype, n) not in self._aids:
                v = [x for a in self.answers(qtype, n) for x in _variants(a)]
                self._aids[qtype, n] = self.vlm.single_ids(v) | self.vlm.first_subtokens(v)
            out |= self._aids[qtype, n]
        return out

    @torch.no_grad()
    def clean(self) -> "pd.DataFrame":
        """Generate every clean answer and keep the pre-answer state at every decoder layer."""
        import pandas as pd
        rows = []
        for q in self.qtypes:
            for c in self.countries:
                n = c["name"]
                enc = self.enc(q, n)
                H = self.vlm.run(enc, self.vlm.dec_stages)
                self.state[q, n] = torch.stack([H[s][enc.last] for s in self.vlm.dec_stages]).to("cpu", torch.float16)
                a, _ = self.vlm.generate(enc)
                acc = self.answers(q, n)
                self.answer[q, n], self.ok[q, n] = a, bool(acc) and matches(a, acc)
                rows.append(dict(qtype=q, country=n, answer=a, correct=self.ok[q, n]))
        df = pd.DataFrame(rows)
        self.log(df.groupby("qtype").correct.mean().rename("clean accuracy").to_string())
        return df

    def delta(self, qtype: str, layer: int) -> torch.Tensor:
        """Delta z (Eqs. 18-19): each country's state minus the mean of the other countries' states."""
        X = torch.stack([self.state[qtype, c["name"]][layer] for c in self.countries]).float()
        n = len(X)
        return X - (X.sum(0, keepdim=True) - X) / (n - 1)

    @torch.no_grad()
    def compute_sets(self, k: int = 35, keys: Sequence[tuple[str, bool]] | None = None, layers: Sequence[int] | None = None) -> None:
        """Greedy J@k sets for every country at every decoder layer. key = (qtype, exclude_answers): with
        exclude_answers the answer tokens of that question are banned (the paper's one-hop rule), so what is left
        are the country's components."""
        keys = keys or [(q, q != "country") for q in self.qtypes]
        layers = list(layers if layers is not None else range(self.vlm.n_layers))
        names = [c["name"] for c in self.countries]
        t0 = time.time()
        for li in layers:
            s = self.vlm.dec_stages[li]
            for key in keys:
                q, ex = key
                sets = self.R.greedy(s, self.delta(q, li), k, exclude=self.answer_ids(q) if ex else None, refit="ls")
                for n, ids in zip(names, sets):
                    self.sets.setdefault((key, n), {})[li] = ids
        self.R._phi = None
        self.log(f"greedy sets for {len(layers)} layers x {len(keys)} keys in {(time.time() - t0) / 60:.1f} min")

    def concept(self, spec: str, key: tuple[str, bool], name: str, layer: int, capital: bool = False) -> set[int]:
        """Token set for a spec 'F0', 'F≤2', 'J@25' ... (capital=True: word forms of the capital instead)."""
        if spec.startswith("J@"):
            return set(self.sets[key, name][layer][: int(spec[2:])])
        return (self.cap_forms if capital else self.forms)[name][spec]


@torch.no_grad()
def exp_concept_sets(R: MC, fl: Flags, cases: Sequence[dict] | None = None, layer: str | None = None,
                     ks: Sequence[int] = (15, 25, 35)) -> "pd.DataFrame":
    """Section 3.2 / Fig. 8: word-form sets vs greedy sets. Coverage@10 = share of the top-10 tokens of the centred
    readout (Delta z) that belong to the set; Recon = ReconCov of Delta z by the set (Eq. 35, exact NNLS).
    (A) flags, country question; (B) A-OKVQA one-word answers (inflections stand in for aliases).
    Also returns, per concept, the greedy tokens with their NNLS weights (attrs['greedy'])."""
    import pandas as pd
    vlm = R.vlm
    layer = layer or vlm.D(32 / 35)
    li = int(layer[1:])
    rows, examples = [], {}
    specs = ["F0", "F≤1", "F≤2", "F≤3"] + [f"J@{k}" for k in ks]

    def run(panel, names, DZ, forms):
        sets = R.greedy(layer, DZ, max(ks), refit="nnls")
        for n, dz, gs, F in zip(names, DZ, sets, forms):
            top = set(R.logits(layer, dz).topk(10).indices.tolist())
            for sp in specs:
                S = set(gs[: int(sp[2:])]) if sp.startswith("J@") else F[sp]
                rows.append(dict(panel=panel, concept=n, set=sp, size=len(S), coverage=len(top & S) / 10,
                                 recon=R.recon(layer, dz, S)))
            Bm = R.dirs(layer, gs[:25]).T
            beta = _nnls(Bm, dz.float().to(Bm.device)).tolist()
            lg = R.logits(layer, dz)
            examples[panel, n] = [(vlm.dec(t), round(b, 3), int(R.rank(lg, [t]))) for t, b in zip(sorted(gs[:25]), beta)]

    names = [c["name"] for c in fl.countries]
    run("flags", names, fl.delta("country", li), [fl.forms[n] for n in names])
    if cases:
        enc_h = []
        keep = [c for c in cases if _ans_ids(vlm, c["answer"])]
        for c in keep:
            enc = vlm.encode(f"{c['question']} Answer with one word.", c["image"])
            enc_h.append(vlm.run(enc, [layer])[layer][enc.last])
        X = torch.stack(enc_h)
        DZ = X - (X.sum(0, keepdim=True) - X) / (len(X) - 1)
        run("A-OKVQA", [c["answer"] for c in keep], DZ, [word_forms(vlm, c["answer"]) for c in keep])
    df = pd.DataFrame(rows)
    df.attrs["greedy"] = examples
    return df


def plot_concept_sets(df):
    import matplotlib.pyplot as plt
    panels = list(dict.fromkeys(df.panel))
    specs = list(dict.fromkeys(df.set))
    fig, axs = plt.subplots(len(panels), 2, figsize=(12, 3.3 * len(panels)), squeeze=False)
    for r, p in enumerate(panels):
        d = df[df.panel == p].groupby("set", sort=False)[["coverage", "recon"]].mean().reindex(specs)
        for c, (col, title) in enumerate((("coverage", "Coverage@10"), ("recon", "Reconstruction (ReconCov)"))):
            ax = axs[r, c]
            b = ax.bar(range(len(specs)), d[col] * 100, color=[PAL[0]] * 4 + [PAL[1]] * (len(specs) - 4), width=0.7)
            ax.bar_label(b, fmt="%.0f", fontsize=7.5, color=INK2, padding=1)
            ax.set_xticks(range(len(specs)), specs)
            ax.set_ylim(0, 105)
            ax.set_ylabel("%")
            ax.grid(axis="x", visible=False)
            ax.set_title(f"({p}) {title}  -  word forms (blue), greedy J@k (orange)", loc="left")
    fig.tight_layout()
    return fig


@torch.no_grad()
def _intervene(fl: Flags, q: str, src: str, tgt: str | None, op: str, spec: str | None, key, capital: bool = False,
               src_grey: bool = False, ht_cache: dict | None = None) -> tuple[str, torch.Tensor]:
    """Run the source prompt with edits at every decoder layer (positions from the image onward) and generate.
    tgt=None means the grey image is the target run; src_grey=True means the grey image is the source."""
    vlm, R = fl.vlm, fl.R
    enc_s = fl.enc(q, None if src_grey else src)
    pos = slice(enc_s.edit_from, enc_s.T)
    tkey = (q, tgt)
    Ht = None
    if op in ("SubRep", "FullRep"):
        if ht_cache is not None and tkey in ht_cache:
            Ht = ht_cache[tkey]
        else:
            Ht = vlm.run(fl.enc(q, tgt), vlm.dec_stages)
            if ht_cache is not None:
                ht_cache.clear()
                ht_cache[tkey] = Ht
    edits = {}
    concept_of = src if not src_grey else tgt          # the country whose components are swapped in/out
    for li, s in enumerate(vlm.dec_stages):
        if op == "FullRep":
            edits[s] = R.op_fullrep(Ht[s], pos, enc_s.T)
            continue
        S = fl.concept(spec, key, concept_of, li, capital)
        if op == "SubRep":
            if tgt is not None and not src_grey:
                S = S | fl.concept(spec, key, tgt, li, capital)
            if S:
                edits[s] = R.op_subrep(s, S, Ht[s], pos, enc_s.T)
        elif op == "PairSwap":
            a, b = sorted(fl.forms[src]["F0"])[0], sorted(fl.forms[tgt]["F0"])[0]
            edits[s] = R.op_pairswap(s, a, b, pos, enc_s.T)
        elif op == "AbIn":
            St = fl.concept(spec, key, tgt, li, capital)
            if S and St:
                h0 = fl.state[q, src][li].to(vlm.device)
                edits[s] = R.op_abin(s, S, St, h0, pos, enc_s.T)
    return vlm.generate(enc_s, edits=edits)


def _pairs(fl: Flags, q: str, n_pairs: int, seed: int = 0) -> list[tuple[str, str]]:
    """Source -> target pairs among countries answered correctly, whose accepted answers differ for this question."""
    ok = [c["name"] for c in fl.countries if fl.ok.get((q, c["name"])) and fl.ok.get(("country", c["name"]), True)]
    rng = random.Random(seed)
    rng.shuffle(ok)
    pairs = []
    for i, s in enumerate(ok):
        for t in ok[i + 1:] + ok[:i]:
            if not set(map(_norm_words, fl.answers(q, s))) & set(map(_norm_words, fl.answers(q, t))):
                pairs.append((s, t))
                break
        if len(pairs) >= n_pairs:
            break
    return pairs


def exp_interventions(fl: Flags, n_pairs: int = 20, specs: Sequence[str] = ("F0", "F≤1", "F≤2", "F≤3", "J@5", "J@15", "J@25", "J@35"),
                      ops: Sequence[str] = ("SubRep", "AbIn"), qtypes: Sequence[str] = ("country", "capital"),
                      log: Callable = print) -> "pd.DataFrame":
    """Section 5.1 / Fig. 12: redirect a flag's identity from source to target. Direct = the country question; one-hop
    = the capital question. Target-answer rate per concept set and operator; PairSwap (name tokens) and FullRep as
    references. Also final-layer ranks of the target's and source's answers at the first answer step."""
    import pandas as pd
    rows = []
    for q in qtypes:
        key = (q, q != "country")
        pairs = _pairs(fl, q, n_pairs)
        log(f"{q}: {len(pairs)} pairs")
        cache: dict = {}
        configs = [("PairSwap", "F0"), ("FullRep", "-")] + [(op, sp) for sp in specs for op in ops]
        for s, t in pairs:
            ids_t, ids_s = fl.answer_ids(q, [t]), fl.answer_ids(q, [s])
            for op, sp in configs:
                a, lg = _intervene(fl, q, s, t, op, None if sp == "-" else sp, key, ht_cache=cache)
                rows.append(dict(qtype=q, hop="direct" if q == "country" else "one-hop", op=op, set=sp, src=s, tgt=t,
                                 answer=a, hit=matches(a, fl.answers(q, t)), kept=matches(a, fl.answers(q, s)),
                                 rank_t=int(MC.rank(lg, ids_t)), rank_s=int(MC.rank(lg, ids_s))))
    return pd.DataFrame(rows)


def plot_interventions(df):
    import matplotlib.pyplot as plt
    hops = list(dict.fromkeys(df.hop))
    fig, axs = plt.subplots(1, len(hops), figsize=(7 * len(hops), 3.8), squeeze=False)
    specs = [s for s in dict.fromkeys(df.set) if s not in ("-",)]
    for ax, h in zip(axs[0], hops):
        d = df[df.hop == h]
        ops = [o for o in dict.fromkeys(d.op) if o not in ("PairSwap", "FullRep")]
        series = {o: [d[(d.op == o) & (d.set == sp)].hit.mean() if ((d.op == o) & (d.set == sp)).any() else np.nan
                      for sp in specs] for o in ops}
        _bars(ax, specs, series, ylabel="target-answer rate (%)", labels=False)
        for y, (o, ls) in zip((d[d.op == "PairSwap"].hit.mean(), d[d.op == "FullRep"].hit.mean()),
                              (("PairSwap on F0", ":"), ("FullRep", "--"))):
            ax.axhline(y * 100, color=INK2, lw=1.2, ls=ls)
            ax.text(len(specs) - 0.5, y * 100 + 1.5, f"{o} {y * 100:.0f}%", ha="right", fontsize=8, color=INK2)
        ax.set_title(f"{h}: {'country' if h == 'direct' else 'capital'} question", loc="left", pad=22)
    fig.tight_layout()
    return fig


def exp_nsr(fl: Flags, specs: Sequence[str] = ("F0", "F≤1", "F≤2", "F≤3", "J@15", "J@25", "J@35"), n: int | None = None,
            log: Callable = print) -> "pd.DataFrame":
    """Section 5.2 / Fig. 13: necessity and sufficiency (Eqs. 29-31) on the capital question. Eligible: correct with
    the flag, wrong with a grey image. N: putting the grey run's projection into the flag run breaks the answer.
    S: putting the flag run's projection into the grey run restores it. 'direct' = capital components (capital word
    forms; greedy without exclusion); 'one-hop' = country components (country word forms; greedy without capital
    tokens). Needs fl.compute_sets(keys=[('capital', False), ('capital', True)])."""
    import pandas as pd
    q = "capital"
    grey_ans, _ = fl.vlm.generate(fl.enc(q, None))
    elig = [c["name"] for c in fl.countries if fl.ok.get((q, c["name"])) and not matches(grey_ans, fl.answers(q, c["name"]))]
    elig = elig[:n] if n else elig
    log(f"grey image answer: {grey_ans!r}; {len(elig)} eligible countries")
    rows, c_grey, c_flag = [], {}, {}
    for hop, key, cap in (("direct", (q, False), True), ("one-hop", (q, True), False)):
        for name in elig:
            acc = fl.answers(q, name)
            for sp in specs:
                a_n, _ = _intervene(fl, q, name, None, "SubRep", sp, key, capital=cap, ht_cache=c_grey)   # flag <- grey
                a_s, _ = _intervene(fl, q, None, name, "SubRep", sp, key, capital=cap, src_grey=True,
                                    ht_cache=c_flag)                                                     # grey <- flag
                N, S = int(not matches(a_n, acc)), int(matches(a_s, acc))
                rows.append(dict(hop=hop, set=sp, country=name, N=N, S=S, NS=N * S, ans_N=a_n, ans_S=a_s))
    return pd.DataFrame(rows)


def plot_nsr(df):
    import matplotlib.pyplot as plt
    hops = list(dict.fromkeys(df.hop))
    specs = list(dict.fromkeys(df.set))
    fig, axs = plt.subplots(1, len(hops), figsize=(7 * len(hops), 3.8), squeeze=False)
    for ax, h in zip(axs[0], hops):
        d = df[df.hop == h].groupby("set", sort=False)[["N", "S", "NS"]].mean().reindex(specs)
        _bars(ax, specs, {"NR (necessary)": d.N, "SR (sufficient)": d.S, "NSR (both)": d.NS}, ylabel="% of eligible", labels=False)
        ax.set_title(f"{h}: {'capital' if h == 'direct' else 'country'} components, capital question", loc="left", pad=22)
    fig.tight_layout()
    return fig


def exp_cross_task(fl: Flags, n_pairs: int = 15, specs: Sequence[str] = ("F0", "F≤2", "J@25"),
                   log: Callable = print) -> "pd.DataFrame":
    """Section 5.3 / Fig. 14: one country representation, seven questions. SubRep with country components (greedy
    without that question's answer tokens) at every decoder layer; FullRep as the reference."""
    import pandas as pd
    rows = []
    for q in fl.qtypes:
        key = (q, q != "country")
        pairs = _pairs(fl, q, n_pairs)
        cache: dict = {}
        log(f"{q}: {len(pairs)} pairs")
        for s, t in pairs:
            for op, sp in [("SubRep", x) for x in specs] + [("FullRep", "-")]:
                a, _ = _intervene(fl, q, s, t, op, None if sp == "-" else sp, key, ht_cache=cache)
                rows.append(dict(qtype=q, op=op, set=sp if op == "SubRep" else "FullRep", src=s, tgt=t, answer=a,
                                 hit=matches(a, fl.answers(q, t))))
    return pd.DataFrame(rows)


def plot_cross_task(df):
    import matplotlib.pyplot as plt
    qs = list(dict.fromkeys(df.qtype))
    sets = list(dict.fromkeys(df.set))
    fig, ax = plt.subplots(figsize=(12, 3.8))
    _bars(ax, qs, {s: [df[(df.qtype == q) & (df.set == s)].hit.mean() for q in qs] for s in sets},
          ylabel="target-answer rate (%)", labels=False)
    ax.set_title("Redirecting the country changes every downstream answer (SubRep, all decoder layers)", loc="left", pad=22)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Section 6: geometry and agreement
@torch.no_grad()
def exp_agreement(R: MC, encs: Sequence[Enc], k: int = 8) -> "pd.DataFrame":
    """Fig. 17: Agreement@k - share of inputs whose final-layer top token is in the top k of the lens at each layer
    (MC-Lens vs plain logit lens), at the pre-answer position."""
    import pandas as pd
    vlm, rows = R.vlm, []
    for i, enc in enumerate(encs):
        H = vlm.run(enc, vlm.dec_stages)
        top1 = int(vlm.unembed(H[vlm.final_stage][enc.last]).argmax())
        for li, s in enumerate(vlm.dec_stages):
            h = H[s][enc.last]
            for lens, lg in (("MC-Lens", R.logits(s, h)), ("logit lens", R.logit_lens(h))):
                rows.append(dict(input=i, layer=li, lens=lens, agree=top1 in lg.topk(k).indices.tolist()))
    return pd.DataFrame(rows)


def estimate_workspace(agree, start: float = 0.2, end: float = 0.5) -> tuple[int, int]:
    """Heuristic workspace bounds (the paper set them by eye): from the first layer where MC-Lens Agreement@8 reaches
    `start`, to the last layer before the plain logit lens reaches `end` (the final output stage)."""
    m = agree[agree.lens == "MC-Lens"].groupby("layer").agree.mean()
    l = agree[agree.lens == "logit lens"].groupby("layer").agree.mean()
    a = int(m[m >= start].index.min()) if (m >= start).any() else int(len(m) // 2)
    late = l[(l >= end) & (l.index > a)]
    b = int(late.index.min()) - 1 if len(late) else int(len(l) - 2)
    return a, max(a, b)


def plot_agreement(df, ws=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.4))
    _shade_ws(ax, ws)
    for i, lens in enumerate(("MC-Lens", "logit lens")):
        g = df[df.lens == lens].groupby("layer").agree.mean() * 100
        ax.plot(g.index, g.values, color=PAL[i], label=lens)
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("Agreement@8 (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left")
    ax.set_title("Final answer already among the lens's top 8", loc="left")
    fig.tight_layout()
    return fig


@torch.no_grad()
def exp_geometry(R: MC, n_tokens: int = 2048, seed: int = 0) -> tuple["pd.DataFrame", np.ndarray]:
    """Fig. 16: direction dimension ratio@90 % (share of dimensions needed for 90 % of the energy of the centred unit
    vocabulary directions) per decoder layer, and linear CKA between layers' vocabulary-direction geometries."""
    import pandas as pd
    vlm = R.vlm
    g = torch.Generator().manual_seed(seed)
    letters = vlm.letters()
    tok = letters[torch.randperm(len(letters), generator=g)[:n_tokens].to(letters.device)].tolist()
    grams, rows = [], []
    for li, s in enumerate(vlm.dec_stages):
        X = R.dirs(s, tok)
        X = X - X.mean(0, keepdim=True)
        sv = torch.linalg.svdvals(X).pow(2)
        k90 = int((sv.cumsum(0) / sv.sum() < 0.9).sum()) + 1
        rows.append(dict(layer=li, ratio=k90 / X.shape[1]))
        K = X @ X.T
        grams.append(K / K.norm())
    n = len(grams)
    cka = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            cka[i, j] = cka[j, i] = float((grams[i] * grams[j]).sum())
    return pd.DataFrame(rows), cka


def plot_geometry(df, cka, ws=None):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
    _shade_ws(axs[0], ws)
    axs[0].plot(df.layer, df.ratio * 100, color=PAL[0])
    axs[0].set_xlabel("decoder layer")
    axs[0].set_ylabel("dimension ratio@90% (%)")
    axs[0].set_title("Dimensions used by vocabulary directions", loc="left")
    im = axs[1].imshow(cka, cmap=_cmap(SEQ, "seq"), vmin=0, vmax=1, origin="lower")
    axs[1].grid(False)
    axs[1].set_xlabel("decoder layer")
    axs[1].set_ylabel("decoder layer")
    axs[1].set_title("CKA between layers", loc="left")
    fig.colorbar(im, ax=axs[1], pad=0.02)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Section 7: concept discrimination (image vs text)
@torch.no_grad()
def exp_discrimination(R: MC, items: Sequence[tuple], k: int = 10, size: int | None = None,
                       layers: Sequence[int] | None = None) -> "pd.DataFrame":
    """Fig. 22B at a trained model: can image states be matched to their concept's text state? For each decoder layer,
    AUC (Eq. 36) of five scores: hidden cosine (Eq. 33); J-state cosine (Eq. 32) and ReconCov (Eq. 35) with F<=2 or
    J@k sets. Choice: text state = mean over the words of 'A photo of a {name}.' (no image); J@k is selected from
    the centred text state, so image data never picks the directions; ReconCov uses batched NNLS (FISTA)."""
    import pandas as pd
    vlm = R.vlm
    cats = list(dict.fromkeys(c for _, c in items))
    layers = list(layers if layers is not None else range(vlm.n_layers))
    stages = [vlm.dec_stages[l] for l in layers]
    HI = {s: [] for s in stages}
    for img, _ in items:
        enc = vlm.encode("Describe this image.", img, size=size)
        H = vlm.run(enc, stages)
        for s in stages:
            HI[s].append(image_mean(vlm, enc, s, H[s]))
    HT = {s: [] for s in stages}
    for c in cats:
        text = f"A photo of a {OBJ_NAMES[c][0]}."
        enc = vlm.encode(text, None)
        txt = vlm.categories(enc, [text])["txt"].nonzero().squeeze(1)
        H = vlm.run(enc, stages)
        for s in stages:
            HT[s].append(H[s][txt.to(H[s].device)].mean(0))
    lab = np.array([cats.index(c) for _, c in items])
    rows = []
    for li, s in zip(layers, stages):
        I = torch.stack(HI[s]); I = I - I.mean(0)
        T = torch.stack(HT[s]); T = T - T.mean(0)
        In = I / I.norm(dim=1, keepdim=True)
        scores = {"hidden cosine": (In @ (T / T.norm(dim=1, keepdim=True)).T).cpu().numpy()}
        jsets = R.greedy(s, T, k, refit="ls")
        for set_name, getter in (("F≤2", lambda ci: word_forms(vlm, OBJ_NAMES[cats[ci]][0], OBJ_NAMES[cats[ci]][1:])["F≤2"]),
                                 (f"J@{k}", lambda ci: set(jsets[ci]))):
            cosJ = np.zeros((len(I), len(cats)))
            rec = np.zeros((len(I), len(cats)))
            for ci in range(len(cats)):
                S = getter(ci)
                if not S:
                    cosJ[:, ci] = rec[:, ci] = -np.inf
                    continue
                Bm = R.dirs(s, S)                                    # [m, d]
                a, b = I @ Bm.T, T[ci] @ Bm.T
                cosJ[:, ci] = (a @ b / (a.norm(dim=1) * b.norm()).clamp_min(1e-9)).cpu().numpy()
                G = Bm @ Bm.T
                beta = _nnls_batch(G, a)
                res = I.pow(2).sum(1) - 2 * (beta * a).sum(1) + ((beta @ G) * beta).sum(1)
                rec[:, ci] = (1 - res / I.pow(2).sum(1)).cpu().numpy()
            scores[f"J-state cosine, {set_name}"] = cosJ
            scores[f"ReconCov, {set_name}"] = rec
        R._phi = None
        for name, Sm in scores.items():
            aucs = []
            for ci in range(len(cats)):
                pos, neg = Sm[lab == ci, ci], Sm[lab != ci, ci]
                if len(pos) and len(neg) and np.isfinite(pos).all():
                    aucs.append(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))
            rows.append(dict(layer=li, score=name, auc=float(np.mean(aucs)) if aucs else np.nan))
    return pd.DataFrame(rows)


def plot_discrimination(df, ws=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.8))
    _shade_ws(ax, ws)
    for i, sc in enumerate(dict.fromkeys(df.score)):
        g = df[df.score == sc]
        ax.plot(g.layer, g.auc, color=PAL[i], label=sc, ls="-" if "Recon" in sc or "hidden" in sc else (0, (4, 2)))
    ax.axhline(0.5, color="#bbbbbb", lw=1)
    ax.text(0, 0.51, "chance", color=INK2, fontsize=8)
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("mean AUC")
    ax.set_ylim(0.3, 1.02)
    ax.legend(loc="lower right", ncol=2)
    ax.set_title("Matching images to their concept's text state", loc="left")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ Appendix B.1: how many fitting examples?
@torch.no_grad()
def exp_fit_size(R: MC, encs: Sequence[Enc], k: int = 10) -> "pd.DataFrame":
    """Top-k overlap between the readout with J fitted on n examples and the final J (snapshots taken by fit)."""
    import pandas as pd
    st = R.lens.meta.get("snapshot")
    snaps = R.lens.meta.get("snaps") or {}
    if not st or not snaps:
        raise ValueError("fit(..., snapshot='D<k>') keeps the snapshots this needs")
    H = torch.stack([R.vlm.run(e, [st])[st][e.last] for e in encs])
    ref = R.vlm.unembed(H @ R.lens.J[st].float().T).topk(k).indices
    rows = []
    for n, J in sorted(snaps.items()):
        top = R.vlm.unembed(H @ J.to(H.device).float().T).topk(k).indices
        ov = [len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(top, ref)]
        rows.append(dict(n=n, overlap=float(np.mean(ov))))
    return pd.DataFrame(rows)


def plot_fit_size(df, n_final: int):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(df.n, df.overlap * 100, color=PAL[0], marker="o", ms=8, mec="white", mew=2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("fitting examples")
    ax.set_ylabel(f"top-10 overlap with n={n_final} (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Lens stability vs fitting-set size", loc="left")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ results across models (Section 6)
def save_results(path: str | os.PathLike, model: str, n_layers: int, **frames) -> None:
    """Write the curves needed for cross-model comparison to JSON (one file per model)."""
    out = {"model": model, "n_layers": n_layers}
    for k, df in frames.items():
        if df is not None:
            out[k] = json.loads(df.to_json(orient="records"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out))


def plot_models(paths: Sequence[str]):
    """Overlay curves from several models against relative depth: Agreement@8, selective sensitivity, object Pass@10."""
    import matplotlib.pyplot as plt
    import pandas as pd
    res = [json.loads(Path(p).read_text()) for p in paths]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    for i, r in enumerate(res[:8]):
        n = r["n_layers"] - 1
        col = PAL[i]
        if "agreement" in r:
            d = pd.DataFrame(r["agreement"])
            g = d[d.lens == "MC-Lens"].groupby("layer").agree.mean()
            axs[0].plot(g.index / n, g.values * 100, color=col, label=r["model"])
        if "selective" in r:
            d = pd.DataFrame(r["selective"])
            g = d[d.cond == "image"].groupby("layer").success.mean()
            axs[1].plot(g.index / n, g.values * 100, color=col, label=r["model"])
        if "objects" in r:
            d = pd.DataFrame(r["objects"])
            d = d[(d.readout == "mean") & d.centred & d.stage.str.startswith("D")]
            g = d.groupby(d.stage.str[1:].astype(int))["rank"].apply(lambda x: (x <= 10).mean())
            axs[2].plot(g.index / n, g.values * 100, color=col, label=r["model"])
    for ax, t in zip(axs, ("Agreement@8 (MC-Lens)", "Selective sensitivity (image)", "Object Pass@10 (centred)")):
        ax.set_xlabel("relative decoder depth")
        ax.set_ylabel("%")
        ax.set_ylim(0, 105)
        ax.set_title(t, loc="left")
    axs[0].legend(loc="upper left")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ a first look
@torch.no_grad()
def lens_table(R: MC, image, question: str, k: int = 6, every: int = 2, size: int | None = None):
    """Top tokens at the pre-answer position, per decoder layer: logit lens vs MC-Lens (L-Lens)."""
    import pandas as pd
    vlm = R.vlm
    enc = vlm.encode(question, image, size=size)
    H = vlm.run(enc, vlm.dec_stages)
    rows = []
    for li, s in enumerate(vlm.dec_stages):
        if li % every and li != vlm.n_layers - 1:
            continue
        h = H[s][enc.last]
        rows.append({"layer": s, "logit lens": " ".join(R.top(R.logit_lens(h), k)),
                     "MC-Lens": " ".join(R.top(R.logits(s, h), k))})
    return pd.DataFrame(rows).set_index("layer")


@torch.no_grad()
def image_table(R: MC, image, k: int = 6, every: int = 3, size: int | None = None):
    """Top tokens of the centred mean image state at every stage (V-Lens, connector lenses, L-Lens)."""
    import pandas as pd
    vlm = R.vlm
    enc = vlm.encode("Describe this image.", image, size=size)
    stages = list(vlm.stage_modules)
    H = vlm.run(enc, stages)
    rows = []
    for j, s in enumerate(stages):
        if s.startswith(("E", "D")) and j % every and s != vlm.final_stage:
            continue
        h = image_mean(vlm, enc, s, H[s])
        rows.append({"stage": s, "MC-Lens (centred)": " ".join(R.top(R.logits(s, h, R.mu.get(s)), k))})
    return pd.DataFrame(rows).set_index("stage")


# ============================================================================================ image explorer
def word_mask(vlm: VLM, latin: bool = True) -> torch.Tensor:
    """Boolean mask over the vocabulary: tokens that are a word or word piece of 2+ letters. latin=True keeps only
    Latin script (with accents); Qwen's vocabulary is mostly Chinese, which the default plot font cannot draw."""
    cache = vlm.__dict__.setdefault("_word_masks", {})
    if latin not in cache:
        texts = vlm.tok.batch_decode([[i] for i in range(vlm.n_vocab)])
        ok = (lambda w: w.isascii() or all(ord(c) < 0x250 for c in w)) if latin else (lambda w: True)
        keep = [len(w) >= 2 and w.isalpha() and ok(w) and i not in vlm.special
                for i, w in enumerate(t.strip() for t in texts)]
        cache[latin] = torch.tensor(keep, dtype=torch.bool, device=vlm.device)
    return cache[latin]


def stage_grid(vlm: VLM, enc: Enc, n: int):
    """(rows, cols, order) placing the n image positions of a stage on the image (order[i] = row * cols + col), or None."""
    g = enc.inputs.get("image_grid_thw")
    if g is not None:                                       # Qwen: n patches in 2x2 windows, or n merged tokens
        _, h, w = (int(x) for x in g[0])
        m = int(getattr(getattr(vlm.model.config, "vision_config", None), "spatial_merge_size", 2))
        if n == h * w:
            return vlm.patch_grid(enc)
        if n == (h // m) * (w // m):
            return h // m, w // m, torch.arange(n)
    r = math.isqrt(n)                                       # SmolVLM, Gemma: square, row-major
    return (r, r, torch.arange(n)) if r * r == n else None


def get_image(source: str = ""):
    """An image from a URL, a file path, or (empty) Colab's upload button."""
    from PIL import Image
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0 (mclens notebook)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return Image.open(io.BytesIO(r.read())).convert("RGB")
    if source:
        return Image.open(source).convert("RGB")
    from google.colab import files
    up = files.upload()
    if not up:
        raise ValueError("no file uploaded")
    return Image.open(io.BytesIO(next(iter(up.values())))).convert("RGB")


def _objects_from(text: str, vlm: VLM, n: int = 6) -> list[str]:
    """Object names from the model's own list: the last word of each comma- or 'and'-separated item."""
    out = []
    for item in re.split(r",|\band\b|\n|;", text.lower()):
        w = re.findall(r"[a-z]+", item)
        if w and w[-1] not in out and len(w[-1]) > 2 and vlm.single_ids(_variants(w[-1])):
            out.append(w[-1])
    return out[:n]


def _stem(w: str) -> str:
    w = w.lower().strip()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "zes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def merge_forms(words: Sequence[str]) -> list[str]:
    """Merge words that are forms of one another (wall/walls, brick/bricks, wood/wooden) into one label
    'wall|walls'. A word typed as 'a|b|c' is always one label. The map then treats them as a single candidate, so
    near-identical forms stop splitting a patch's vote."""
    groups: list[list[str]] = []
    for w in words:
        parts = [x.strip().lower() for x in w.split("|") if x.strip()]
        if not parts:
            continue
        st = _stem(parts[0])
        for g in groups:
            s0 = _stem(g[0])
            a, b = sorted((st, s0), key=len)
            if st == s0 or (len(a) >= 4 and b.startswith(a) and len(b) - len(a) <= 2):
                g.extend(x for x in parts if x not in g)
                break
        else:
            groups.append(list(dict.fromkeys(parts)))
    return ["|".join(g) for g in groups]


def _nice(w: str) -> str:
    return w.replace("|", " / ")


MAX_WORDS = 12         # words per map (the paper's maps use 5 to 9)
MAP_PAL = PAL + ["#7f7f7f", "#8c564b", "#17becf", "#bcbd22"]     # 12 hues for the map; not validated for colour blindness
# The paper's Example 4 reads the same patches with three word sets: objects, colours, materials.
COLOUR_WORDS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray"]
MATERIAL_WORDS = ["glass", "wood", "metal", "plastic", "paper", "stone", "ceramic", "fabric", "leather", "leaf"]
LABEL_SETS = {"words": None, "colours": COLOUR_WORDS, "materials": MATERIAL_WORDS}


class ImageProbe:
    """Everything MC-Lens reads from one image: states of every stage are computed once, then any stage can be shown.

        probe = ImageProbe(R, mc.get_image("photo.jpg"), prompt="What is the dog doing?")
        probe.top("D25")                                   # words for the whole image
        probe.where("E25", ["dog", "grass", "sky"])        # which word wins at each patch (paper, Example 4)
        probe.plot("E25")                                  # all of it in one figure
        probe.set_prompt("What colour is the grass?")      # re-read with another question
        probe.prompt_table()                               # what the model is about to say, layer by layer

    The prompt cannot change the image-token states of a decoder layer when the image comes first in the message (a
    token only sees earlier tokens). It changes the states of the question's own tokens and of the pre-answer position.
    With text_first=True the question comes before the image, so the image tokens see it too.
    """

    def __init__(self, R: MC, image, size: int | None = None, prompt: str = "Describe this image.",
                 ask: str = "List the main objects in this image, separated by commas.", latin_only: bool = True,
                 text_first: bool = False):
        self.R, self.vlm = R, R.vlm
        self.latin, self.size, self.raw = latin_only, size, image
        self.image = R.vlm.prep(image, size)
        self.prompt, self.text_first = prompt or "Describe this image.", text_first
        self.stages = [s for s in R.vlm.stage_modules if s in R.lens.J or s == R.vlm.final_stage]
        self.answer, _ = R.vlm.generate(R.vlm.encode(ask, image, size=size), max_new_tokens=40)
        self.objects = _objects_from(self.answer, R.vlm)
        self._pc: dict = {}
        self._ranks: dict = {}
        self._pr: dict = {}
        self._top: dict = {}
        self._read()

    def _read(self) -> None:
        vlm = self.vlm
        self.enc = vlm.encode(self.prompt, self.raw, size=self.size, text_first=self.text_first)
        with torch.no_grad():
            self.H = vlm.run(self.enc, self.stages)
        self.reply, _ = vlm.generate(self.enc, max_new_tokens=60)
        self._pc.clear(); self._ranks.clear(); self._pr.clear(); self._top.clear()

    def set_prompt(self, prompt: str, text_first: bool | None = None) -> None:
        """Re-read the image with another question (and, optionally, the question placed before the image)."""
        self.prompt = prompt.strip() or "Describe this image."
        if text_first is not None:
            self.text_first = text_first
        self._read()

    def states(self, stage: str) -> torch.Tensor:
        h = self.H[stage]
        return h[self.enc.img.to(h.device)] if stage.startswith("D") else h

    def logits(self, stage: str, h: torch.Tensor, centred: bool = True, words_only: bool = True) -> torch.Tensor:
        lg = self.R.logits(stage, h, self.R.mu.get(stage) if centred else None)
        return lg.masked_fill(~word_mask(self.vlm, self.latin), -float("inf")) if words_only else lg

    def ids(self, word: str, words_only: bool = False) -> set[int]:
        if "|" in word:                                   # a merged label: union of its forms
            return set().union(*(self.ids(x, words_only) for x in word.split("|") if x.strip()))
        forms = [v for m in (word, *_inflect(word)[:1]) for v in _variants(m)]
        ids = self.vlm.single_ids(forms) or self.vlm.first_subtokens(forms)
        if words_only:
            m = word_mask(self.vlm, self.latin)
            ids = {i for i in ids if bool(m[i])}
        return ids

    def top(self, stage: str, k: int = 10, centred: bool = True, words_only: bool = True) -> list[tuple[str, float]]:
        """Top words of the mean image state at a stage, with their lens probabilities."""
        p = self.logits(stage, self.states(stage).mean(0), centred, words_only).softmax(-1)
        v, i = p.topk(k)
        return [(self.vlm.dec(t).strip(), float(x)) for t, x in zip(i.tolist(), v.tolist())]

    def cells(self, stage: str, n: int = 4, centred: bool = True, words_only: bool = True):
        """Top word of each region on an n x n grid (states averaged inside the region), or None if the stage's
        positions cannot be placed on the image."""
        h = self.states(stage)
        g = stage_grid(self.vlm, self.enc, len(h))
        if g is None:
            return None
        rows, cols, order = g
        rr, cc = order // cols, order % cols
        cell = (rr * n // rows) * n + (cc * n // cols)
        out = [[None] * n for _ in range(n)]
        for c in range(n * n):
            idx = (cell == c).nonzero().squeeze(1)
            if len(idx):
                lg = self.logits(stage, h[idx.to(h.device)].mean(0), centred, words_only)
                out[c // n][c % n] = self.vlm.dec(int(lg.argmax())).strip()
        return out

    @torch.no_grad()
    def _patch_scores(self, stage: str, words: Sequence[str], centred: bool, words_only: bool):
        """For every patch: each word's best score over its forms, and that score's rank in the whole readout
        (among whole words only when words_only). Cached, so changing the rule or cut-off is instant."""
        key = (stage, tuple(words), centred, words_only)
        if key not in self._pc:
            h = self.states(stage)
            idsets = [(w, sorted(self.ids(w, words_only))) for w in words]
            idsets = [(w, i) for w, i in idsets if i]
            sc, rk = [], []
            for a in range(0, len(h), 64):
                lg = self.logits(stage, h[a: a + 64], centred, words_only)
                s = torch.stack([lg[:, i].max(1).values for _, i in idsets], 1) if idsets else lg[:, :0]
                sc.append(s.cpu())
                rk.append(torch.stack([(lg > s[:, j: j + 1]).sum(1) + 1 for j in range(s.shape[1])], 1).cpu())
            self._pc[key] = ([w for w, _ in idsets], torch.cat(sc), torch.cat(rk))
        return self._pc[key]

    def where(self, stage: str, words: Sequence[str], max_rank: int = 1000, centred: bool = True,
              words_only: bool = True, rule: str = "relative", hide: float = 0.0):
        """Paper, Example 4: which of `words` wins at every patch (or image token), or -1 where the winner is not in
        the top `max_rank` of the readout (the paper uses 10,000 over the whole vocabulary). Returns (grid, words)
        or None if the stage's positions cannot be placed on the image.
        rule="paper": the word with the highest raw score. rule="relative": the highest score after subtracting each
        word's average over this image's patches, which removes the bias towards words that score high everywhere (a
        forced choice between a few words otherwise puts 'dog' on the sky).
        hide (0 to 1): also leave blank this fraction of patches, the ones where the winner beats the runner-up by the
        smallest margin (flat wall or sky, where the lens has little to go on). A fraction of the image, not a
        probability, so it works whatever the scale of the scores."""
        words = list(dict.fromkeys(w for w in words if self.ids(w)))[:MAX_WORDS]
        used, sc, rk = self._patch_scores(stage, words, centred, words_only)
        g = stage_grid(self.vlm, self.enc, len(self.states(stage)))
        if g is None or not used:
            return None
        rows, cols, order = g
        val = sc if rule == "paper" else sc - sc.mean(0, keepdim=True)
        w = val.argmax(1)
        ok = rk.gather(1, w[:, None]).squeeze(1) <= max_rank
        if hide > 0 and val.shape[1] > 1:
            t2 = val.topk(2, 1).values
            margin = t2[:, 0] - t2[:, 1]
            ok &= margin >= torch.quantile(margin.float(), min(float(hide), 0.99))
        w = torch.where(ok, w, torch.full_like(w, -1))
        grid = torch.full((rows * cols,), -1, dtype=torch.long)
        grid[order[: len(w)]] = w[: len(order)]
        return grid.view(rows, cols).numpy(), used

    @torch.no_grad()
    def _patch_top(self, stage: str, centred: bool, words_only: bool, k: int = 8):
        """Top-k words (with lens probability) of every patch at a stage. Cached."""
        key = (stage, centred, words_only, k)
        if key not in self._top:
            h, out = self.states(stage), []
            for a in range(0, len(h), 64):
                p = self.logits(stage, h[a: a + 64], centred, words_only).float().softmax(-1)
                v, i = p.topk(k, -1)
                for vv, ii in zip(v.cpu().tolist(), i.cpu().tolist()):
                    out.append(", ".join(f"{self.vlm.dec(t).strip()} {x * 100:.0f}%" for t, x in zip(ii, vv)))
            self._top[key] = out
        return self._top[key]

    def hover_html(self, stage: str, grid: int = 6, words: Sequence[str] = (), centred: bool = True,
                   words_only: bool = True, max_rank: int = 1000, rule: str = "relative", label_set: str = "words",
                   hide: float = 0.0, merge: bool = False, k: int = 8, width: int = 460) -> str:
        """The two image panels again, as HTML, with the top words of each region / patch as a tooltip: move the mouse
        over the picture (works in Colab, which cannot hover over a matplotlib figure)."""
        import base64, io
        from PIL import Image
        from matplotlib.colors import to_rgba
        words = [w.strip().lower() for w in words if w.strip()] or list(self.objects)
        if merge:
            words = merge_forms(words)
        esc = lambda t: _html_escape(t).replace('"', "&quot;")
        W0, H0 = self.image.size
        Wd, Hd = width, int(width * H0 / W0)
        base = self.image.convert("RGB").resize((Wd, Hd))

        def png(im):
            b = io.BytesIO()
            im.save(b, "PNG")
            return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

        def panel(img, rows, cols, tips, title, labels=None):
            if labels is None:                                # plain cells, tooltip only
                cells = "".join(f'<div title="{esc(t)}"></div>' for t in tips)
            else:                                             # grid lines and a word in each cell, like the figure
                fs = max(8, 15 - grid)
                cells = "".join(
                    f'<div title="{esc(t)}" style="box-shadow:inset 0 0 0 .5px rgba(255,255,255,.75);display:flex;'
                    f'align-items:center;justify-content:center;overflow:hidden"><span style="background:rgba(30,30,30,.65);'
                    f'color:#fff;font:{fs}px sans-serif;padding:1px 4px;border-radius:3px;white-space:nowrap;'
                    f'max-width:96%;overflow:hidden">{esc(l)}</span></div>' if l else f'<div title="{esc(t)}"></div>'
                    for t, l in zip(tips, labels))
            return (f'<div style="display:inline-block;margin:0 14px 8px 0;vertical-align:top"><div style="font-size:13px;'
                    f'margin-bottom:3px">{esc(title)}</div><div style="position:relative;width:{Wd}px;height:{Hd}px">'
                    f'<img src="{png(img)}" style="width:{Wd}px;height:{Hd}px;display:block">'
                    f'<div style="position:absolute;inset:0;display:grid;grid-template-columns:repeat({cols},1fr);'
                    f'grid-template-rows:repeat({rows},1fr)">{cells}</div></div></div>')

        panels = []
        h = self.states(stage)
        g = stage_grid(self.vlm, self.enc, len(h))
        if g is None:
            return "<i>Hover view: this stage's positions are not on a grid.</i>"
        rows, cols, order = g
        # left: regions (states averaged inside each cell of the grid, as in the figure)
        rr, cc = order // cols, order % cols
        cell = (rr * grid // rows) * grid + (cc * grid // cols)
        tips, labs = [], []
        for c in range(grid * grid):
            idx = (cell == c).nonzero().squeeze(1)
            if not len(idx):
                tips.append("")
                labs.append("")
                continue
            p = self.logits(stage, h[idx.to(h.device)].mean(0), centred, words_only).float().softmax(-1)
            v, i = p.topk(k)
            tips.append("region: " + ", ".join(f"{self.vlm.dec(t).strip()} {x * 100:.0f}%"
                                               for t, x in zip(i.tolist(), v.tolist())))
            labs.append(self.vlm.dec(int(i[0])).strip()[:12])
        out = [panel(base, grid, grid, tips, "Top word per region (hover for more)", labs)]
        # right: the map, with the winner and the top words of every patch
        res = self.where(stage, LABEL_SETS.get(label_set) or words, max_rank, centred, words_only, rule, hide)
        if res is not None:
            m, used = res
            rgba = np.zeros((*m.shape, 4), dtype=np.uint8)
            for i in range(len(used)):
                rgba[m == i] = [int(255 * x) for x in to_rgba(MAP_PAL[i], 0.6)]
            ov = Image.fromarray(rgba, "RGBA").resize((Wd, Hd), Image.NEAREST)
            top = self._patch_top(stage, centred, words_only, k)
            tip_cell = [""] * (rows * cols)
            for pi, ci in enumerate(order[: len(top)].tolist()):
                win = int(m.flat[ci])
                tip_cell[ci] = (f"{_nice(used[win])}: " if win >= 0 else "no label: ") + top[pi]
            out.append(panel(Image.alpha_composite(base.convert("RGBA"), ov), rows, cols, tip_cell,
                             "Where each word wins (hover for the patch's top words)"))
        return "".join(out)

    def ranks(self, words: Sequence[str], centred: bool = True, words_only: bool = True) -> "pd.DataFrame":
        """Best rank of each word's forms (case, spacing, plural) in the whole-image readout, at every stage."""
        import pandas as pd
        key = (tuple(words), centred, words_only)
        if key in self._ranks:
            return self._ranks[key]
        idsets = {w: self.ids(w, words_only) for w in words}
        idsets = {w: i for w, i in idsets.items() if i}
        rows = []
        for j, s in enumerate(self.stages if idsets else []):
            lg = self.logits(s, self.states(s).mean(0), centred, words_only)
            for w, ids in idsets.items():
                rows.append(dict(word=w, stage=s, idx=j, rank=int(MC.rank(lg, ids))))
        self._ranks[key] = pd.DataFrame(rows)
        return self._ranks[key]

    # ------------------------------------------------------------------ the prompt: what the model is about to say
    def prompt_table(self, k: int = 5, every: int = 2) -> "pd.DataFrame":
        """Top words at the pre-answer position (the last prompt token) at each decoder layer: plain logit lens vs
        MC-Lens (not centred: this is a text position, not an image state)."""
        import pandas as pd
        vlm, rows = self.vlm, []
        m = word_mask(vlm, self.latin)
        for li, s in enumerate(vlm.dec_stages):
            if li % every and li != vlm.n_layers - 1:
                continue
            h = self.H[s][self.enc.last]
            ll = self.R.logit_lens(h).masked_fill(~m, -float("inf"))
            rows.append({"layer": s,
                         "logit lens": " ".join(vlm.dec(i).strip() for i in ll.topk(k).indices.tolist()),
                         "MC-Lens": " ".join(vlm.dec(i).strip() for i in self.logits(s, h, False, True).topk(k).indices.tolist())})
        return pd.DataFrame(rows).set_index("layer")

    def prompt_ranks(self, words: Sequence[str]) -> "pd.DataFrame":
        """Rank of each word at every decoder layer, at the pre-answer position and in the mean image-token state."""
        import pandas as pd
        key = tuple(words)
        if key not in self._pr:
            idsets = {w: self.ids(w, True) for w in words}
            idsets = {w: i for w, i in idsets.items() if i}
            rows = []
            for li, s in enumerate(self.vlm.dec_stages if idsets else []):
                a = self.logits(s, self.H[s][self.enc.last], False, True)
                b = self.logits(s, self.states(s).mean(0), True, True)
                for w, ids in idsets.items():
                    rows.append(dict(word=w, layer=li, last=int(MC.rank(a, ids)), image=int(MC.rank(b, ids))))
            self._pr[key] = pd.DataFrame(rows)
        return self._pr[key]

    def plot_prompt(self, words: Sequence[str] = ()):
        """Rank of each word across decoder layers: at the pre-answer position (solid) and in the image tokens (dashed)."""
        import matplotlib.pyplot as plt
        words = [w.strip().lower() for w in words if w.strip()] or list(self.objects)
        df = self.prompt_ranks(words[:6])
        fig, ax = plt.subplots(figsize=(11, 3.6))
        for i, w in enumerate(dict.fromkeys(df.word) if len(df) else []):
            d = df[df.word == w]
            ax.plot(d.layer, d["last"], color=PAL[i], label=_nice(w))
            ax.plot(d.layer, d["image"], color=PAL[i], ls=(0, (4, 2)), alpha=0.8)
            ax.annotate(_nice(w), (d.layer.iloc[-1], d["last"].iloc[-1]), xytext=(4, 0), textcoords="offset points",
                        color=INK2, fontsize=8.5, va="center")
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_xlabel("decoder layer")
        ax.set_ylabel("rank (log, 1 = top)")
        order = "before" if self.text_first else "after"
        ax.set_title(f"Prompt: \"{self.prompt[:70]}\" (placed {order} the image). Solid = pre-answer position, "
                     "dashed = image tokens", loc="left", fontsize=9.5)
        fig.tight_layout()
        return fig

    def plot(self, stage: str, k: int = 12, grid: int = 4, words: Sequence[str] = (), centred: bool = True,
             words_only: bool = True, max_rank: int = 1000, rule: str = "relative", label_set: str = "words",
             hide: float = 0.0, merge: bool = False):
        """Four panels: word per region, object map (where), top words for the whole image, ranks at every stage.
        `words` empty = the objects the model itself listed."""
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgba
        from matplotlib.patches import Patch
        words = [w.strip().lower() for w in words if w.strip()] or list(self.objects)
        if merge:
            words = merge_forms(words)
        fig = plt.figure(figsize=(15, 8.6))
        gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1], width_ratios=[1, 1, 1.05])
        W, Hh = self.image.size
        tag = " (centred)" if centred and stage in self.R.mu else ""

        ax = fig.add_subplot(gs[0, 0])                       # word per region
        ax.imshow(self.image)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        lab = self.cells(stage, grid, centred, words_only)
        if lab is None:
            ax.set_title(f"{stage}: positions not on a grid", loc="left")
        else:
            for i in range(1, grid):
                ax.axhline(i * Hh / grid, color="white", lw=0.8, alpha=0.7)
                ax.axvline(i * W / grid, color="white", lw=0.8, alpha=0.7)
            for i in range(grid):
                for j in range(grid):
                    if lab[i][j]:
                        ax.text((j + 0.5) * W / grid, (i + 0.5) * Hh / grid, lab[i][j][:12], ha="center",
                                va="center", fontsize=max(7, 13 - grid), color="white",
                                bbox=dict(boxstyle="round,pad=0.2", fc=INK, ec="none", alpha=0.65))
            ax.set_title(f"Top word per region, {stage}{tag}", loc="left")

        ax = fig.add_subplot(gs[0, 1])                       # where is each object
        ax.imshow(self.image)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        res = self.where(stage, LABEL_SETS.get(label_set) or words, max_rank, centred, words_only, rule, hide)
        if res is None:
            ax.set_title("Object map: " + ("type object names" if not words else "positions not on a grid"), loc="left")
        else:
            m, used = res
            rgba = np.zeros((*m.shape, 4))
            for i in range(len(used)):
                rgba[m == i] = to_rgba(MAP_PAL[i], 0.6)
            ax.imshow(rgba, extent=(0, W, Hh, 0), interpolation="nearest")
            ax.legend(handles=[Patch(color=MAP_PAL[i], label=_nice(w)) for i, w in enumerate(used)] +
                      [Patch(facecolor="none", edgecolor="#bbbbbb",
                             label=(f"least certain {hide:.0%} or " if hide > 0 else "") + f"none in top {max_rank:,}")],
                      loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=min(len(used) + 1, 5), fontsize=8)
            ax.set_title(f"Where each {label_set[:-1] if label_set != 'words' else 'word'} wins, {stage}{tag} "
                         f"({'raw score' if rule == 'paper' else 'relative score'})", loc="left")

        ax = fig.add_subplot(gs[0, 2])                       # whole image
        top = self.top(stage, k, centred, words_only)
        y = np.arange(len(top))[::-1]
        ax.barh(y, [p * 100 for _, p in top], color=PAL[0], height=0.7)
        ax.set_yticks(y, [w for w, _ in top])
        for yy, (_, p) in zip(y, top):
            ax.text(p * 100, yy, f" {p * 100:.1f}", va="center", fontsize=8, color=INK2)
        ax.set_xlabel("lens probability (%)")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Whole image, {stage}{tag}", loc="left")

        ax = fig.add_subplot(gs[1, :])                       # ranks across stages
        df = self.ranks(words[:6], centred, words_only)
        n_enc = sum(s.startswith("E") for s in self.stages)
        n_con = sum(s.startswith("C") for s in self.stages)
        for b in (n_enc, n_enc + n_con):
            ax.axvline(b - 0.5, color="#bbbbbb", lw=1, ls="--")
        for i, w in enumerate(dict.fromkeys(df.word) if len(df) else []):
            d = df[df.word == w]
            ax.plot(d.idx, d["rank"], color=PAL[i], label=_nice(w))
            ax.annotate(_nice(w), (d.idx.iloc[-1], d["rank"].iloc[-1]), xytext=(4, 0), textcoords="offset points",
                        color=INK2, fontsize=8.5, va="center")
        ax.axvline(self.stages.index(stage), color=INK, lw=1.2)
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_ylabel("rank (log, 1 = top)")
        ax.set_xticks([n_enc / 2, n_enc + n_con / 2, n_enc + n_con + (len(self.stages) - n_enc - n_con) / 2],
                      ["vision encoder", "conn.", "language decoder"])
        ax.set_title("Rank of each word in the whole-image readout at every stage (black line: selected stage)", loc="left")
        fig.tight_layout()
        return fig


def describe_stage(vlm: VLM, stage: str) -> str:
    """Plain-words description of a stage, e.g. 'language decoder, layer 26 of 28'."""
    if stage.startswith("E"):
        return f"vision encoder, block {int(stage[1:]) + 1} of {len(vlm.enc_stages)}"
    if stage.startswith("D"):
        return f"language decoder, layer {int(stage[1:]) + 1} of {vlm.n_layers}"
    i = vlm.conn_stages.index(stage) + 1
    return f"connector, step {i} of {len(vlm.conn_stages)} ({stage[2:] or 'output'})"


def explorer(probe: ImageProbe, k: int = 12, words_only: bool = True):
    """Controls over an ImageProbe: a stage slider with a live description and jump buttons, the region grid, the
    words to locate (up to 12), the map cut-off, centring, and the prompt."""
    import ipywidgets as W
    import matplotlib.pyplot as plt
    from IPython.display import display
    vlm, stages = probe.vlm, probe.stages
    groups = [("start of encoder", vlm.enc_stages[:1]), ("late encoder", vlm.enc_stages[-2:-1] or vlm.enc_stages[-1:]),
              ("connector", vlm.conn_stages[-1:]), ("early decoder", [vlm.D(0.15)]), ("middle decoder", [vlm.D(0.5)]),
              ("late decoder", [vlm.D(32 / 35)]), ("last layer", [vlm.final_stage])]
    groups = [(n, g[0]) for n, g in groups if g and g[0] in stages]
    late = vlm.enc_stages[-2] if len(vlm.enc_stages) > 1 and vlm.enc_stages[-2] in stages else vlm.D(32 / 35)
    sl = W.IntSlider(value=stages.index(late), min=0, max=len(stages) - 1, step=1, readout=False,
                     continuous_update=False, layout=W.Layout(width="90%"))
    prev = W.Button(description="<", tooltip="previous stage", layout=W.Layout(width="44px"))
    nxt = W.Button(description=">", tooltip="next stage", layout=W.Layout(width="44px"))
    prev.on_click(lambda _: setattr(sl, "value", max(sl.min, int(round(sl.value)) - 1)))
    nxt.on_click(lambda _: setattr(sl, "value", min(sl.max, int(round(sl.value)) + 1)))
    label = W.HTML()
    jumps = [W.Button(description=n, layout=W.Layout(width="auto"), tooltip=g) for n, g in groups]
    grid = W.IntSlider(value=6, min=1, max=12, description="regions", continuous_update=False)
    centred = W.Checkbox(value=bool(probe.R.mu), description="centre on reference photos", disabled=not probe.R.mu)
    cut = W.Dropdown(options=[10, 100, 1000, 10000], value=1000, description="map cut-off")
    words = W.Text(value=", ".join(probe.objects), description="words", continuous_update=False,
                   placeholder=f"up to {MAX_WORDS} words, comma-separated (press Enter); add background words too",
                   layout=W.Layout(width="90%"))
    prompt = W.Text(value=probe.prompt, description="prompt", continuous_update=False, layout=W.Layout(width="75%"))

    def relabel(*_):
        st = stages[int(round(sl.value))]
        label.value = (f"<div style='font-size:15px;margin:4px 0'><b>Stage {int(round(sl.value)) + 1} of {len(stages)}: "
                       f"{st}</b> &nbsp;-&nbsp; {describe_stage(vlm, st)}</div>")
    sl.observe(relabel, names="value")
    relabel()
    for b, (_, g) in zip(jumps, groups):
        b.on_click(lambda _, g=g: setattr(sl, "value", stages.index(g)))

    def show(i, regions, centred, cutoff, words, prompt):
        try:                       # errors inside widget callbacks are otherwise invisible in Colab
            if (prompt.strip() or "Describe this image.") != probe.prompt:
                print("reading the image again with the new prompt ...")
                probe.set_prompt(prompt)
            print("The model replies:", probe.reply)
            wl = [x.strip() for x in words.split(",") if x.strip()]
            probe.plot(stages[int(round(i))], k=k, grid=regions, words=wl, centred=centred, words_only=words_only,
                       max_rank=cutoff)
            plt.show()
            display(W.HTML("<b>Hover over the pictures</b> to see the top words of a region or patch: "
                           + probe.hover_html(stages[int(round(i))], grid=regions, words=wl, centred=centred,
                                              words_only=words_only, max_rank=cutoff)))
        except Exception:
            import traceback
            traceback.print_exc()

    out = W.interactive_output(show, dict(i=sl, regions=grid, centred=centred, cutoff=cut,
                                          words=words, prompt=prompt))
    display(W.HTML(f"<b>The model lists:</b> {_html_escape(probe.answer)}"),
            W.VBox([label, W.HBox([prev, sl, nxt]), W.HBox([W.HTML("jump to:"), *jumps]), W.HBox([grid, centred]), W.HBox([cut]), words,
                    prompt]), out)


def _html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
