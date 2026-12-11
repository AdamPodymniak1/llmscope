"""llmscope - one file of tools for looking inside language models. Drop it into any notebook.

    import llmscope
    llmscope.setup()                      # optional: pip-installs jlens / circuit-tracer, clones their data repos

    # --- 1. read & edit the residual stream (any HF decoder model) ------------------------------------
    sc = llmscope.Scope.from_pretrained("google/gemma-2-2b")   # model + pre-fitted Jacobian lens (if one exists)
    sc.table("Fact: The currency used in the country shaped like a boot is", pos=-2)   # logit lens vs J-lens
    sc.patch_heatmap(clean, corrupt, " Paris", " Rome")        # causal tracing: which (layer, token) matters?
    sc.layer_contributions(prompt, " Paris", " Rome")          # where does the logit difference get written?
    sc.saliency(prompt)                                        # which input tokens drive the prediction?
    v = sc.steering_vector(pos_texts, neg_texts, layer)        # contrastive activation addition
    sc.steer_generate(prompt, v, layer, alpha=4)               # ...and use it
    sc.probe_layers(texts, labels)                             # where is a concept linearly decodable?
    sc.swap_fn / sc.steer_fn / sc.ablate_fn / sc.decompose     # J-lens interventions and J-space decomposition

    # --- 2. attribution graphs (circuit-tracer + Anthropic's viewer) ----------------------------------
    cx = llmscope.Circuits(replacement_model, lens)            # replacement_model = circuit_tracer.ReplacementModel
    cx.trace(prompt, "my-graph")                               # attribute -> J-lens labels -> interactive viewer
    cx.word_features(...) / cx.contrast_features(...) / cx.compare(...) / cx.completion(...)

    # --- 3. just the viewer ----------------------------------------------------------------------------
    llmscope.install_viewer(); llmscope.show(graph_or_json_path)   # works for any circuit-tracer / Neuronpedia graph

Heavy dependencies (torch, jlens, circuit_tracer, transformers) are imported lazily, so `import llmscope` is instant and
the viewer works without a GPU. The viewer renders the original attribution-graphs-frontend
(https://github.com/anthropics/attribution-graphs-frontend, (c) Anthropic) fully inline: no server, no network at view time.

Everything the viewer shows is whatever graph you give it - it does not fetch or fake data. Labels produced by
`Circuits.make_labeler` come from the Jacobian lens (our method), not from human annotation.
"""

from __future__ import annotations

import contextlib
import copy
import html as _html
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

__version__ = "0.1.0"
__all__ = [
    "setup", "find_lens", "Scope", "JX", "Circuits",
    "preset", "load_replacement", "install_viewer", "load_graph", "label_nodes", "fetch_feature_examples", "auto_supernodes", "simplify", "token_influence", "merge_graphs", "set_supernodes", "pin", "feature_nodes", "page_html", "show", "save",
]

LENS_REPO, LENS_REV = "neuronpedia/jacobian-lens", "qwen-n1000"      # public pre-fitted Jacobian lenses


def _add_path(*dirs):
    """A running kernel does not see freshly `pip install -e`'d packages (.pth files are read at start-up): add the clones to sys.path."""
    import importlib
    for d in dirs:
        d = str(Path(d).resolve())
        if d not in sys.path:
            sys.path.insert(0, d)
    importlib.invalidate_caches()


def setup(jlens: bool = True, circuits: bool = True, clone_dir: str = ".", quiet: bool = True) -> None:
    """One-call environment setup for Colab/Jupyter: pip-install `jlens` and/or `circuit-tracer`, and clone the repos
    whose data/demo files the showcases use (jacobian-lens/data, circuit-tracer/demos). Safe to re-run."""
    def sh(*cmd):
        subprocess.run(cmd, check=True, **({"stdout": subprocess.DEVNULL} if quiet else {}))
    def clone(url, name):
        d = Path(clone_dir) / name
        if not d.exists():
            sh("git", "clone", "-q", url, str(d))
        return str(d)
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    if circuits:
        d = clone("https://github.com/safety-research/circuit-tracer", "circuit-tracer")
        sh(*pip, "-e", d)
        _add_path(d, Path(d) / "demos")
    if jlens:
        d = clone("https://github.com/anthropics/jacobian-lens", "jacobian-lens")
        sh(*pip, "--no-deps", "-e", d)
        _add_path(d)
    sh(*pip, "pandas", "scipy", "matplotlib")
    print("llmscope setup done" + (" - if pip warned about restarting, restart the runtime once" if circuits else ""))


def find_lens(model_name: str, repo: str = LENS_REPO, revision: str = LENS_REV) -> str | None:
    """Path (inside the hub repo) of a pre-fitted Jacobian lens for `model_name`, or None."""
    from huggingface_hub import list_repo_files
    short = model_name.split("/")[-1].lower()
    best = None
    for f in list_repo_files(repo, revision=revision):
        if "_jacobian_lens" not in f or not f.endswith(".pt"):
            continue
        stem = Path(f).name.lower().split("_jacobian_lens")[0]
        score = 3 if stem == short else 2 if stem.startswith(short) or short.startswith(stem) else 0
        if score and "_n1000" not in f:
            score += 0.5
        if score and (best is None or score > best[0]):
            best = (score, f)
    return best[1] if best else None




# =============================================================================================== Viewer
FRONTEND_REPO = "https://github.com/anthropics/attribution-graphs-frontend.git"
# The patches below were written against (and tested on) this commit.
FRONTEND_COMMIT = "18ed0d606b2c8bd068c253321bf7bb7f517e54e3"
LIB_BASE = "https://transformer-circuits.pub/2025/attribution-graphs/static_js/lib/"
# name -> url. dagre (subgraph auto-layout) is not shipped with the frontend repo.
LIB_URLS = {
    "d3.js": LIB_BASE + "d3.js",
    "jetpack_2024-07-20.js": LIB_BASE + "jetpack_2024-07-20.js",
    "npy_v0.js": LIB_BASE + "npy_v0.js",
    "dagre-0.8.5.min.js": "https://cdnjs.cloudflare.com/ajax/libs/dagre/0.8.5/dagre.min.js",
}
LIBS = tuple(LIB_URLS)
CACHE = Path(os.environ.get("AGVIZ_CACHE", "~/.cache/agviz")).expanduser()

# Order matters: this mirrors the <script> order of the frontend's index.html.
_JS_ORDER = (
    "feature_examples/init-feature-examples-list.js",
    "feature_examples/init-feature-examples-logits.js",
    "feature_examples/init-feature-examples.js",
    "util.js",
    "attribution_graph/util-cg.js",
    "attribution_graph/gridsnap/init-gridsnap.js",
    "attribution_graph/init-cg-button-container.js",
    "attribution_graph/init-cg-link-graph.js",
    "attribution_graph/init-cg-node-connections.js",
    "attribution_graph/init-cg-clerp-list.js",
    "attribution_graph/init-cg-feature-detail.js",
    "attribution_graph/init-cg-feature-scatter.js",
    "attribution_graph/init-cg-subgraph.js",
    "attribution_graph/init-cg.js",
)
_CSS_ORDER = (
    "style.css",
    "attribution_graph/cg.css",
    "attribution_graph/gridsnap/gridsnap.css",
    "feature_examples/feature-examples.css",
)


# The frontend was written for the paper's 18-layer model: its layer axis is
# hard-coded to 19 rows (embedding, 17 layers, logits). These patches make the
# axis follow the actual layer count so deeper models (Gemma-2: 26 layers) draw.
_PATCHES = (
    (
        "attribution_graph/util-cg.js",
        "d.streamIdx = isFinite(d.layer) ? +d.layer : 0",
        "d.streamIdx = isFinite(d.layer) ? +d.layer + 1 : 0",
    ),
    (
        "attribution_graph/init-cg-link-graph.js",
        "var yNumTicks= visState.isHideLayer ? data.byStream.length : 19",
        "var yNumTicks = visState.isHideLayer ? data.byStream.length : d3.max(nodes, d => d.streamIdx) + 1",
    ),
    (
        "attribution_graph/init-cg-link-graph.js",
        "if (i % 2) return",
        "if ((i % 2 || i == yNumTicks - 3) && i != yNumTicks - 1) return",
    ),
    (
        "attribution_graph/init-cg-link-graph.js",
        "return i == 18 ? 'Lgt' : i == 0 ? 'Emb' : 'L' + i",
        "return i == yNumTicks - 1 ? 'Lgt' : i == 0 ? 'Emb' : 'L' + (i - 1)",
    ),
    (   # a little head-room so the rotated output-token labels are not clipped
        "attribution_graph/init-cg-link-graph.js",
        "margin: {left: visState.isHideLayer ? 0 : 30, bottom: 85},",
        "margin: {left: visState.isHideLayer ? 0 : 30, bottom: 85, top: 44, right: 20},",
    ),
    (   # centre the auto-layout of the subgraph and let it spread, instead of bunching in the top-left corner
        "attribution_graph/init-cg-subgraph.js",
        """      var xs = d3.scaleLinear([0, g.graph().width], [0, Math.min(c.width, g.graph().width)])
      var ys = d3.scaleLinear([0, g.graph().height], [0, Math.min(c.height, g.graph().height)])""",
        """      var spanX = Math.min(c.width - nodeWidth, g.graph().width * 2.2), spanY = Math.min(c.height - nodeHeight, g.graph().height * 1.5)
      var xs = d3.scaleLinear([0, g.graph().width], [(c.width - spanX)/2, (c.width + spanX)/2])
      var ys = d3.scaleLinear([0, g.graph().height], [(c.height - spanY)/2, (c.height + spanY)/2])""",
    ),
    (   # real attribution weights are small (a few percent of a node's input): the original `|w| * 15` draws them as
        # sub-pixel, near-white lines. Square-root width and opacity, same colours (green excites, purple inhibits).
        "attribution_graph/init-cg-subgraph.js",
        """      strokeWidth: d => Math.abs(d.weight)*15,
      stroke: d => d.color,
      opacity: 0.8,""",
        """      strokeWidth: d => Math.max(.7, Math.min(9, Math.sqrt(Math.abs(d.weight))*9)),
      stroke: d => d.weight > 0 ? '#2f8f4e' : '#7b3294',
      opacity: d => Math.abs(d.weight) < .012 ? .06 : Math.min(.85, .25 + Math.sqrt(Math.abs(d.weight))*1.4),""",
    ),
)


# --------------------------------------------------------------------------- #
# Installation
# --------------------------------------------------------------------------- #
def install_viewer(force: bool = False, quiet: bool = False) -> Path:
    """Fetch the frontend (git clone) and d3/jetpack/npy (HTTP) into a cache.

    Idempotent. Needs internet access once; afterwards pages are self-contained.
    """
    repo = CACHE / "frontend"
    libs = CACHE / "lib"
    CACHE.mkdir(parents=True, exist_ok=True)
    libs.mkdir(parents=True, exist_ok=True)
    if force and repo.exists():
        import shutil

        shutil.rmtree(repo)
    if not (repo / "util.js").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "-q", FRONTEND_REPO, str(repo)], check=True
        )
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if head != FRONTEND_COMMIT:  # try to land on the tested commit
            r = subprocess.run(
                ["git", "-C", str(repo), "fetch", "--depth", "1", "-q", "origin", FRONTEND_COMMIT]
            )
            if r.returncode == 0:
                subprocess.run(["git", "-C", str(repo), "checkout", "-q", FRONTEND_COMMIT], check=True)
    for name in LIBS:
        dest = libs / name
        if force or not dest.exists():
            req = urllib.request.Request(LIB_URLS[name], headers={"User-Agent": "agviz"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dest.write_bytes(r.read())
    if not quiet:
        print(f"agviz ready (cache: {CACHE})")
    return CACHE


# --------------------------------------------------------------------------- #
# Graph loading / normalisation
# --------------------------------------------------------------------------- #
def load_graph(
    graph: Any,
    slug: str | None = None,
    *,
    scan_name: str | None = None,
    node_threshold: float = 0.8,
    edge_threshold: float = 0.98,
    title_prefix: str = "",
) -> dict:
    """Return a normalised graph dict that the frontend can render.

    ``graph`` may be a ``dict`` (circuit-tracer / Neuronpedia JSON), a path to a
    ``.json`` file, a path to a raw circuit-tracer ``.pt`` graph, or an in-memory
    ``circuit_tracer.graph.Graph`` (it is pruned with the given thresholds and
    exported with circuit-tracer's own ``create_graph_files``).
    """
    if isinstance(graph, (str, os.PathLike)):
        p = str(graph)
        if p.endswith(".json"):
            graph = json.loads(Path(p).read_text())
        else:  # raw .pt graph
            graph = _export_with_circuit_tracer(
                p, slug or Path(p).stem, scan_name, node_threshold, edge_threshold
            )
    elif hasattr(graph, "adjacency_matrix"):
        graph = _export_with_circuit_tracer(
            graph, slug or "graph", scan_name, node_threshold, edge_threshold
        )
    elif isinstance(graph, Mapping):
        graph = copy.deepcopy(dict(graph))
    else:
        raise TypeError(f"don't know how to load a graph from {type(graph)!r}")

    meta = graph["metadata"]
    if slug:
        meta["slug"] = slug
    meta.setdefault("slug", "graph")
    meta.setdefault("scan", scan_name or "open-model")
    meta.setdefault("prompt_tokens", [])
    meta.setdefault("prompt", "".join(meta["prompt_tokens"]))
    if title_prefix:
        meta["title_prefix"] = title_prefix
    graph.setdefault("qParams", {})
    q = graph["qParams"]
    q.setdefault("pinnedIds", [])
    q.setdefault("supernodes", [])
    q.setdefault("linkType", "both")
    q.setdefault("clickedId", "")
    q.setdefault("sg_pos", "")

    for n in graph["nodes"]:
        # The frontend keys nodes by `jsNodeId`. circuit-tracer writes a constant
        # reverse_ctx_idx there, so the same feature at two positions would
        # collide. node_id (layer_feature_pos) is unique - use it everywhere.
        n["jsNodeId"] = n["node_id"]
        n["isLogit"] = n.get("feature_type") == "logit"
        n.setdefault("clerp", "")
    return graph


def _export_with_circuit_tracer(graph, slug, scan_name, node_threshold, edge_threshold):
    try:
        from circuit_tracer.utils.create_graph_files import create_graph_files
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install circuit-tracer to export raw graphs") from e
    with tempfile.TemporaryDirectory() as d:
        create_graph_files(
            graph_or_path=graph,
            slug=slug,
            output_path=d,
            scan_name=scan_name,
            node_threshold=node_threshold,
            edge_threshold=edge_threshold,
        )
        return json.loads((Path(d) / f"{slug}.json").read_text())


def feature_nodes(graph: dict, pos: int | None = None) -> list[dict]:
    """Transcoder-feature nodes of a loaded graph (optionally at one position),
    most influential first.

    circuit-tracer's ``influence`` is a *cumulative* score: features are ranked by influence on the output and each gets the
    share of total influence covered up to and including it. So the **smallest** value is the **strongest** feature."""
    out = [
        n
        for n in graph["nodes"]
        if n["feature_type"] == "cross layer transcoder" and (pos is None or n["ctx_idx"] == pos)
    ]
    return sorted(out, key=lambda n: float("inf") if n.get("influence") is None else n["influence"])


def label_nodes(
    graph: dict,
    labeler: Callable[[int, int], tuple[str, Sequence[str], Sequence[str]] | str | None],
    *,
    overwrite: bool = False,
) -> dict:
    """Attach human-readable labels / token predictions to feature nodes.

    ``labeler(layer, feature_index)`` returns either a ``str`` (the label) or
    ``(label, top_tokens, bottom_tokens)``. The label is what the graph shows
    on hover; top/bottom tokens fill the "Token Predictions" panel. Typical
    labelers: top J-lens tokens of the feature's decoder vector (see the
    notebook), or Neuronpedia auto-interp strings.
    """
    feats: dict[str, dict] = graph.setdefault("_features", {})
    for n in graph["nodes"]:
        if n["feature_type"] != "cross layer transcoder":
            continue
        layer, idx = int(n["layer"]), int(n["node_id"].split("_")[1])
        res = labeler(layer, idx)
        if res is None:
            continue
        label, top, bottom = (res, [], []) if isinstance(res, str) else res
        if overwrite or not n.get("clerp"):
            n["clerp"] = label
        feats[str(n["feature"])] = {
            "top_logits": list(top),
            "bottom_logits": list(bottom),
            "examples_quantiles": [],
            "statistics": {},
        }
    return graph


def _window(example: dict, peak: float, before: int = 28, after: int = 14) -> dict:
    """Keep only the text around the activating token (some repos ship very long examples) and scale activations to 0..1."""
    i = example.get("train_token_ind", 0)
    a, b = max(0, i - before), i + after + 1
    return {**example, "tokens": example["tokens"][a:b], "train_token_ind": i - a,
            "tokens_acts_list": [round(x / peak, 3) for x in example["tokens_acts_list"][a:b]]}   # rounded: smaller pages


def _example_groups(d: dict, peak: float) -> list[dict]:
    """The example sections of the feature panel.

    Gemma-2 (and Qwen) repos ship real activation-range groups - "Top 1%", "Subsample interval 8..1", "Bottom 1%" - and all of
    them are kept. Gemma-3 repos ship **only** the top examples (one group of ~50): it is split into strongest / middle /
    weakest *of those top ones*, named accordingly, because no lower-activation data exists for them."""
    groups = [q for q in d.get("examples_quantiles", []) if q.get("examples")]
    if len(groups) > 1:
        return [{**q, "quantile_name": "Top Activations" if i == 0 else q.get("quantile_name", ""),
                 "examples": [_window(e, peak) for e in q["examples"][:10]]} for i, q in enumerate(groups)]
    if not groups:
        return []
    ex = sorted(groups[0]["examples"], key=lambda e: -max(e["tokens_acts_list"], default=0))
    parts = [("Top Activations", ex[:12])]
    if len(ex) >= 30:
        mid = len(ex) // 2
        parts += [(f"Middle of the top {len(ex)} (this repo has no subsample intervals)", ex[mid - 5: mid + 5]),
                  (f"Weakest of the top {len(ex)} (this repo has no bottom activations)", ex[-10:])]
    return [{"quantile_name": name, "examples": [_window(e, peak) for e in part]} for name, part in parts]


def _judge_feature(d: dict, late: bool, outputs: set) -> tuple[str, float, list]:
    """Name a feature only when its data supports it. Returns (label, quality 0..1, words used for grouping).

    Evidence, from the repo's top-activating examples: the *activating token* repeats; or a word repeats in the *surrounding
    text*; or (late layers) its output logits agree on a word / contain an answer of this graph. Otherwise: 'unclear'."""
    from collections import Counter
    examples = (d.get("examples_quantiles") or [{}])[0].get("examples", [])[:12]
    raw, act, ctx, shown = [], Counter(), Counter(), {}
    for e in examples:
        i = e.get("train_token_ind", 0)
        if not 0 <= i < len(e["tokens"]):
            continue
        raw.append(e["tokens"][i].strip().lower())
        for k, w in _words([e["tokens"][i]]):
            act[k] += 1; shown.setdefault(k, Counter())[w] += 1
        seen: dict = {}
        for k, w in _words(e["tokens"][max(0, i - 10): i + 4]):
            seen.setdefault(k, w)
        for k, w in seen.items():
            ctx[k] += 1; shown.setdefault(k, Counter())[w] += 1
    n = max(len(raw), 1)
    if raw and sum(bool(_SPECIAL_TEXT.match(t)) for t in raw) >= .5 * n:     # fires on <bos> & co: says nothing
        return "start-of-text", .1, []
    promoted = [(k, w) for k, w in _words(d.get("top_logits", [])[:8]) if w.isascii()]
    out = Counter(k for k, _ in promoted)
    name = lambda k: shown[k].most_common(1)[0][0] if k in shown else next(w for kk, w in promoted if kk == k)
    shared = [[k, name(k)] for k, c in ctx.most_common(4) if c >= max(4, .5 * n)]
    if late and promoted:
        hit = next((k for k, _ in promoted if k in outputs), None) or next((k for k, c in out.most_common(1) if c >= 3), None)
        if hit:
            w = next(w for k, w in promoted if k == hit)
            return f"say \u201c{w}\u201d", 1.0, [[hit, w]] + shared
    if act and act.most_common(1)[0][1] >= max(3, .4 * n):
        k = act.most_common(1)[0][0]
        return name(k), 1.0, [[k, name(k)]] + shared
    if shared:
        return f"{shared[0][1]} (context)", .8, shared
    if raw and sum(t.isdigit() for t in raw) >= .6 * n:
        return "numbers", .7, [["numb", "numbers"]]
    if raw and sum(not any(c.isalnum() for c in t) for t in raw) >= .6 * n:
        return "punctuation", .3, []
    if raw and Counter(raw).most_common(1)[0][1] >= .5 * n:
        return f"\u201c{Counter(raw).most_common(1)[0][0]}\u201d (grammar)", .4, []
    if late and out and out.most_common(1)[0][1] >= 2:
        k = out.most_common(1)[0][0]; w = next(w for kk, w in promoted if kk == k)
        return f"say \u201c{w}\u201d?", .5, [[k, w]]
    return "unclear", .15, []


def fetch_feature_examples(graph: dict, repo: str, max_features: int = 150, workers: int = 16, quiet: bool = False) -> int:
    """Attach the transcoder authors' *top-activating text examples* and output logits to every feature in the graph.

    Open transcoder repos ship `features/index.json.gz` + `features/layer_N.bin`: one zlib/gzip-compressed JSON blob per feature,
    addressed by byte range. We fetch just the blobs for the (at most `max_features`, most influential) features in this graph
    with HTTP Range requests (~10 KB each) and embed them, so the viewer's "top activations" panel works offline afterwards.
    Returns the number of features filled; silently returns 0 if the repo has no feature data or there is no network."""
    import gzip, struct, zlib
    from concurrent.futures import ThreadPoolExecutor
    parts = repo.replace("//", "/").strip("/").split("/")          # "org/name" or "org/name/sub/folder" (Gemma-3 repos)
    sub = "/".join(parts[2:])
    base = f"https://huggingface.co/{'/'.join(parts[:2])}/resolve/main/{sub + '/' if sub else ''}features/"

    def get(url, rng=None):
        req = urllib.request.Request(url, headers={"User-Agent": "llmscope", **({"Range": rng} if rng else {})})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    try:
        index = json.loads(gzip.decompress(get(base + "index.json.gz")))
    except Exception as e:
        if not quiet:
            print(f"(no feature examples for {repo}: {type(e).__name__})")
        return 0
    feats = graph.setdefault("_features", {})
    want, seen = [], set()
    for n in feature_nodes(graph):
        key = (int(n["layer"]), int(n["node_id"].split("_")[1]))
        if key not in seen and str(n["feature"]) not in {k for k, v in feats.items() if v.get("examples_quantiles")}:
            seen.add(key); want.append((n, key))
        if len(want) >= max_features:
            break

    def one(item):
        n, (layer, idx) = item
        e = index.get(str(layer))
        if not e or idx + 1 >= len(e["offsets"]):
            return None
        o = e["offsets"]
        try:
            b = get(base + e["filename"], f"bytes={o[idx]}-{o[idx + 1]}")
            ln = struct.unpack("<I", b[:4])[0]
            return n, json.loads(zlib.decompress(b[4:4 + ln], 47))
        except Exception:
            return None

    logit_layers = [int(x["layer"]) for x in graph["nodes"] if x["feature_type"] == "logit"]
    n_layers = (max(logit_layers) - 1) if logit_layers else max([int(x["layer"]) for x in feature_nodes(graph)] or [1])
    outputs = {k for x in graph["nodes"] if x["feature_type"] == "logit" and x.get("clerp", "").count('"') >= 2
               for k, _ in _words([x["clerp"].split('"')[1]])}
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(one, want):
            if not res:
                continue
            n, d = res
            prev = feats.get(str(n["feature"]), {})
            jl = [t for t in prev.get("top_logits", [])]
            top = list(d.get("top_logits", []))
            # promoted tokens (dataset-measured) first, then what the J-lens reads off the decoder
            peak = float(d.get("act_max") or 0) or max([a for q in d.get("examples_quantiles", []) for e in q.get("examples", []) for a in e["tokens_acts_list"]] or [1.0]) or 1.0
            feats[str(n["feature"])] = {
                "top_logits": top + (["\u2016 J-lens:"] + jl if jl else []),
                "bottom_logits": list(d.get("bottom_logits", [])),
                "examples_quantiles": _example_groups(d, peak),
                "act_min": 0, "act_max": 1.4, "statistics": {},
            }
            label, quality, words = _judge_feature(d, int(n["layer"]) >= 0.6 * n_layers, outputs)
            feats[str(n["feature"])].update(quality=quality, words=words, label=label)
            done += 1
    for n in graph["nodes"]:          # the same feature can sit on several tokens: label every occurrence
        lab = feats.get(str(n["feature"]), {}).get("label") if n["feature_type"] == "cross layer transcoder" else None
        if lab:
            n["clerp"] = lab
    if not quiet:
        print(f"feature examples: {done}/{len(want)} features filled from {repo}")
    return done


def set_supernodes(graph: dict, groups: Mapping[str, Iterable[Any]], *, pin_members: bool = True) -> dict:
    """Define supernodes. Members may be node ids (``"20_15589_10"``) or
    ``(layer, pos, feature_idx)`` tuples (circuit-tracer's ``Feature``)."""
    existing = {n["node_id"] for n in graph["nodes"]}
    sn = []
    for name, members in groups.items():
        ids = []
        for m in members:
            nid = m if isinstance(m, str) else f"{m[0]}_{m[2]}_{m[1]}"
            if nid in existing:
                ids.append(nid)
        if ids:
            sn.append([name, *dict.fromkeys(ids)])
            if pin_members:
                pin(graph, ids)
    graph["qParams"]["supernodes"] = sn
    return graph


_STOP = set("""the a an of is are was were be been to and or in on at for with by from that this these those it its as not but if then
than so we you he she they his her their our your my me him them who what which when where how all any can will would could should may
might has have had do does did one two also more most some such no yes up out into over about after before between there here new
http https www com""".split())


_SPECIAL_TEXT = re.compile(r"^\s*<\|?[^<>]*\|?>\s*$")        # <bos>, <eos>, <start_of_turn>, <|im_start|> ...


def _words(tokens: Iterable[str]) -> list[tuple[str, str]]:
    """(key, display) pairs for the content words in a token list. The key is a 4-letter prefix, so that
    'Texas' / 'Texans' / 'TEXAS' (or 'capital' / 'capitals') count as the same concept."""
    out = []
    for t in tokens:
        if _SPECIAL_TEXT.match(t):
            continue
        w = t.strip().strip(".,;:!?\"'()[]{}<>-_*#$/\\|=+\u201c\u201d\u2019")
        if not w or w.lower() in _STOP or re.search(r"[a-z][A-Z]", w):      # skip code identifiers like addPreferredGap
            continue
        if w.isdigit() or (w.isalpha() and len(w) >= 3):
            out.append((w.lower()[:4], w))
    return out


def auto_supernodes(graph: dict, max_features: int = 40, min_size: int = 2, pin_members: bool = True,
                    nodes: list | None = None) -> dict:
    """Group related features into supernodes automatically, the way the paper's authors do by hand:

    * only features on the **same token** are grouped;
    * features are grouped when they share a word they fire on or stand for (from the top-activating examples and output logits);
    * on the **last** token, where the answer is produced, late-layer features are described by what they push the model to
      say, and their groups are named ``say X``.

    This is a heuristic: names are prefixed with ``\u2248`` to mark them as automatic. Check each group against the examples
    panel, and edit in the viewer (hold G and click nodes to group/ungroup; click a label to rename)."""
    feats = graph.get("_features", {})
    logit_nodes = [x for x in graph["nodes"] if x["feature_type"] == "logit"]
    nodes = feature_nodes(graph)[:max_features] if nodes is None else nodes
    if not nodes:
        return graph
    n_layers = (max(int(x["layer"]) for x in logit_nodes) - 1) if logit_nodes else max(int(x["layer"]) for x in nodes)
    last_pos = max((x["ctx_idx"] for x in logit_nodes), default=len(graph["metadata"].get("prompt_tokens", [])) - 1)
    outputs = {k for x in logit_nodes for k, _ in _words([x.get("clerp", "").split('"')[1]] if x.get("clerp", "").count('"') >= 2 else [])}

    def describe(node):
        d = feats.get(str(node["feature"]), {})
        if "words" in d:                                      # judged from the examples; empty = unclear, do not group
            return [(k, w) for k, w in d["words"]]
        top = list(d.get("top_logits", []))
        marker = next((i for i, t in enumerate(top) if "J-lens" in t), None)
        promoted = _words((top if marker is None else top[:marker])[:6])
        fires = []
        for q in d.get("examples_quantiles", [])[:1]:
            for ex in q.get("examples", [])[:10]:
                i = ex.get("train_token_ind", 0)
                if 0 <= i < len(ex["tokens"]):
                    fires += _words([ex["tokens"][i]])
        if node["ctx_idx"] == last_pos and int(node["layer"]) >= 0.7 * n_layers and promoted:
            return promoted                                   # an output feature: what matters is what it makes the model say
        return fires + (promoted if int(node["layer"]) >= 0.4 * n_layers else [])

    clusters: list[dict] = []
    for node in nodes:                                    # most influential first: they seed (and name) the groups
        words = describe(node)
        if not words:
            continue
        counts: dict[str, int] = {}
        for k, _ in words:
            counts[k] = counts.get(k, 0) + 1
        keys = set(sorted(counts, key=lambda k: -counts[k])[:5])
        for c in clusters:
            if c["pos"] == node["ctx_idx"] and keys & c["keys"]:
                c["members"].append(node); c["words"].append(words)
                break
        else:
            clusters.append({"pos": node["ctx_idx"], "keys": keys, "members": [node], "words": [words]})

    groups: dict[str, list[str]] = {}
    toks = graph["metadata"].get("prompt_tokens", [])
    for c in clusters:
        if len(c["members"]) < min_size:
            continue
        # name: the word most members have in common (preferring one the model might actually output)
        support: dict[str, int] = {}
        shown: dict[str, dict[str, int]] = {}
        for words in c["words"]:
            for k in {k for k, _ in words}:
                support[k] = support.get(k, 0) + 1
            for k, w in words:
                shown.setdefault(k, {})[w] = shown.setdefault(k, {}).get(w, 0) + 1
        says = c["pos"] == last_pos and any(int(x["layer"]) >= 0.6 * n_layers for x in c["members"])
        best = max(support, key=lambda k: (k.isascii(), support[k], k in c["keys"], says and k in outputs, sum(shown[k].values())))
        word = max(shown[best], key=shown[best].get)
        name = f"\u2248 say {word}" if says else f"\u2248 {word}"
        if name in groups:
            name = f"{name} @ {toks[c['pos']].strip() if c['pos'] < len(toks) else c['pos']}"
        while name in groups:
            name += "'"
        groups[name] = [x["node_id"] for x in c["members"]]
    if groups:
        set_supernodes(graph, groups, pin_members=pin_members)
    return graph


def simplify(graph: dict, max_nodes: int = 30, per_node: int = 5, quiet: bool = False, roots: Sequence[str] | None = None) -> dict:
    """Make the subgraph readable: start at the answer and follow only the **strongest links backwards**, keeping features
    whose meaning is reasonably clear (see their examples), then group them. Everything kept is connected by a direct link.

    This hides most of the graph from the *subgraph panel* (the link graph still shows all of it). The printed 'unexplained'
    share says how much of the answer the features do not account for - the higher it is, the less the picture can tell you."""
    import heapq
    from collections import defaultdict
    by_id = {n["node_id"]: n for n in graph["nodes"]}
    feats = graph.get("_features", {})
    total, error, incoming = defaultdict(float), defaultdict(float), defaultdict(list)
    for e in graph["links"]:
        src, w = by_id.get(e["source"]), abs(e["weight"])
        if src is None or e["target"] not in by_id:
            continue
        total[e["target"]] += w
        if "error" in src["feature_type"]:
            error[e["target"]] += w
        else:
            incoming[e["target"]].append((w, e["source"]))
    logits = sorted((n for n in graph["nodes"] if n["feature_type"] == "logit"), key=lambda n: -n.get("token_prob", 0))
    if not logits:
        return graph
    root = next((n for n in logits if n.get("is_target_logit")), logits[0])["node_id"]

    tokens = graph["metadata"].get("prompt_tokens", [])

    def quality(nid):
        n = by_id[nid]
        special = n["ctx_idx"] < len(tokens) and bool(_SPECIAL_TEXT.match(tokens[n["ctx_idx"]]))
        if n["feature_type"] == "embedding":
            return 0.0 if special else .55                  # never show <bos> / turn markers in the subgraph
        if n["ctx_idx"] == 0 and special:
            return 0.0
        return feats.get(str(n["feature"]), {}).get("quality", .15)

    roots = [r for r in (roots or [root]) if r in by_id] or [root]
    root = roots[-1]
    queue, chosen, skipped = [(-1.0, r) for r in roots], [], set()
    heapq.heapify(queue)
    while queue and len(chosen) < max_nodes:
        score, nid = heapq.heappop(queue)
        if nid in chosen:
            continue
        chosen.append(nid)
        cands = []
        for w, src in incoming[nid]:
            if quality(src) < .3:
                skipped.add(src)
                continue
            cands.append((w / total[nid] * quality(src), src))
        for strength, src in sorted(cands, reverse=True)[:per_node]:
            heapq.heappush(queue, (score * strength, src))
    graph["qParams"]["pinnedIds"], graph["qParams"]["supernodes"] = list(chosen), []
    graph["_simplified"] = True
    auto_supernodes(graph, nodes=[by_id[i] for i in chosen if by_id[i]["feature_type"] == "cross layer transcoder"],
                    pin_members=False)
    if not quiet:
        share = error[root] / total[root] if total[root] else 0.0
        inner = [error[i] / total[i] for i in chosen if total[i]]
        top = feature_nodes(graph)[:40]
        unclear = sum(feats.get(str(n["feature"]), {}).get("quality", .15) < .3 for n in top)
        print(f"readable subgraph: {len(chosen)} nodes | unclear among the 40 strongest features: {unclear} | "
              f"unexplained (error nodes): {share:.0%} of the answer's direct input, {sum(inner) / max(len(inner), 1):.0%} on average along the path")
    return graph


def token_influence(graph: dict, logit_id: str | None = None) -> tuple[dict[int, float], float]:
    """How much of one output token traces back to each **input token** of the prompt.

    Starting at the output, each node's share is passed to its inputs in proportion to the size of their links, until it lands
    on a token embedding or an error node. Returns ({token position: share}, unexplained share); together they add up to ~1.
    (Computed on the pruned graph, ignores the sign of links.)"""
    from collections import defaultdict
    by_id = {n["node_id"]: n for n in graph["nodes"]}
    if logit_id is None:
        logits = sorted((n for n in graph["nodes"] if n["feature_type"] == "logit"), key=lambda n: -n.get("token_prob", 0))
        logit_id = next((n for n in logits if n.get("is_target_logit")), logits[0])["node_id"]
    total, incoming = defaultdict(float), defaultdict(list)
    for e in graph["links"]:
        if e["source"] in by_id and e["target"] in by_id:
            total[e["target"]] += abs(e["weight"])
            incoming[e["target"]].append((abs(e["weight"]), e["source"]))

    def depth(n):
        return 10 ** 6 if n["feature_type"] == "logit" else -1 if n["feature_type"] == "embedding" else int(n["layer"])

    mass, per_token, unexplained = defaultdict(float), defaultdict(float), 0.0
    mass[logit_id] = 1.0
    for n in sorted(graph["nodes"], key=depth, reverse=True):          # links only go upwards, so one pass is enough
        nid = n["node_id"]
        m = mass.get(nid, 0.0)
        if not m:
            continue
        if n["feature_type"] == "embedding":
            per_token[n["ctx_idx"]] += m
        elif "error" in n["feature_type"] or not total[nid]:
            unexplained += m
        else:
            for w, src in incoming[nid]:
                mass[src] += m * w / total[nid]
    return dict(per_token), unexplained


def merge_graphs(graphs: Sequence[dict], token_ids: Sequence[int], slug: str = "sequence", other_logits: int = 2) -> dict:
    """One graph showing several consecutive output tokens.

    `graphs[k]` explains `token_ids[k]` and its prompt is a prefix of the next one's. A language model is causal, so the features
    and links on earlier tokens are the same in every one of these graphs and can be overlaid; each step adds its own column and
    output node. Where two graphs kept the same link, the first is used; each graph was pruned separately."""
    nodes: dict[str, dict] = {}
    links: dict[tuple, dict] = {}
    feats: dict[str, dict] = {}
    roots = []
    for g, tok in zip(graphs, token_ids):
        logits = sorted((n for n in g["nodes"] if n["feature_type"] == "logit"), key=lambda n: -n.get("token_prob", 0))
        chosen = [n for n in logits if n["node_id"].split("_")[1] == str(tok)] or logits[:1]
        keep = {n["node_id"] for n in chosen[:1] + [n for n in logits if n not in chosen][:other_logits]}
        roots += [n["node_id"] for n in chosen[:1]]
        for n in g["nodes"]:
            if n["feature_type"] == "logit" and n["node_id"] not in keep:
                continue
            old = nodes.get(n["node_id"])
            if old is None:
                nodes[n["node_id"]] = dict(n, is_target_logit=n["node_id"] in roots)
            elif n.get("influence") is not None:
                old["influence"] = min(old.get("influence") if old.get("influence") is not None else 1.0, n["influence"])
        for e in g["links"]:
            links.setdefault((e["source"], e["target"]), dict(e))
        feats.update(g.get("_features", {}))
    last = graphs[-1]
    meta = dict(last["metadata"], slug=slug, title_prefix=f"{len(graphs)} tokens:")
    merged = {"metadata": meta, "qParams": {"pinnedIds": [], "supernodes": [], "linkType": "both", "clickedId": "", "sg_pos": ""},
              "nodes": list(nodes.values()), "links": [e for e in links.values() if e["source"] in nodes and e["target"] in nodes],
              "_features": feats, "_roots": roots}
    return merged


def pin(graph: dict, node_ids: Iterable[str]) -> dict:
    """Pin nodes into the subgraph panel (the lower-left view)."""
    pinned = graph["qParams"]["pinnedIds"]
    for nid in node_ids:
        if nid not in pinned:
            pinned.append(nid)
    return graph


def _auto_pin(graph: dict, n: int) -> None:
    """Default subgraph: the n most influential features, the 3 likeliest output logits, and the embeddings of the tokens
    those features sit on (pinning every logit and every embedding, as before, crushes the subgraph)."""
    q = graph["qParams"]
    if n <= 0 or graph.get("_simplified"):      # simplify() already chose exactly what to show
        return
    grouped = {i for sn in q["supernodes"] for i in sn[1:]}
    logits = sorted((x for x in graph["nodes"] if x["feature_type"] == "logit"), key=lambda x: -x.get("token_prob", 0))
    if grouped:     # like the paper's figures: supernodes, the likeliest output, and at most a few strong ungrouped features
        extra = [x for x in feature_nodes(graph)[:n] if x["node_id"] not in grouped][:3] + logits[:1]
    else:
        feats = feature_nodes(graph)[:n]
        pos = {f["ctx_idx"] for f in feats}
        extra = feats + logits[:1] + [x for x in graph["nodes"] if x["feature_type"] == "embedding" and x["ctx_idx"] in pos][:8]
    q["pinnedIds"] = list(dict.fromkeys(list(q["pinnedIds"]) + [x["node_id"] for x in extra]))


# --------------------------------------------------------------------------- #
# Page assembly
# --------------------------------------------------------------------------- #
def _read(p: Path, rel: str | None = None) -> str:
    text = p.read_text(encoding="utf-8")
    for fname, old, new in _PATCHES:
        if rel == fname:
            if old not in text:
                raise RuntimeError(
                    f"agviz: frontend changed upstream ({fname}); pin FRONTEND_COMMIT={FRONTEND_COMMIT}"
                )
            text = text.replace(old, new)
    return text


def _safe_script(js: str) -> str:
    return js.replace("</script", "<\\/script")


_SPECIAL_TOKEN = re.compile(r"^<\|?[^<>]*\|?>$")


def _drop_bos(graph: dict) -> None:
    """Remove the leading special token (<bos>, <|endoftext|>) from the *view*: its column, nodes and edges.
    The model still receives it (it was trained with it, and attribution already ignores features at that position);
    this only declutters the picture. Edge percentages shown are relative to the remaining inputs."""
    toks = graph["metadata"].get("prompt_tokens") or []
    if not toks or not _SPECIAL_TOKEN.match(toks[0]):
        return
    gone = {n["node_id"] for n in graph["nodes"] if n["ctx_idx"] == 0 and n["feature_type"] != "logit"}
    graph["nodes"] = [n for n in graph["nodes"] if n["node_id"] not in gone]
    graph["links"] = [e for e in graph["links"] if e["source"] not in gone and e["target"] not in gone]
    q = graph["qParams"]
    q["pinnedIds"] = [i for i in q["pinnedIds"] if i not in gone]
    q["supernodes"] = [[sn[0], *kept] for sn in q["supernodes"] if (kept := [i for i in sn[1:] if i not in gone])]
    graph["metadata"]["prompt"] = graph["metadata"].get("prompt", "").removeprefix(toks[0])


def page_html(graphs: Sequence[dict] | dict, *, auto_pin: int = 10, selected: str | None = None, hide_bos: bool = True) -> str:
    """Build the self-contained HTML page for one or more loaded graphs."""
    install_viewer(quiet=True)
    if isinstance(graphs, dict):
        graphs = [graphs]
    graphs = [copy.deepcopy(g) for g in graphs]
    for g in graphs:
        if hide_bos:
            _drop_bos(g)
        _auto_pin(g, auto_pin)

    repo, libs = CACHE / "frontend", CACHE / "lib"
    store = {"graphs": {}, "features": {}, "meta": []}
    for g in graphs:
        m = g["metadata"]
        feats = g.pop("_features", {})
        store["graphs"][m["slug"]] = g
        for fidx, f in feats.items():
            store["features"][f'{m["scan"]}/{fidx}'] = f
        store["meta"].append(
            {
                "slug": m["slug"],
                "scan": m["scan"],
                "prompt": m["prompt"],
                "title_prefix": m.get("title_prefix", ""),
            }
        )
    store["selected"] = selected or store["meta"][0]["slug"]

    css = "\n".join(_read(repo / f, f) for f in _CSS_ORDER)
    libs_js = "\n".join(f"<script>{_safe_script(_read(libs / n))}</script>" for n in LIBS)
    app_js = "\n".join(_safe_script(_read(repo / f, f)) for f in _JS_ORDER)
    data = _safe_script(json.dumps(store))

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=1000, initial-scale=1">
<title>Attribution graph</title>
<style>{css}
html, body {{ height: 100%; margin: 0; overflow: hidden; background: #FAFAFA; }}
body {{ padding: 4px 24px 6px; box-sizing: border-box; display: flex; flex-direction: column; }}
.nav {{ flex: 0 0 auto; height: 24px; margin-bottom: 2px; }}
.nav select {{ max-width: 60%; margin: 0; font-size: 12px; padding: 2px 28px 2px 6px; background-color: #FAFAFA; }}
.cg {{ flex: 1 1 0; min-height: 0; }}      /* the viewer fills exactly the height that is left: one screen, no page scroll */
.cg .feature-example-logits {{ background: #FAFAFA !important; outline-color: #FAFAFA !important; }}
</style></head>
<body>
<div class="tooltip tooltip-hidden"></div>
<div class="nav"></div>
<div class="cg"></div>
<script>
// Sandboxed notebook iframes may deny localStorage; fall back to memory.
try {{ window.localStorage.getItem('agviz'); }} catch (e) {{
  var __mem = {{}};
  Object.defineProperty(window, 'localStorage', {{ value: {{
    getItem: k => (k in __mem ? __mem[k] : null),
    setItem: (k, v) => {{ __mem[k] = String(v); }},
    removeItem: k => {{ delete __mem[k]; }},
  }} }});
}}
window.__AGVIZ = {data};
</script>
{libs_js}
<script>{app_js}</script>
<script>
(function () {{
  var A = window.__AGVIZ;
  // Serve every file the frontend asks for from the embedded store.
  util.getFile = async function (path) {{
    if (path === '/data/graph-metadata.json') return {{ graphs: A.meta }};
    var m = path.match(/^\\/graph_data\\/(.+)\\.json$/);
    if (m && A.graphs[m[1]]) return JSON.parse(JSON.stringify(A.graphs[m[1]]));
    m = path.match(/^\\/features\\/(.+)\\/(-?\\d+)\\.json$/);
    if (m && A.features[m[1] + '/' + m[2]]) return JSON.parse(JSON.stringify(A.features[m[1] + '/' + m[2]]));
    throw new Error('agviz: nothing embedded for ' + path);
  }};

  window.init = async function () {{
    var graphs = A.meta;
    window.visState = {{ slug: A.selected, clickedId: undefined, isGridsnap: '' }};
    var selectSel = d3.select('.nav').html('').append('select.graph-prompt-select')
      .on('change', function () {{ visState.slug = this.value; visState.clickedId = undefined; render(); }});
    selectSel.appendMany('option', graphs)
      .text(d => (d.title_prefix ? d.title_prefix + ' ' : '') + d.prompt.replace(/\\n/g, ' \\u23ce '))
      .attr('value', d => d.slug)
      .property('selected', d => d.slug === visState.slug);
    function render() {{
      d3.select('.cg').html('');
      initCg(d3.select('.cg'), visState.slug, {{ clickedId: visState.clickedId, clickedIdCb: function () {{}}, isGridsnap: '' }});
      var meta = graphs.find(g => g.slug == visState.slug);
      if (meta) selectSel.at({{ title: meta.prompt }});
    }}
    render();
    // the frontend measures its container once: re-draw when the window size changes (e.g. fullscreen)
    var w0 = innerWidth, h0 = innerHeight, t0;
    addEventListener('resize', function () {{
      clearTimeout(t0);
      t0 = setTimeout(function () {{
        if (Math.abs(innerWidth - w0) > 40 || Math.abs(innerHeight - h0) > 40) {{ w0 = innerWidth; h0 = innerHeight; render(); }}
      }}, 400);
    }});
  }};
  window.init();
}})();
</script>
</body></html>"""


def show(
    *graphs: Any,
    height: int | None = None,
    auto_pin: int = 10,
    hide_bos: bool = True,
    slug: str | None = None,
    **load_kwargs: Any,
):
    """Display one or more graphs inline.

    Each item may be anything ``load_graph`` accepts. Extra keyword arguments
    (``node_threshold``, ``edge_threshold``, ``scan_name``...) go to ``load_graph``
    for raw circuit-tracer graphs. ``auto_pin`` pins that many top-influence
    features if you have not pinned/grouped anything yourself.

    UI cheat-sheet: click = inspect a node; Ctrl/Cmd-click = pin it to the
    subgraph; hold G and click pinned nodes, then release, to group a supernode.
    """
    import uuid
    from IPython.display import HTML

    loaded = [
        load_graph(g, slug=slug if len(graphs) == 1 else None, **load_kwargs) for g in graphs
    ]
    page = page_html(loaded, auto_pin=auto_pin, hide_bos=hide_bos)
    fid = "llmscope-" + uuid.uuid4().hex[:8]
    css = "padding:4px 10px;margin:0 6px 6px 0;border:1px solid #bbb;border-radius:4px;background:#f6f6f6;color:#222;cursor:pointer;font:13px sans-serif"
    tab = f"(function(){{var f=document.getElementById('{fid}');window.open(window.URL.createObjectURL(new window.Blob([f.srcdoc],{{type:'text/html'}})),'_blank')}})()"
    bar = (
        f'<div><button style="{css}" onclick="{tab}">&#x2197; Open in new tab</button>'
        '<span style="font:12px sans-serif;color:#666">If the button is blocked: '
        'llmscope.save("graph.html", graph) writes a file you can open in any browser.</span></div>'
    )
    # height=None: fit the screen (screen height minus browser + notebook toolbars and this button bar)
    fit = "" if height else "this.style.height=Math.max(460,Math.min(1200,window.screen.availHeight-290))+'px'"
    return HTML(
        bar + f'<iframe id="{fid}" onload="{fit}" style="display:block;width:100%;height:{height or 720}px;border:1px solid #ddd;box-sizing:border-box" '
        f'srcdoc="{_html.escape(page)}"></iframe>'
    )


def save(path: str | os.PathLike, *graphs: Any, **kwargs: Any) -> str:
    """Write a standalone .html file (open it in any browser, share it, or
    download it from Colab)."""
    loaded = [load_graph(g) for g in graphs]
    Path(path).write_text(page_html(loaded, **kwargs), encoding="utf-8")
    return str(path)


# =============================================================================================== Scope
class _LazyTorch:
    """`torch` imported on first use, so `import llmscope` (and the viewer) never needs it."""
    def __getattr__(self, name):
        import torch as _t
        return getattr(_t, name)


torch = _LazyTorch()


def _no_grad(fn):
    import functools
    @functools.wraps(fn)
    def wrapper(*a, **k):
        import torch as _t
        with _t.no_grad():
            return fn(*a, **k)
    return wrapper


class _Tools:
    """Model-agnostic analysis tools (need only the HF model; the J-lens is optional)."""

    # ------------------------------------------------------------------ causal tracing
    @_no_grad
    def patch_heatmap(self, clean: str, corrupt: str, target: str, foil: str | None = None,
                      layers: Sequence[int] | None = None):
        """Activation patching / causal tracing. Run the *corrupt* prompt, but overwrite the residual stream at one
        (layer, position) at a time with its value from the *clean* run. Returns a DataFrame [layer x position] of
        **recovery**: 0 = no help, 1 = restores the clean model's (target - foil) logit difference.

        `clean` and `corrupt` must tokenize to the same length (e.g. swap one single-token word)."""
        import pandas as pd
        ids_c, ids_x = self.ids(clean), self.ids(corrupt)
        assert ids_c.shape == ids_x.shape, "clean/corrupt prompts must have the same number of tokens"
        t = self.tid(target.strip()) if self.tid(target.strip()) is not None else self.tid(target, space=False)
        f = None if foil is None else (self.tid(foil.strip()) if self.tid(foil.strip()) is not None else self.tid(foil, space=False))
        def metric(lg):
            return float(lg[t] - (lg[f] if f is not None else lg.logsumexp(-1)))
        layers = list(layers) if layers is not None else list(range(self.model.n_layers - 1))
        res = self.residuals(ids_c, layers)
        m_clean, m_corrupt = metric(self.next_logits(ids_c)), metric(self.next_logits(ids_x))
        T = ids_x.shape[1]
        out = pd.DataFrame(index=layers, columns=[f"{p}:{self.dec(int(ids_x[0, p])).strip()}" for p in range(T)], dtype=float)
        for l in layers:
            for p in range(T):
                def fn(h, layer, pos, l=l, p=p):
                    o = h.clone(); o[:, p] = res[l][p].to(h.dtype); return o
                with self.edit(fn, layers=[l], positions=[p]):
                    m = metric(self.next_logits(ids_x))
                out.iloc[layers.index(l), p] = (m - m_corrupt) / (m_clean - m_corrupt + 1e-9)
        out.attrs.update(clean_metric=m_clean, corrupt_metric=m_corrupt)
        return out

    @staticmethod
    def plot_patch(df, title="activation patching: recovery of the clean answer"):
        import matplotlib.pyplot as plt
        plt.figure(figsize=(max(5, 0.55 * df.shape[1]), 4))
        plt.imshow(df.values.astype(float), origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        plt.xticks(range(df.shape[1]), df.columns, rotation=60, ha="right"); plt.yticks(range(len(df.index)), df.index)
        plt.colorbar(label="recovery"); plt.ylabel("layer"); plt.title(title); plt.tight_layout(); plt.show()

    # ------------------------------------------------------------------ direct layer attribution
    @_no_grad
    def layer_contributions(self, prompt: str, target: str, foil: str | None = None, pos: int = -1):
        """Decompose the final (target - foil) logit difference into what each block wrote to the residual stream
        (embedding + every layer), through the final norm. Approximate: ignores the final softcap/norm nonlinearity."""
        import pandas as pd
        ids = self.ids(prompt)
        t = self.tid(target.strip()); f = self.tid(foil.strip()) if foil else None
        n = self.model.n_layers
        res = self.residuals(ids, list(range(n)))
        emb = {}
        def grab(m, i, o):
            emb["e"] = o[0].detach().float()        # store only; returning None leaves the output untouched
        h = self.model._embed_tokens.register_forward_hook(grab)
        self.hf(input_ids=ids, use_cache=False); h.remove()
        stream = [emb["e"]] + [res[l] for l in range(n)]
        centre = isinstance(self.model._final_norm, torch.nn.LayerNorm)      # LayerNorm subtracts the mean; RMSNorm doesn't
        c = (lambda x: x - x.mean()) if centre else (lambda x: x)
        stream = [x for x in stream]
        final = c(stream[-1][pos])
        r = final.pow(2).mean().sqrt()
        d = self._rows(t) - (self._rows(f) if f is not None else 0)
        rows = [{"component": "embed", "contribution": float((c(stream[0][pos]) / r) @ d)}]
        for l in range(n):
            rows.append({"component": f"layer {l}", "contribution": float((c(stream[l + 1][pos] - stream[l][pos]) / r) @ d)})
        b = getattr(self.model._final_norm, "bias", None)
        if b is not None:   # LayerNorm's constant bias contributes too
            W = self._W().float().to(self.device); bd = b.float().to(self.device) @ (W[t] - (W[f] if f is not None else 0))
            rows.append({"component": "final-norm bias", "contribution": float(bd)})
        df = pd.DataFrame(rows)
        df.attrs["sum"] = float(df.contribution.sum())
        return df

    # ------------------------------------------------------------------ input saliency
    def saliency(self, prompt: str, target: str | None = None):
        """Gradient x input saliency of each prompt token for the logit of `target` (default: the model's top
        prediction). Returns a DataFrame; `.attrs['html']` holds a colour-coded rendering."""
        import pandas as pd
        ids = self.ids(prompt)
        store = {}
        def hook(m, i, o):
            e = o.detach().clone().requires_grad_(True); store["e"] = e; return e
        h = self.model._embed_tokens.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                logits = self.hf(input_ids=ids, use_cache=False).logits[0, -1].float()
                t = int(logits.argmax()) if target is None else (self.tid(target.strip()) or self.tid(target, space=False))
                logits[t].backward()
        finally:
            h.remove()
        e = store["e"]; s = (e.grad.float() * e.detach().float()).sum(-1)[0].detach()
        toks = [self.dec(int(x)) for x in ids[0]]
        df = pd.DataFrame({"token": toks, "saliency": s.cpu().numpy(), "abs": s.abs().cpu().numpy()})
        m = float(df["abs"].max()) or 1.0
        spans = "".join(
            f'<span style="background:rgba({"220,60,60" if v > 0 else "60,90,220"},{min(abs(v) / m, 1):.2f});padding:1px 2px;margin:1px;border-radius:3px">{_html.escape(tk)}</span>'
            for tk, v in zip(toks, df["saliency"]))
        df.attrs["html"] = f'<div style="font-family:monospace;line-height:2">{spans}<br><small>target: {_html.escape(self.dec(t))!r}; red supports, blue opposes</small></div>'
        return df

    # ------------------------------------------------------------------ steering vectors (CAA)
    @_no_grad
    def steering_vector(self, pos_texts: Sequence[str], neg_texts: Sequence[str], layer: int, pos: int = -1):
        """Contrastive activation addition: mean residual (at `pos`, layer `layer`) of positive minus negative texts."""
        def mean(ts):
            return torch.stack([self.residuals(self.ids(t), [layer])[layer][pos] for t in ts]).mean(0)
        return mean(pos_texts) - mean(neg_texts)

    def steer_generate(self, prompt: str, vec: torch.Tensor, layer: int, alpha: float = 1.0, n: int = 30, chat: bool = False) -> str:
        """Greedy generation with `alpha * vec` (alpha=1: the raw mean difference) added to the residual stream at `layer` on every token."""
        v = vec.to(self.device).float()
        def fn(h, l, pos):
            o = h.clone(); o[:, pos] = (h[:, pos].float() + alpha * v).to(h.dtype); return o
        with self.edit(fn, layers=[layer]):
            return self.greedy(prompt, n, chat=chat)

    # ------------------------------------------------------------------ linear probes
    @_no_grad
    def probe_layers(self, texts: Sequence[str], labels: Sequence[int], layers: Sequence[int] | None = None,
                     pos: int = -1, test_frac: float = 0.3, seed: int = 0, ridge: float = 1.0):
        """Where is a binary concept linearly decodable? Fits a ridge-regression probe per layer on the residual at `pos`
        and reports held-out accuracy (labels in {0,1})."""
        import pandas as pd
        layers = list(layers) if layers is not None else list(range(self.model.n_layers))
        y = torch.tensor(labels, dtype=torch.float32) * 2 - 1
        X = {l: [] for l in layers}
        for t in texts:
            r = self.residuals(self.ids(t), layers)
            for l in layers: X[l].append(r[l][pos].cpu())
        g = torch.Generator().manual_seed(seed); perm = torch.randperm(len(texts), generator=g)
        k = int(len(texts) * (1 - test_frac)); tr, te = perm[:k], perm[k:]
        rows = []
        for l in layers:
            A = torch.stack(X[l]).double(); mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-6; A = (A - mu) / sd
            w = torch.linalg.solve(A[tr].T @ A[tr] + ridge * torch.eye(A.shape[1], dtype=A.dtype), A[tr].T @ y[tr].double())
            acc = lambda idx: float(((A[idx] @ w > 0).float() * 2 - 1 == y[idx]).float().mean())
            rows.append({"layer": l, "train_acc": acc(tr), "test_acc": acc(te)})
        return pd.DataFrame(rows).set_index("layer")



class Scope(_Tools):
    def __init__(self, hf_model, tokenizer, lens=None, band: tuple[float, float] = (0.38, 0.92)):
        self.hf = hf_model
        self.tok = tokenizer
        import jlens
        self.model = jlens.from_hf(hf_model, tokenizer)  # freezes params, finds layers
        self.lens = lens
        n = self.model.n_layers
        lo, hi = round(band[0] * n), round(band[1] * n)
        self.band = [l for l in (lens.source_layers if lens is not None else range(n - 1)) if lo <= l <= hi]
        self.final = n - 1
        norm = self.model._final_norm
        w = norm.weight.detach().float()
        self._scale = (1.0 + w) if "gemma" in type(norm).__name__.lower() else w
        self._ln = isinstance(norm, torch.nn.LayerNorm)   # LayerNorm also subtracts the mean; RMSNorm (Gemma/Llama/Qwen) doesn't
        self._J: dict[int, torch.Tensor] = {}
        self._vec: dict[tuple[int, int], torch.Tensor] = {}

    @classmethod
    def from_pretrained(cls, name: str, lens: str | None = "auto", dtype=None, device: str | None = None, **kw):
        """Load a HF causal LM (+ a pre-fitted Jacobian lens from the hub when one exists) and wrap it."""
        import torch, transformers
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = transformers.AutoTokenizer.from_pretrained(name)
        placed = "quantization_config" in kw or "device_map" in kw       # bitsandbytes / accelerate place the weights themselves
        lm = transformers.AutoModelForCausalLM.from_pretrained(
            name, dtype=dtype or (torch.bfloat16 if device == "cuda" else torch.float32), **kw)
        lm = (lm if placed else lm.to(device)).eval()
        L = None
        if lens:
            import jlens
            f = find_lens(name) if lens == "auto" else lens
            if f:
                L = jlens.JacobianLens.from_pretrained(LENS_REPO, filename=f, revision=LENS_REV)
            else:
                print(f"no pre-fitted lens for {name}; use jlens.fit(...) or Scope(..., lens=None) for lens-free tools")
        return cls(lm, tok, L)

    # ------------------------------------------------------------------ utils
    @property
    def device(self):
        return self.model.input_device

    def _Jl(self, layer: int) -> torch.Tensor:
        if self.lens is None:
            raise RuntimeError("this method needs a Jacobian lens: Scope(model, tok, lens) or Scope.from_pretrained(..., lens='auto')")
        if layer not in self._J:
            self._J[layer] = self.lens.jacobians[layer].to(self.device, torch.float32)
        return self._J[layer]

    def _W(self):
        return self.model._lm_head.weight

    def _rows(self, token_ids):
        """Unembedding rows as the final norm sees them: scaled per channel (and mean-centred for LayerNorm models)."""
        r = self._W()[token_ids].float().to(self.device) * self._scale.to(self.device)
        return r - r.mean(-1, keepdim=True) if self._ln else r

    def tid(self, word: str, space: bool = True) -> int | None:
        """Token id of `word` if it is a single token.

        ``space=True`` prefers the mid-sentence form (' word'); ``space=False`` the
        form right after punctuation / an open quote ('word'). Cased variants are tried."""
        forms = [word, word.lower(), word.capitalize()]
        cands = [" " + f for f in forms] + forms if space else forms + [" " + f for f in forms]
        for cand in cands:
            ids = self.tok(cand, add_special_tokens=False).input_ids
            if len(ids) == 1:
                return ids[0]
        return None

    def tids(self, words: Iterable[str]) -> dict[str, int]:
        out = {}
        for w in words:
            t = self.tid(w)
            if t is not None:
                out[w] = t
        return out

    def dec(self, t: int) -> str:
        return self.tok.decode([int(t)])

    def ids(self, prompt: str, chat: bool = False) -> torch.Tensor:
        """Token ids [1, T]. `chat=True` for strings already containing special tokens."""
        if chat:
            return self.tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        return self.model.encode(prompt)

    def chat_text(self, user: str, prefix: str = "", system: str | None = None, thinking: bool = False) -> str:
        """Chat-formatted prompt (generation prompt included) for any model with a chat template; use ids(..., chat=True).
        `thinking=False` switches off Qwen3's reasoning block (ignored by templates that do not know it)."""
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking) + prefix

    chat = chat_text    # old name

    def user_end(self, user: str) -> int:
        """Token index of the end-of-user-turn marker (<end_of_turn> for Gemma, <|im_end|> for Qwen...) in `chat_text(user)`."""
        s = self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=False)
        ids = self.ids(s, chat=True)[0].tolist()
        special = set(self.tok.all_special_ids)
        return max(i for i, t in enumerate(ids) if t in special)

    def user_prefix(self, user: str) -> str:
        """Chat text up to (not including) the end-of-user-turn marker: append text to it to continue the user's message."""
        s = self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=False)
        marker = self.dec(self.ids(s, chat=True)[0, self.user_end(user)])
        return s.rsplit(marker, 1)[0]

    # --------------------------------------------------------------- readouts
    @_no_grad
    def residuals(self, ids: torch.Tensor, layers: Sequence[int]) -> dict[int, torch.Tensor]:
        from jlens.hooks import ActivationRecorder
        with ActivationRecorder(self.model.layers, at=list(layers)) as rec:
            self.hf(input_ids=ids, use_cache=False)
        return {l: rec.activations[l][0].detach().float() for l in layers}

    @_no_grad
    def lens_logits(self, ids: torch.Tensor, layers: Sequence[int], pos: int, jacobian: bool = True):
        """{layer: logits[V]} of the lens read out at one position."""
        res = self.residuals(ids, layers)
        out = {}
        for l in layers:
            h = res[l][pos]
            if jacobian:
                h = h @ self._Jl(l).T
            out[l] = self.model.unembed(h).float().cpu()
        return out

    @_no_grad
    def span_topk(self, ids: torch.Tensor, layers: Sequence[int], start: int, end: int, k: int = 5) -> torch.Tensor:
        """Lens top-k token ids for positions [start, end) at each layer -> LongTensor [L, P, k]."""
        res = self.residuals(ids, layers)
        out = []
        for l in layers:
            z = res[l][start:end] @ self._Jl(l).T
            out.append(self.model.unembed(z).float().topk(k, dim=-1).indices.cpu())
        return torch.stack(out)

    def rank_of(self, logits: torch.Tensor, token_id: int) -> int:
        """1-based rank of `token_id` in a logits vector."""
        return int((logits > logits[token_id]).sum()) + 1

    def top(self, logits: torch.Tensor, k: int = 5, probs: bool = False):
        p = logits.float().softmax(-1) if probs else logits
        v, i = p.topk(k)
        return [(self.dec(t), round(float(x), 3)) for t, x in zip(i.tolist(), v.tolist())]

    def table(self, prompt: str, pos: int = -1, layers: Sequence[int] | None = None, k: int = 5, chat: bool = False):
        """DataFrame: top-k tokens of the logit lens vs the J-lens at each layer, one position."""
        import pandas as pd

        ids = self.ids(prompt, chat)
        n = self.model.n_layers
        layers = list(layers) if layers else sorted(set(self.lens.source_layers[:: max(1, n // 8)] + [self.final - 1]))
        jl = self.lens_logits(ids, layers, pos, True)
        ll = self.lens_logits(ids, layers, pos, False)
        rows = []
        for l in layers:
            rows.append(
                {
                    "layer": l,
                    "logit lens": " ".join(t for t, _ in self.top(ll[l], k)),
                    "J-lens": " ".join(t for t, _ in self.top(jl[l], k)),
                }
            )
        shown = self.dec(int(ids[0, pos]))
        print(f"position {pos} = {shown!r}")
        return pd.DataFrame(rows).set_index("layer")

    def best_rank(self, ids: torch.Tensor, pos: int, token_id: int, layers=None, jacobian: bool = True) -> int:
        """Minimum (best) lens rank of `token_id` over `layers` at one position (the paper's pass@k metric)."""
        layers = list(layers or self.lens.source_layers)
        lg = self.lens_logits(ids, layers, pos, jacobian)
        return min(self.rank_of(v, token_id) for v in lg.values())

    # ---------------------------------------------------------- lens vectors
    def lens_vec(self, token_id: int, layer: int) -> torch.Tensor:
        """Row of W_U J_l for a token (shape [d_model], float32, on device)."""
        key = (token_id, layer)
        if key not in self._vec:
            self._vec[key] = self._rows(token_id) @ self._Jl(layer)
        return self._vec[key]

    @_no_grad
    def mean_resid_norm(self, prompts: Sequence[str], layer: int) -> float:
        ns = []
        for p in prompts:
            ns.append(self.residuals(self.ids(p), [layer])[layer][1:].norm(dim=-1).mean().item())
        return float(sum(ns) / len(ns))

    # ----------------------------------------------------------- interventions
    @contextlib.contextmanager
    def edit(self, fn: Callable, layers: Sequence[int] | None = None, positions: Sequence[int] | None = None):
        """Edit the residual stream at the output of the given blocks.

        ``fn(h, layer, pos) -> h_new`` receives h [B, T, d] and the list of positions to touch
        (``positions=None`` means all) and must return a tensor of the same shape.
        """
        handles = []
        for l in (layers if layers is not None else self.band):

            def hook(mod, inp, out, l=l):
                t = out if torch.is_tensor(out) else out[0]
                T = t.shape[1]
                pos = list(range(T)) if positions is None else sorted({p % T for p in positions if -T <= p < T})
                if not pos:
                    return None
                new = fn(t, l, pos)
                return new if torch.is_tensor(out) else (new, *out[1:])

            handles.append(self.model.layers[l].register_forward_hook(hook))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    def steer_fn(self, token_id: int, strength: float, ref_norms: dict[int, float]):
        """Add `strength` x (mean residual norm) x unit J-lens vector of a token."""

        def fn(t, l, pos):
            v = self.lens_vec(token_id, l)
            v = v / v.norm() * ref_norms[l] * strength
            out = t.clone()
            out[:, pos] = (t[:, pos].float() + v).to(t.dtype)
            return out

        return fn

    def swap_fn(self, src_id: int, dst_id: int, alpha: float = 1.0):
        """Coordinate swap in span{v_src, v_dst}: h <- h + V(sigma(c) - c), c = V^+ h (paper, Methods)."""
        cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        def fn(t, l, pos):
            if l not in cache:
                V = torch.stack([self.lens_vec(src_id, l), self.lens_vec(dst_id, l)], dim=1)  # d x 2
                cache[l] = (V, torch.linalg.pinv(V))  # pinv: 2 x d
            V, P = cache[l]
            h = t[:, pos].float()
            c = h @ P.T  # B,p,2
            delta = (c.flip(-1) - c) @ V.T
            out = t.clone()
            out[:, pos] = (h + alpha * delta).to(t.dtype)
            return out

        return fn

    def ablate_fn(self, k: int = 10):
        """Project out, at every position, the k most-activated J-lens directions of that position."""

        def fn(t, l, pos):
            J = self._Jl(l)
            h = t[:, pos].float()
            logits = self.model.unembed(h @ J.T).float()  # B,p,V
            top = logits.topk(k, dim=-1).indices
            V = self._rows(top) @ J  # B,p,k,d
            G = V @ V.transpose(-1, -2)
            G = G + 1e-4 * G.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(k, device=G.device)
            c = torch.linalg.solve(G, V @ h.unsqueeze(-1))
            h2 = h - (V.transpose(-1, -2) @ c).squeeze(-1)
            out = t.clone()
            out[:, pos] = h2.to(t.dtype)
            return out

        return fn

    @contextlib.contextmanager
    def embed_interp(self, position: int, id_a: int, id_b: int, alpha: float):
        """Replace the input embedding at `position` by alpha*e(A) + (1-alpha)*e(B) (ignition experiment)."""
        emb = self.model._embed_tokens
        busy = {"x": False}

        def hook(mod, inp, out):
            if busy["x"]:
                return None
            busy["x"] = True
            try:
                e = mod(torch.tensor([[id_a, id_b]], device=out.device))
            finally:
                busy["x"] = False
            new = out.clone()
            new[:, position] = alpha * e[0, 0] + (1 - alpha) * e[0, 1]
            return new

        h = emb.register_forward_hook(hook)
        try:
            yield
        finally:
            h.remove()

    # --------------------------------------------------------------- running
    @_no_grad
    def next_logits(self, ids: torch.Tensor) -> torch.Tensor:
        return self.hf(input_ids=ids, use_cache=False).logits[0, -1].float().cpu()

    @_no_grad
    def greedy(self, prompt: str, n: int = 20, chat: bool = False, stop_at_newline: bool = False) -> str:
        """Greedy continuation, no KV cache (so active `edit` hooks see the full sequence each step)."""
        ids = self.ids(prompt, chat)
        n0 = ids.shape[1]
        eos = getattr(self.tok, "eos_token_id", None)
        for _ in range(n):
            nxt = self.next_logits(ids).argmax().view(1, 1).to(ids.device)
            ids = torch.cat([ids, nxt], 1)
            if eos is not None and int(nxt) == eos:
                break
            if stop_at_newline and "\n" in self.dec(int(nxt)):
                break
        return self.tok.decode(ids[0, n0:], skip_special_tokens=True)

    # ------------------------------------------------------------ J-space
    @_no_grad
    def decompose(self, h: torch.Tensor, layer: int, k: int = 16, n_cand: int = 3000):
        """Greedy non-negative sparse decomposition of a residual `h` over J-lens vectors.

        Returns (tokens, coefficients, fraction of ||h||^2 explained). Candidates are the
        `n_cand` tokens with highest lens logit at `h` (a speed-up; the paper searches the
        whole vocabulary with gradient pursuit).
        """
        from scipy.optimize import nnls

        h = h.float().to(self.device)
        J = self._Jl(layer)
        logits = self.model.unembed(h @ J.T).float()
        cand = logits.topk(n_cand).indices
        V = self._rows(cand) @ J
        Vn = V / V.norm(dim=1, keepdim=True)
        chosen: list[int] = []
        resid = h.clone()
        coefs = None
        for _ in range(k):
            corr = Vn @ resid
            if chosen:
                corr[chosen] = -float("inf")
            j = int(corr.argmax())
            if corr[j] <= 0:
                break
            chosen.append(j)
            A = Vn[chosen].T.double().cpu().numpy()
            coefs, _ = nnls(A, h.double().cpu().numpy())
            resid = h - torch.tensor(A @ coefs, dtype=torch.float32, device=h.device)
        frac = 1.0 - float(resid.norm() ** 2 / h.norm() ** 2) if chosen else 0.0
        toks = [self.dec(int(cand[j])) for j in chosen]
        return toks, (coefs if coefs is not None else []), frac


JX = Scope   # backwards-compatible alias


# =============================================================================================== Presets
def _gemma3(size: str, variant: str) -> dict:
    t = "mwhanna/gemma-scope-2-{s}-{k}/transcoder_all/{v}"
    return dict(base=f"google/gemma-3-{size}-pt", it=f"google/gemma-3-{size}-it", backend="nnsight", gated=True,
                transcoders=t.format(s=size, k="pt", v=variant), transcoders_it=t.format(s=size, k="it", v=variant))


def preset(name: str, variant: str = "width_16k_l0_small") -> dict:
    """Everything needed to run a model: HF names (base + chat), transcoder sets, circuit-tracer backend.
    `variant` picks the Gemma-3 transcoder flavour ("width_16k_l0_small", "width_16k_l0_big_affine", ...)."""
    table = {
        "gemma-2-2b": dict(base="google/gemma-2-2b", it="google/gemma-2-2b-it", backend="transformerlens", gated=True,
                           transcoders="gemma", transcoders_it="gemma"),
        **{f"gemma-3-{s}": _gemma3(s, variant) for s in ("1b", "4b", "12b", "27b")},
        **{f"qwen3-{s}": dict(base=f"Qwen/Qwen3-{S}", it=f"Qwen/Qwen3-{S}", backend="transformerlens", gated=False,
                              transcoders=f"mwhanna/qwen3-{s}-transcoders{x}", transcoders_it=f"mwhanna/qwen3-{s}-transcoders{x}")
           for s, S, x in (("1.7b", "1.7B", "-lowl0"), ("4b", "4B", ""), ("8b", "8B", ""))},
    }
    if name not in table:
        raise ValueError(f"unknown model preset {name!r}; choose one of {list(table)}")
    return table[name]


def load_replacement(name: str, instruct: bool = False, variant: str = "width_16k_l0_small", lazy_encoder: bool | None = None):
    """circuit-tracer ReplacementModel for a preset. `lazy_encoder` (read encoders from disk when needed: slower, much less
    GPU memory) defaults to on for 12B and larger."""
    import torch
    from circuit_tracer import ReplacementModel
    P = preset(name, variant)
    if lazy_encoder is None:
        lazy_encoder = any(name.endswith(s) for s in ("-12b", "-27b", "-8b"))
    model, tc = (P["it"], P["transcoders_it"]) if instruct else (P["base"], P["transcoders"])
    print(f"loading {model} + transcoders {tc} (backend {P['backend']}" + (", lazy encoders" if lazy_encoder else "") + ")")
    return ReplacementModel.from_pretrained(model, tc, dtype=torch.bfloat16, backend=P["backend"], lazy_encoder=lazy_encoder)


# =============================================================================================== Circuits
class Circuits:
    """Attribution graphs for a circuit-tracer ``ReplacementModel``, labelled with the Jacobian lens and shown with the
    paper's viewer; plus feature search / intervention helpers.

        rm = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma", dtype=torch.bfloat16, backend="transformerlens")
        cx = Circuits(rm, lens)            # lens: a jlens.JacobianLens for the same model (or None: labels use the logit lens)
        cx.trace("Fact: the capital of the state containing Dallas is", "dallas")
    """
    REFUSAL = re.compile(r"(cannot|can't|can not|do not|don't|unable|no (public |reliable )?(record|information|data)|not (sure|aware|able|familiar)|I'm sorry|I apologize|sorry|fictional|as an ai|not a (known|real))", re.I)
    _WORD = re.compile(r"^[^\W_]", re.UNICODE)

    def __init__(self, rm, lens=None, graphs: dict | None = None, scan: str = "model", features_repo: str | None = None,
                 batch_size: int | None = None):
        self.rm, self.lens, self.scan = rm, lens, scan
        # HF repo whose features/ folder holds the top-activating examples (usually the transcoder repo itself)
        sc = getattr(getattr(rm, "transcoders", None), "scan_name", None)
        self.features_repo = features_repo or (sc.split("@")[0] if isinstance(sc, str) and "/" in sc else None)
        self.graphs = graphs if graphs is not None else {}
        self._eff = None
        self._J: dict = {}
        self._lv = None                   # lazily built adapter for the lens slice view
        if batch_size is None:            # attribution batch: smaller for the nnsight backend and for wide models
            width = getattr(getattr(rm, "cfg", None), "d_model", 0) or 0
            batch_size = 32 if width >= 3500 else 64 if getattr(rm, "backend", None) == "nnsight" else 128
        self.batch_size = batch_size

    @classmethod
    def load_preset(cls, name: str, instruct: bool = False, variant: str = "width_16k_l0_small", lazy_encoder: bool | None = None,
                    lens="auto", graphs: dict | None = None, **kw):
        """One call: model + transcoders + Jacobian lens for a preset ("gemma-2-2b", "gemma-3-4b", "qwen3-4b", ...)."""
        P = preset(name, variant)
        rm = load_replacement(name, instruct, variant, lazy_encoder)
        model, tc = (P["it"], P["transcoders_it"]) if instruct else (P["base"], P["transcoders"])
        if lens == "auto":
            lens = None
            try:
                import jlens
                f = find_lens(model)
                if f:
                    lens = jlens.JacobianLens.from_pretrained(LENS_REPO, filename=f, revision=LENS_REV)
            except Exception as e:
                print(f"(no Jacobian lens for {model}: {type(e).__name__}; labels come from activation examples only)")
        return cls(rm, lens, graphs=graphs, scan=model.split("/")[-1], features_repo=tc if "/" in tc else None, **kw)

    @classmethod
    def load(cls, model_name="google/gemma-2-2b", transcoders="gemma", lens="auto", **kw):
        """Load a ReplacementModel (+ the matching hub J-lens) in one call."""
        import torch
        from circuit_tracer import ReplacementModel
        rm = ReplacementModel.from_pretrained(model_name, transcoders, dtype=kw.pop("dtype", torch.bfloat16),
                                              backend=kw.pop("backend", "transformerlens"), **kw)
        if lens == "auto":
            f = find_lens(model_name)
            lens = None
            if f:
                import jlens
                lens = jlens.JacobianLens.from_pretrained(LENS_REPO, filename=f, revision=LENS_REV)
        return cls(rm, lens, scan=model_name.split("/")[-1])

    # ---- labelling with the J-lens ------------------------------------------------------------------
    def _unembed_parts(self):
        """(matrix, vocab_is_first_axis, final-norm scale or None) for either circuit-tracer backend; no extra copy of the
        (large) unembedding matrix is made."""
        if self._eff is None:
            if getattr(self.rm, "unembed_weight", None) is not None:                    # nnsight backend
                W = self.rm.unembed_weight.detach()
                vocab_first = W.shape[0] > W.shape[1]
                scale = None
                for name, p in self.rm.named_parameters():
                    if re.search(r"(^|\.)(norm|ln_final)\.weight$", name) and "layers." not in name and "vision" not in name:
                        gemma = "gemma" in str(getattr(self.rm.cfg, "model_name", "")).lower()
                        scale = (1.0 + p.detach().float()) if gemma else p.detach().float()
                        break
            else:                                                                        # TransformerLens backend
                W, vocab_first = self.rm.unembed.W_U.detach(), False
                w = getattr(self.rm.ln_final, "w", None)
                scale = None if w is None else w.detach().float()
            self._eff = (W, vocab_first, scale)
        return self._eff

    def _logits(self, z):
        """Logits [..., vocab] of residual-space vectors z [..., d_model] (final norm scale applied)."""
        W, vocab_first, scale = self._unembed_parts()
        z = z.float().to(W.device)
        if scale is not None:
            z = z * scale.to(W.device)
        z = z.to(W.dtype)
        return (z @ (W.T if vocab_first else W)).float()

    def _token_vec(self, tid):
        """Residual-space direction whose dot product with z is the logit of token `tid`."""
        W, vocab_first, scale = self._unembed_parts()
        v = (W[tid] if vocab_first else W[:, tid]).float()
        return v if scale is None else v * scale.to(v.device)

    def through_lens(self, dec, layer):
        """J_layer @ dec for decoder vectors (identity if there is no lens / the layer is the last one)."""
        if self.lens is None or layer not in self.lens.jacobians:
            return dec
        k = (layer, str(dec.device))
        if k not in self._J:
            self._J[k] = self.lens.jacobians[layer].to(dec.device)
        return dec @ self._J[k].T

    def _clean(self, ids, n):
        out = []
        for t in ids.tolist():
            s = self.rm.tokenizer.decode([t]).strip()
            if s and self._WORD.match(s) and not s.startswith("<"):
                out.append(s)
            if len(out) == n:
                break
        return out

    def make_labeler(self, k_label=4, k_panel=12):
        """labeler(layer, idx) -> (label, top_tokens, bottom_tokens): what the feature's decoder promotes, read through the J-lens."""
        import torch
        def labeler(layer, idx):
            device = self._unembed_parts()[0].device
            dec = self.rm.transcoders._get_decoder_vectors(layer, torch.tensor([idx]))[0].float().to(device)
            logits = self._logits(self.through_lens(dec, layer))
            top, bot = self._clean(logits.topk(80).indices, k_panel), self._clean((-logits).topk(80).indices, k_panel)
            return f"L{layer}: " + " ".join(top[:k_label]), top, bot
        return labeler

    def target_tokens(self, text: str) -> list[int]:
        """Token ids of a target string (no BOS). Numbers are often several tokens: Gemma writes one digit per token."""
        ids = self.rm.tokenizer(text, add_special_tokens=False).input_ids
        if not ids:
            raise ValueError(f"target {text!r} has no tokens")
        return list(ids)

    # ---- model health --------------------------------------------------------------------------------
    def check_model(self):
        """Fail with a clear message if weights are stranded on the 'meta' device. circuit-tracer's *disk* offload parks
        weights there during attribution; if that run is interrupted or runs out of memory they may never come back, and
        every later call dies with 'Tensor on device cuda:0 is not on the expected device meta!'."""
        named = getattr(self.rm, "named_parameters", None)
        bad = [n for n, p in named() if p.device.type == "meta"] if named else []
        if bad:
            raise RuntimeError(
                f"the model is broken: {len(bad)} weight tensors (e.g. {bad[0]!r}) were left offloaded by an earlier run that was "
                "interrupted or failed. Reload it: Runtime -> Restart session, then run the cells from the top.")

    @staticmethod
    def _offload_mode():
        """'cpu' offload when there is RAM to spare (it cannot strand weights on 'meta'), otherwise 'disk'."""
        try:
            import psutil
            return "cpu" if psutil.virtual_memory().available > 8e9 else "disk"
        except Exception:
            return "disk" if "google.colab" in sys.modules else "cpu"

    # ---- several generated tokens --------------------------------------------------------------------
    def next_token(self, ids, temperature: float = 0.0, k: int = 5):
        """(token id, probability, [(text, p)] top-k) of the model's next token. temperature 0 = always the likeliest."""
        import torch
        with torch.inference_mode():
            logits, _ = self.rm.feature_intervention(ids, [])
        last = logits.squeeze(0)[-1].float()
        p = last.softmax(-1)
        tok = int(torch.multinomial((last / temperature).softmax(-1), 1)) if temperature > 0 else int(p.argmax())
        v, i = p.topk(k)
        return tok, float(p[tok]), [(self.rm.tokenizer.decode([t]), round(float(x), 3)) for t, x in zip(i.tolist(), v.tolist())]

    def trace_next(self, prompt: str, n_tokens: int = 3, slug: str = "next", temperature: float = 0.0, **trace_kw) -> list[dict]:
        """Generate `n_tokens` tokens one at a time and trace a graph for **each** of them (the prompt grows by the token the
        model just produced). Returns one dict per step; also kept in `self.last_steps`. About one trace per token."""
        import torch
        ids = self.rm.ensure_tokenized(prompt)
        trace_kw.setdefault("max_examples", 60)              # several graphs in one page: keep it a manageable size
        stop = {getattr(self.rm.tokenizer, "eos_token_id", None)}
        steps: list[dict] = []
        self.last_steps = steps
        for k in range(1, n_tokens + 1):
            tok, p, top = self.next_token(ids, temperature)
            text = self.rm.tokenizer.decode([tok])
            if tok in stop or _SPECIAL_TEXT.match(text):
                print(f"step {k}: the model ends here ({text!r})")
                break
            so_far = self.rm.tokenizer.decode(ids.tolist())
            print(f"\nstep {k}/{n_tokens}: next token {text!r} (p={p:.3f}) | alternatives {top[:4]}")
            graph = self.trace(ids, f"{slug}-t{k}", target=tok if temperature > 0 else None, show=False, **trace_kw)
            graph["metadata"]["title_prefix"] = f"step {k} \u2192 {text!r}:"
            steps.append({"step": k, "context": so_far, "token_id": tok, "token": text, "prob": p, "top": top, "graph": graph})
            ids = torch.cat([ids, torch.tensor([tok], device=ids.device, dtype=ids.dtype)])
        return steps

    def show_steps(self, steps: Sequence[dict], view: str = "dropdown", height: int | None = None, max_nodes: int | None = None):
        """Display the result of `trace_next`. `view`:

        * ``"dropdown"``  one graph per generated token, chosen from a menu (the normal viewer);
        * ``"combined"``  **all tokens in one graph**: every step's output sits above the token that produced it;
        * ``"influence"`` heat map: which input tokens (including already generated ones) each new token traces back to;
        * ``"table"``     one row per token: probability, alternatives, supernodes, unexplained share;
        * ``"all"``       everything. You can also pass a list such as ``["combined", "influence"]``."""
        from IPython.display import display
        if not steps:
            return print("nothing to show: no tokens were generated")
        views = ["table", "influence", "combined", "dropdown"] if view == "all" else [view] if isinstance(view, str) else list(view)
        unknown = set(views) - {"dropdown", "combined", "influence", "table"}
        if unknown:
            raise ValueError(f"unknown view {sorted(unknown)}; use dropdown, combined, influence, table or all")
        print("generated:", repr("".join(s["token"] for s in steps)))
        for v in views:
            if v == "table":
                import pandas as pd
                rows = []
                for s in steps:
                    _, unexplained = token_influence(s["graph"])
                    rows.append({"step": s["step"], "token": repr(s["token"]), "p": round(s["prob"], 3),
                                 "alternatives": ", ".join(f"{t!r} {q}" for t, q in s["top"][:4] if t != s["token"]),
                                 "supernodes": ", ".join(g[0] for g in s["graph"]["qParams"]["supernodes"]),
                                 "unexplained": f"{unexplained:.0%}"})
                display(pd.DataFrame(rows).set_index("step"))
            elif v == "influence":
                self.plot_influence(steps)
            elif v == "combined":
                g = merge_graphs([s["graph"] for s in steps], [s["token_id"] for s in steps], slug=steps[0]["graph"]["metadata"]["slug"] + "-combined")
                simplify(g, max_nodes=max_nodes or min(70, 20 + 10 * len(steps)), roots=g.pop("_roots"))
                self.graphs[g["metadata"]["slug"]] = g
                display(globals()["show"](g, height=height))
            else:
                display(globals()["show"](*[s["graph"] for s in steps], height=height))

    def plot_influence(self, steps: Sequence[dict]):
        """Rows: generated tokens. Columns: input tokens. Cell: share of that output which traces back to that token."""
        import matplotlib.pyplot as plt
        import numpy as np
        tokens = steps[-1]["graph"]["metadata"]["prompt_tokens"]
        T = len(tokens)
        M = np.full((len(steps), T + 1), np.nan)
        for r, s in enumerate(steps):
            share, unexplained = token_influence(s["graph"])
            length = len(s["graph"]["metadata"]["prompt_tokens"])
            M[r, :length] = [share.get(i, 0.0) for i in range(length)]
            M[r, T] = unexplained
        fig, ax = plt.subplots(figsize=(max(7, 0.65 * (T + 1)), 1.4 + 0.5 * len(steps)))
        cmap = plt.get_cmap("Oranges").copy(); cmap.set_bad("#eeeeee")
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, aspect="auto", vmin=0, vmax=max(0.3, float(np.nanmax(M))))
        ax.set_xticks(range(T + 1), [t.replace("\n", "\u23ce") for t in tokens] + ["UNEXPLAINED"], rotation=60, ha="right")
        ax.set_yticks(range(len(steps)), [f"\u2192 {s['token']!r}" for s in steps])
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                if not np.isnan(M[r, c]) and M[r, c] >= 0.03:
                    ax.text(c, r, f"{M[r, c]:.0%}", ha="center", va="center", fontsize=8)
        ax.set_title("which input tokens each generated token traces back to (grey = not yet written)")
        plt.tight_layout(); plt.show()

    # ---- graphs --------------------------------------------------------------------------------------
    def trace(self, prompt, slug, *, supernodes=None, max_feature_nodes=3000, node_threshold=0.7, edge_threshold=0.95,
              batch_size=None, scan=None, show=True, height=None, examples=True, max_examples=150, target=None, auto_group=True, offload="auto", max_nodes=30):
        """attribute -> prune/export -> J-lens labels -> top-activating examples -> (optionally) display.
        Returns the viewer HTML, or the graph dict if show=False. Smaller `node_threshold`/`edge_threshold` (e.g. 0.6/0.9) give
        simpler graphs."""
        from circuit_tracer import attribute
        self.check_model()
        if isinstance(prompt, str) and prompt.endswith(" "):
            print("tip: the prompt ends with a space. Models expect the space to be part of the next word: drop it and "
                  "write the target with a leading space (e.g. 'The capital of France is' + target=' Paris').")
        # target: explain these next token(s), e.g. " Paris", instead of whatever the model ranks highest
        extra = {}
        if target is not None:
            import torch
            ids = []
            for t in ([target] if isinstance(target, (str, int)) else target):
                if isinstance(t, int):          # already a token id
                    ids.append(t)
                    continue
                pieces = self.target_tokens(t)
                if len(pieces) > 1:       # a graph explains ONE next token
                    words = [self.rm.tokenizer.decode([i]) for i in pieces]
                    print(f"note: target {t!r} is {len(pieces)} tokens {words}; this graph explains the first, {words[0]!r}. "
                          f"For the next one: trace({prompt + words[0]!r}, ..., target={words[1]!r})")
                ids.append(pieces[0])
            extra = {"attribution_targets": torch.tensor(list(dict.fromkeys(ids)))}
        g = attribute(prompt, self.rm, max_n_logits=10, desired_logit_prob=0.95, batch_size=batch_size or self.batch_size, **extra,
                      max_feature_nodes=max_feature_nodes, offload=self._offload_mode() if offload == "auto" else offload, verbose=False)
        gd = load_graph(g, slug=slug, scan_name=scan or self.scan, node_threshold=node_threshold, edge_threshold=edge_threshold)
        try:
            label_nodes(gd, self.make_labeler())          # J-lens labels; the examples below refine the strongest ones
        except Exception as e:
            print(f"(J-lens labels skipped: {type(e).__name__}: {str(e)[:120]})")
        if examples and self.features_repo:
            fetch_feature_examples(gd, self.features_repo, max_features=max_examples)
        if supernodes:
            set_supernodes(gd, supernodes)
        elif auto_group:      # strongest links back from the answer, grouped (automatic and approximate: names start with \u2248)
            simplify(gd, max_nodes=max_nodes)
        self.graphs[slug] = gd
        del g
        _free_gpu()
        return globals()["show"](gd, height=height) if show else gd

    # ---- feature search and interventions -------------------------------------------------------------
    def tok_ids(self, prompt): return self.rm.ensure_tokenized(prompt).tolist()

    def tok_pos(self, prompt, substr, last=True):
        hits = [i for i, t in enumerate(self.tok_ids(prompt)) if substr in self.rm.tokenizer.decode([t])]
        return hits[-1] if last else hits[0]

    def lay(self, a, b):
        """A layer range written for a 26-layer model (Gemma-2-2B), rescaled to this model's depth."""
        n = self.rm.cfg.n_layers
        return range(round(a * n / 26), round(b * n / 26))

    def word_features(self, word, *, prompt=None, pos=None, layers=None, top=8):
        """Features whose decoder, read through the J-lens, most promotes `word` (active ones at prompt/pos, or a global search)."""
        import torch, pandas as pd
        layers = self.lay(8, 26) if layers is None else layers
        with torch.no_grad():
            tid = self.rm.tokenizer(" " + word, add_special_tokens=False).input_ids[0]
            w = self._token_vec(tid)
            if prompt is not None:
                _, acts = self.rm.get_activations(prompt); pos = pos % acts.shape[1]
            rows = []
            for l in layers:
                if prompt is not None:
                    idx = (acts[l, pos] > 0).nonzero().flatten()
                    if len(idx) == 0: continue
                    dec, act = self.rm.transcoders._get_decoder_vectors(l, idx).float(), acts[l, pos][idx].float()
                else:
                    dec = self.rm.transcoders[l]._get_decoder_vectors(None).float(); idx = torch.arange(len(dec), device=dec.device)
                    act = torch.ones(len(dec), device=dec.device)
                s = (self.through_lens(dec, l) @ w.to(dec.device)) * act
                v, i = s.topk(min(top, len(s)))
                rows += [dict(layer=l, pos=pos, feature=int(idx[j]), act=float(act[j]), score=float(x)) for x, j in zip(v.tolist(), i.tolist())]
        return pd.DataFrame(rows).sort_values("score", ascending=False).head(top).reset_index(drop=True)

    def contrast_features(self, prompt_a, prompt_b, pos_a=-1, pos_b=-1, layers=None, top=8):
        """Features far more active in A (at pos_a) than in B (at pos_b), with J-lens labels."""
        import torch, pandas as pd
        layers = self.lay(6, 26) if layers is None else layers
        with torch.no_grad():
            _, A = self.rm.get_activations(prompt_a); _, B = self.rm.get_activations(prompt_b)
            pos_a, pos_b = pos_a % A.shape[1], pos_b % B.shape[1]
            rows = []
            for l in layers:
                d = A[l, pos_a].float() - B[l, pos_b].float()
                v, i = d.topk(min(top, len(d)))
                rows += [dict(layer=l, pos=pos_a, feature=int(j), act_a=float(A[l, pos_a, j]), act_b=float(B[l, pos_b, j]), diff=float(x)) for x, j in zip(v.tolist(), i.tolist())]
        df = pd.DataFrame(rows).sort_values("diff", ascending=False).head(top).reset_index(drop=True)
        lab = self.make_labeler()
        df["label"] = [lab(int(r.layer), int(r.feature))[0] for r in df.itertuples()]
        return df

    @staticmethod
    def ivs_from(df, factor=-1.0, pos=None, value_col="act"):
        """Intervention tuples (layer, pos, feature, value = factor x activation); negative factor inhibits."""
        return [(int(r.layer), int(pos if pos is not None else r.pos), int(r.feature), float(factor * getattr(r, value_col))) for r in df.itertuples()]

    def swap_ivs(self, prompt, other, pos, pos_other=None, layers=None, scale=1.0):
        """Concept swap at one token: switch off the features active at `pos` in `prompt` and switch on the ones active at
        `pos_other` (default: same index) in `other`, over `layers`. Returns intervention tuples for `compare` / `completion`.
        e.g. swap_ivs("The capital of France is", "The capital of Italy is", pos=4) should turn Paris into Rome."""
        import torch
        layers = self.lay(4, 22) if layers is None else layers
        pos_other = pos if pos_other is None else pos_other
        with torch.no_grad():
            _, A = self.rm.get_activations(prompt); _, B = self.rm.get_activations(other)
            pos, pos_other = pos % A.shape[1], pos_other % B.shape[1]
            vals = {}
            for l in layers:
                for f in (A[l, pos] > 0).nonzero().flatten().tolist():
                    vals[(l, f)] = 0.0                                   # switch off what the prompt had
                for f in (B[l, pos_other] > 0).nonzero().flatten().tolist():
                    vals[(l, f)] = float(scale * B[l, pos_other, f])     # switch on what `other` has
        return [(l, pos, f, v) for (l, f), v in vals.items()]

    def top_features(self, graph, pos=None, n=12):
        """Most influential features of a traced graph (dict or slug in self.graphs) as a table, optionally at one token position.
        Rows are strongest first; `cum_influence` is circuit-tracer's cumulative share, so smaller = stronger."""
        import pandas as pd
        g = self.graphs[graph] if isinstance(graph, str) else graph
        toks = g["metadata"]["prompt_tokens"]
        return pd.DataFrame([{"layer": int(x["layer"]), "pos": x["ctx_idx"], "token": toks[x["ctx_idx"]], "feature": int(x["node_id"].split("_")[1]),
                              "cum_influence": round(x.get("influence") or 0, 3), "act": float(x.get("activation") or 0), "label": x["clerp"]} for x in feature_nodes(g, pos)[:n]])

    def compare(self, prompt, ivs, k=6, watch=()):
        """Top-k next tokens before vs after a feature intervention; `watch` adds rows tracking specific tokens' probability."""
        import torch, pandas as pd
        self.check_model()
        with torch.inference_mode():
            base, _ = self.rm.feature_intervention(prompt, []); new, _ = self.rm.feature_intervention(prompt, ivs)
        pb, pa = (x.squeeze(0)[-1].float().softmax(-1) for x in (base, new))
        def fmt(p):
            v, i = p.topk(k)
            return [f"{self.rm.tokenizer.decode(t)!r}  {x:.3f}" for t, x in zip(i.tolist(), v.tolist())]
        df = pd.DataFrame({"before": fmt(pb), "after": fmt(pa)})
        for w in ([watch] if isinstance(watch, str) else watch):
            ids = self.target_tokens(w)
            t = ids[0]
            label = f"watch {self.rm.tokenizer.decode([t])!r}" + (f" (1st token of {w!r})" if len(ids) > 1 else "")
            df.loc[label] = [f"{float(pb[t]):.4f}", f"{float(pa[t]):.4f}"]
        return df

    def completion(self, prompt, ivs=(), n=24, sample=False):
        """Generated continuation (prompt removed) with optional feature interventions. Chat prompts get <bos> added for generation."""
        gp = "<bos>" + prompt if ("<start_of_turn>" in prompt and not prompt.startswith("<bos>")) else prompt
        out = self.rm.feature_intervention_generate(gp, list(ivs), do_sample=sample, verbose=False, max_new_tokens=n)[0]
        pt = self.rm.tokenizer.decode(self.rm.ensure_tokenized(gp).tolist())
        return out[len(pt):] if out.startswith(pt) else out.split(prompt[-12:])[-1]

    def chat(self, user, prefix=""):
        """Chat-formatted prompt WITHOUT <bos> (circuit-tracer prepends BOS itself for attribution / activations)."""
        s = self.rm.tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + prefix
        name = str(getattr(getattr(self.rm, "cfg", None), "model_name", ""))
        if "gemma-3" in name and name.endswith("-it"):
            return s      # circuit-tracer requires Gemma-3 chat prompts to start with <bos><start_of_turn>user
        return s.removeprefix("<bos>")

    # ---- Jacobian-lens slice (position x layer grid) -------------------------------------------------
    def lens_slice(self, prompt, *, title=None, description="", layers=None, layer_stride=None, last_n_tokens=None, top_n=10,
                   max_seq_len=512, height=None, show=True):
        """The *slice* page of the jacobian-lens repository for any prompt, computed on this model: a grid with one cell per
        (token position, layer) showing the word the Jacobian lens reads there (small number = its rank over the whole
        vocabulary), the model's real output in the top row, and rank charts for words you click. It needs the pre-fitted
        lens (``self.lens``) and the ``jlens`` package, and it reuses the loaded weights (no second copy of the model).

        layers: only these layers: a range such as ``range(10, 30)``, a ``(first, last)`` pair (last included) or a list. The
            model's output row is always drawn on top as a reference. Default: every fitted layer.
        layer_stride: show every Nth layer (default: all up to 30 layers, every 2nd above that).
        last_n_tokens: only draw the last N positions of a long prompt (the whole prompt is still read).
        Returns an HTML object to display, or the page's HTML string with ``show=False``."""
        if self.lens is None:
            raise RuntimeError("this model has no pre-fitted Jacobian lens (see docs/models.md), so there is no lens view")
        from jlens.vis import build_page, compute_slice, notebook_iframe
        self.check_model()
        if self._lv is None:
            self._lv = _LensView(self.rm)
        if getattr(self.lens, "d_model", self._lv.d_model) != self._lv.d_model:
            raise RuntimeError(f"the lens was fitted for d_model={self.lens.d_model}, this model has {self._lv.d_model}")
        lens = self.lens
        if layers is not None:
            want = set(range(layers[0], layers[1] + 1)) if isinstance(layers, tuple) and len(layers) == 2 else set(layers)
            keep = {l: J for l, J in lens.jacobians.items() if l in want}
            if not keep:
                raise ValueError(f"no lens layers in {sorted(want)[:3]}...; this lens has layers {min(lens.jacobians)}-{max(lens.jacobians)}")
            lens = type(lens)(jacobians=keep, n_prompts=lens.n_prompts, d_model=lens.d_model)
        shown = len(lens.source_layers)
        stride = layer_stride or (1 if shown <= 30 else 2)
        sd = compute_slice(self._lv, lens, prompt, layer_stride=stride, mask_display=True, last_n_tokens=last_n_tokens,
                           top_n=top_n, max_seq_len=max_seq_len)
        page, _, _ = build_page(sd, prompt, title=title or "Jacobian lens", description=description)
        _free_gpu()
        return notebook_iframe(page, height=height or 760) if show else page


class _LensView:
    """Shows a circuit-tracer ``ReplacementModel`` to jlens as a ``LensModel``, sharing its weights. The transformerlens backend
    is read through its blocks; the nnsight backend through the Hugging Face model inside it."""

    def __init__(self, rm):
        self.rm, self.tokenizer, self._hf = rm, rm.tokenizer, None
        if getattr(rm, "backend", None) == "nnsight":
            import jlens
            # nnsight 0.8 keeps the wrapped Hugging Face model in `_module` (older versions: `_model`)
            inner = next((m for m in (rm.__dict__.get("_module"), rm.__dict__.get("_model")) if hasattr(m, "parameters")), None)
            if inner is None:
                raise RuntimeError("cannot reach the Hugging Face model inside this nnsight ReplacementModel "
                                   f"(attributes tried: _module, _model; found {sorted(k for k in rm.__dict__ if 'model' in k or 'module' in k)})")
            self._hf = jlens.from_hf(inner, rm.tokenizer, force_bos=False)
            self.layers, self.n_layers, self.d_model = self._hf.layers, self._hf.n_layers, self._hf.d_model
        else:
            self.layers, self.n_layers, self.d_model = rm.blocks, rm.cfg.n_layers, rm.cfg.d_model

    def encode(self, text, *, max_length=512):
        ids = self.rm.ensure_tokenized(text)[:max_length]          # adds <bos>, like the graphs
        return ids.view(1, -1)

    def forward(self, input_ids):
        import torch
        with torch.no_grad():
            if self._hf is not None:
                return self._hf.forward(input_ids.to(self._hf.input_device))
            return self.rm(input_ids, return_type=None)

    def unembed(self, residual):
        import torch
        if self._hf is not None:
            return self._hf.unembed(residual)
        rm = self.rm
        W, b = rm.unembed.W_U, rm.unembed.b_U
        x = rm.ln_final(residual.to(device=W.device, dtype=W.dtype).unsqueeze(0)).squeeze(0)
        logits = x @ W + b
        cap = getattr(rm.cfg, "output_logits_soft_cap", -1.0) or -1.0
        return cap * torch.tanh(logits / cap) if cap > 0 else logits


def _free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
