# Third-party notices

This repository's own code is separate from the projects below. Their licences continue to apply to their material.

## Fetched at run time (not stored in this repository)

| Project | Licence | Used for |
|---|---|---|
| [anthropics/attribution-graphs-frontend](https://github.com/anthropics/attribution-graphs-frontend) | MIT, © Anthropic | the graph viewer. `src/llmscope.py` applies small patches to it when building a page, and quotes the lines it replaces |
| [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) | Apache-2.0, © Anthropic PBC | the Jacobian lens library and experiment prompt sets |
| [safety-research/circuit-tracer](https://github.com/safety-research/circuit-tracer) | MIT | attribution graphs and interventions |
| [d3](https://github.com/d3/d3) | ISC | used by the viewer |
| [dagre](https://github.com/dagrejs/dagre) | MIT | subgraph layout |
| jetpack and npy helper scripts served by transformer-circuits.pub | see their sources | used by the viewer |

Pages saved with `llmscope.save` contain copies of the viewer and these libraries. Keep their notices if you redistribute such pages.

Model weights, transcoders, feature examples and pre-fitted lenses are downloaded from Hugging Face under their publishers' own
licences (for example the Gemma terms of use).

## Stored in this repository

Some code cells in `notebooks/interpretability_colab.ipynb` (the multi-step reasoning and multilingual case studies) are adapted from
circuit-tracer's tutorial notebook, `demos/circuit_tracing_tutorial.ipynb`. The short viewer lines quoted in `src/llmscope.py` come from
attribution-graphs-frontend. Both are under the MIT licence.

### circuit-tracer licence

```
Copyright (c) 2024 Michael Hanna and Mateusz Piotrowski

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE
OR OTHER DEALINGS IN THE SOFTWARE.
```

### attribution-graphs-frontend licence

```
MIT License

Copyright (c) 2025 Anthropic

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
