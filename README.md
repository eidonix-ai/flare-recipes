## Eidonix BVT v3.3 PAIR8K Fork (`eidonix-ai/flare-recipes`)

This fork tracks `local-inference-lab/hyperflare-blackwell-recipes@main` and adds standalone Hugging Face **BVT v3.3 PAIR8K (`bvt_pair_e4m3_v1`)** auto-loader support (paired with [`eidonix-ai/flashinfer@bvt33-pair8k`](https://github.com/eidonix-ai/flashinfer/tree/bvt33-pair8k)) so published BVT safetensors checkpoints can be exported immediately with stock released **`flare >= 0.7.11`**:

- **`ling33`** (`inclusionAI/Ling-3.3-flash`, `EP=4 / TP=4 / DCP=4`, SM120 `16K` rooftop prefill + `DSpark K=5`): `eidonix/Ling-3.3-flash-BVT-PAIR8K-3.55bpw-EP4`
- **`mistral5`** (`NemoChonk-Flash-422B`, `TP=2 / DCP=2`, ungated `clamped_relu2`): `eidonix/NemoChonk-Flash-422B-BVT-PAIR8K-2.75bpw-TP2`
- **`glm54`** (`GLM-5.4`, `TP=4 / DCP=4`, `MTP-5`): `eidonix/GLM-5.4-BVT-PAIR8K-3.30bpw`

```bash
git clone https://github.com/eidonix-ai/flare-recipes.git
cd flare-recipes && uv sync

# Examples (auto-detects bvt_manifest.json with zero env-var flags):
uv run ignition export eidonix/Ling-3.3-flash-BVT-PAIR8K-3.55bpw-EP4 --gpus 0-3 --max-concurrency 32 --prefill-chunk-size 16384 --speculative-method dspark --mtp-draft-tokens 5 --speculative-token-capacity 96 --language-model-only --host-embedding --draft-checkpoint inclusionAI/Ling-3.3-flash-dspark
uv run ignition export --model eidonix/NemoChonk-Flash-422B-BVT-PAIR8K-2.75bpw-TP2 --recipe mistral5 --gpus 0-1 --dcp-size 2 --gdp-quantization mxfp8 --lm-head-quantization bf12 --verify-weights
uv run ignition export --model eidonix/GLM-5.4-BVT-PAIR8K-3.30bpw --recipe glm54 --gpus 0-3 --dcp --verify-weights
```

All changes live in clean, isolated commits intended for upstream submission to `local-inference-lab/hyperflare-blackwell-recipes` and `local-inference-lab/flashinfer`.

---

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

# Hyperflare Recipes

Official model recipes, reusable PyTorch and b12x/Triton model components, and
qualification drivers for preparing runtime cores served by
[Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (Flare / Helios).

## Design principles

- **Embrace PyTorch and FlashInfer/b12x at build time; serve from Rust.**
  Recipes load checkpoints, autotune b12x operators, compile complete forwards,
  and capture CUDA graphs into a runtime core exported by `ignition` and
  `flare_heliopause`. Helios in `NVIDIA/hyperflare-inference` serves that core
  without Python.
- **Build on the model ecosystem.** Reuse canonical Transformers forwards where
  their dataflow fits, and replace only the smallest coherent modules needed for
  layout, state, or execution control.
- **Share reusable execution mechanisms without a rigid framework.** Keep
  model-specific composition in `hyperflare_recipes/recipes/` and reusable
  projections, MoE, attention, MLA, GDN, Mamba, head exchange, offload, and
  speculation blocks in `hyperflare_recipes/components/`.
- **Keep core Flare small and recipe-free.** Core `ignition` in
  `NVIDIA/hyperflare-inference` owns preparation orchestration, planning,
  export, and the 14 Helios-ABI component interfaces; Helios owns scheduling,
  cache storage, and request handling.

## Repository layout

- `hyperflare_recipes/recipes/` — 28 official model recipes (`deepseek4`,
  `deepseek41`, `dots_ocr`, `ergo`, `ergo_parallax`, `gemma4`, `glm53`,
  `glm54`, `inkling2` including `inkling2_mini`, `inkling2_parallax`, `kimi3`,
  `kimi31`, `ling33`, `mimo_v2`, `minimax_m3`, `mistral5`, `muse_glimmer`,
  `muse_spark`, `nemotron_h`, `nemotron_parse`, `ovis_ocr3`, `qwen38` including
  `qwen4_35b`, `qwen38_dense` including `qwen35_dense` and `qwen35_08b`,
  `step5`).
- `hyperflare_recipes/components/` — reusable b12x, Triton, and CUDA model
  building blocks.
- `hyperflare_recipes/parameters.py`, `hyperflare_recipes/cli.py` — shared
  recipe parameter groups and the `ignition` CLI entrypoint wrapping
  `ignition.cli.main(...)` from `NVIDIA/hyperflare-inference`.
- `hyperflare_recipes/fixtures/`, `hyperflare_recipes/reference/` —
  operator-tuning benchmark fixtures and numerical reference implementations.
- `qualify/`, `tests/`, `scripts/`, `tools/` — model qualification drivers,
  benchmarks, and recipe test suites.
- `docs/` — [model preparation and catalog](docs/model-preparation.md),
  per-family notes in `docs/models/`,
  [recipe development](docs/model-development.md), and
  [commit design review](docs/design-review.md). Shared engine, CLI, runtime,
  and performance documentation lives in
  [`NVIDIA/hyperflare-inference/docs/`](https://github.com/NVIDIA/hyperflare-inference/tree/main/docs).

## Usage

Install dependencies (including `ignition[prepare]` and `flare-heliopause` from
`NVIDIA/hyperflare-inference`) and export a model core:

```sh
uv sync --extra test
.venv/bin/ignition export MODEL --gpus 0
```

Serve the exported core with the native `flare` executable from
`NVIDIA/hyperflare-inference`:

```sh
flare run CORE
```

All core preparation and publishing subcommands (`export`, `debug-serve`,
`bench`, `join`, `convert`, `edit`, `keygen`, `key-password`, `sign`,
`relocate-weights`) are provided by `ignition.cli` and inherited automatically.
See [model preparation and catalog](docs/model-preparation.md) for environment
setup and the official recipe table.

## Building an independent recipe repository

External recipe repositories do not need to merge into Flare or
`hyperflare-recipes`. Depend on `ignition` from `NVIDIA/hyperflare-inference`
(and optionally `hyperflare-recipes` to reuse b12x model components) and expose
a CLI entrypoint calling `ignition.cli.main`:

```python
from pathlib import Path
from ignition.cli import main as ignition_main
from .recipes import RECIPES

def main(argv=None) -> int:
    return ignition_main(
        argv,
        recipes=RECIPES,
        prog="my-recipes",
        source_roots=(("my_recipes", Path(__file__).resolve().parent),),
    )
```

## Licensing and contributions

Project code is licensed under [Apache 2.0](LICENSE). Contributions require the
Developer Certificate of Origin sign-off described in
[CONTRIBUTING.md](CONTRIBUTING.md) and commit design review in
[docs/design-review.md](docs/design-review.md). Third-party attributions are
listed in [NOTICE](NOTICE); upstream terms remain applicable to third-party code
and assets.

The DeepSeek recipe assets retain their
[MIT license](hyperflare_recipes/recipes/deepseek41/assets/LICENSE). Upstream
chat templates are fetched with the model checkpoints and annotated locally
using bundled insertion patches. Gemma uses pinned Google sources, and Kimi K3 /
K3.1 segmented renderers are included as project code. See
[sampling and frontend assets](docs/model-development.md#sampling-and-frontend-assets).
