# GPU energy measurements of Pie inferlets

How much GPU energy do prefix sharing and speculative decoding cost or save
inside [Pie](https://github.com/pie-project/pie), a programmable LLM serving
system? This repository has the measurement harness, the raw data and the
results for Pie at commit `050ad95` (Nov 13, 2026).

Two setups were measured in November 2026, reading the NVML energy counter
inside Modal containers:

- NVIDIA L4 with Qwen3.5-0.8B, 60 of 60 planned cells
- NVIDIA H100 with Qwen3-8B, 69 of 72 planned cells

**Results, method and limits are in [RESULTS.md](RESULTS.md).**

This is an independent measurement. It is not part of the Pie project and has
not been reviewed by its authors.

## Contents

| Path | What it is |
|---|---|
| `modal/e0_nvml_probe.py` | Checks that the NVML counters are readable in the container |
| `modal/e0_build_and_smoke.py` | Builds Pie from source with CUDA and runs a short smoke test |
| `modal/e2_energy.py` | The energy experiment harness |
| `modal/merge_h100.py` | Joins the three H100 result files |
| `modal/analyze_e2.py` | Prints the summaries from a result file |
| `inferlets/energy-prefix-tree/` | Variant of Pie's `prefix-tree-kv-cache` example with a fork-or-no-fork switch |
| `results/raw/` | One JSON file per run. Only the server log tail was removed |
| `results/e2_H100_merged.json` | The merged H100 data |
| `results/e2_L4_summary.txt`, `results/e2_H100_summary.txt` | Output of `analyze_e2.py` |

## Reproducing the summaries

This needs only Python 3.12, with no packages and no GPU:

```bash
python3 modal/analyze_e2.py results/raw/e2_full_L4.json
python3 modal/analyze_e2.py results/e2_H100_merged.json
```

## Rerunning the measurements

This needs a [Modal](https://modal.com) account and costs money. These runs came
to roughly $22 at November 2026 list prices, estimated from run times.

```bash
pip install modal==1.6.3
cd modal
modal run e0_build_and_smoke.py            # builds Pie into a Volume, then a smoke test
modal run e2_energy.py::build_variant      # builds the prefix-tree variant
modal run --detach e2_energy.py::full      # L4
modal run e2_energy.py::import_8b
modal run --detach e2_energy.py::full_h100 # H100
```

Results are written to the `pie-energy` Volume. Download one with
`modal volume get pie-energy results/<file> .`. If an H100 run stops early,
`modal run --detach e2_energy.py::resume_h100 --partial <file>` runs the missing cells, and `merge_h100.py` joins
the files:

```bash
cd results/raw
python3 ../../modal/merge_h100.py ../e2_H100_merged.json \
  A=e2_full_H100_A.json C=e2_resume_H100_C.json --replica B=e2_resume_H100_B.json
```

## How this was made

The harness, the inferlet variant, the analysis and the write-up were produced
with an AI coding assistant (Claude), directed by Prawal Pokharel.

## Licence

`inferlets/energy-prefix-tree` is adapted from Pie and is under the Apache
License 2.0. See the `LICENSE` and `NOTICE` files in that folder. No licence has
been chosen yet for the rest of the repository.
