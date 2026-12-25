# Does Plato's Key survive quantization?

[Plato's Key](https://arxiv.org/abs/2612.33762) (Stanford Hazy Research) moves a fact from one language model to another: take a hidden state from model A, apply one rotation and one scale factor, and write it into model B. Nothing is trained. The paper ran its models in bf16.

This repo tests the same transfer after both models' weights are quantized. It runs on a 16 GB Apple Silicon Mac, with no API costs.

**Result:** the transfer is unchanged at 8-bit, slightly weaker at 4-bit, less than half as accurate at 3-bit, and gone at 2-bit. The rotation fitted at 16-bit works about as well on the quantized models as one refitted for them.

![Transfer accuracy by precision](figures/chart.png)

## Results

Share of 522 test swaps per direction where the recipient gives the donor's fact.

| Both models at | Qwen → Granite, 16-bit rotation | Qwen → Granite, refitted | Granite → Qwen, 16-bit rotation | Granite → Qwen, refitted | Unaided recall, Qwen / Granite |
|---|---|---|---|---|---|
| 16-bit | 33.7% | – | 36.8% | – | 43.2% / 55.5% |
| 8-bit | 34.3% | 34.1% | 37.4% | 37.0% | 43.1% / 55.1% |
| 4-bit | 30.1% | 28.5% | 33.1% | 32.2% | 34.8% / 44.2% |
| 3-bit | 11.5% | 13.4% | 16.1% | 14.8% | 16.5% / 21.9% |
| 2-bit | 0% | 0% | 0% | 0% | 0% / 0% |

- Models: Qwen2.5-1.5B and Granite-3.1-2B (base).
- Every 95% interval for "16-bit rotation minus refitted" at 8, 4 and 3 bits includes zero. The widest runs from -4.1 to +3.7 points, so small differences can't be ruled out.
- Random rotations scored 1.3% or less here, and 1.7% or less in the replication.
- When only one model is quantized to 3-bit, quantizing the recipient costs 5 to 6.5 points more than quantizing the donor.

### Replication of the paper's numbers for this pair

| Direction | Transfer (ours / paper) | Recipient's own state (ours / paper) |
|---|---|---|
| Qwen → Granite | 33.9% / 33.9% | 44.8% / 43.6% |
| Granite → Qwen | 37.5% / 38.0% | 63.6% / 63.8% |

The 16-bit scores in the first table are up to 0.7 points lower than these. The likely cause is different batching of prompts.

## Run it

Needs an Apple Silicon Mac, Python 3.12, and about 10 GB of free disk space. Both models download without a Hugging Face account.

```bash
./setup.sh                              # fetches the upstream code at a fixed commit, installs into .venv
.venv/bin/python replicate.py           # about 10 minutes on an M5, plus model downloads
.venv/bin/python quantize.py --smoke --bits 16 4    # about 1 minute, checks the pipeline
.venv/bin/python quantize.py            # about 36 minutes on an M5
.venv/bin/python analyze.py             # tables with 95% intervals
.venv/bin/python make_chart.py
```

Run `replicate.py` first: `quantize.py` uses its cached recall results. If Python 3.12 isn't on your path as `python3.12`, run `PYTHON=/path/to/python3.12 ./setup.sh`.

`analyze.py` and `make_chart.py` work from the raw per-swap results in `results/`, so you can check the statistics without running any models.

## Method

- Facts, prompts, splits, grading and layers come from the [upstream repo](https://github.com/HazyResearch/platos-key) at commit `63d7a21`. We used the paper's selected layers and did not repeat the layer search.
- Weights are quantized and dequantized with MLX's affine quantizer (groups of 64), then run in PyTorch as bf16. Embeddings, the output head and activations are not quantized.
- The fit facts and test swaps are fixed from the 16-bit run, so every precision is scored on the same items.
- Intervals resample donor answers, because swaps that share an answer are not independent.

## Limitations

- One pair of small base models, one dataset of single facts, one random draw of test swaps.
- Test swaps use facts both models recalled at 16-bit, which may slightly favor the 16-bit score.
- This measures lost weight precision, not any particular runtime or file format. GPTQ, AWQ and other calibrated methods may do better, especially at 2-bit.
- PyTorch 2.16's CPU SVD sometimes returned wrong factors on our Mac. The upstream code detects this, and `common.py` then redoes the step with SciPy under the same check.

## Credit

The method, data and evaluation code are by the Plato's Key authors. Please cite [their paper](https://arxiv.org/abs/2612.33762). This is an independent test and is not affiliated with them.

MIT licensed. The upstream code is downloaded under its own MIT license and is not included here.
