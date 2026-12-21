# Which 80 experts would you keep?

I reduced the routed experts in Sarvam-105B-1711 from 128 to 80 per mixture-of-experts layer. A selection that looked good on math substantially changed the model’s distribution on Indic text. I tried reserving eight slots per layer for experts important to Indic text and measured the trade-off.

This repo lets you **rebuild the expert selections on a CPU** using the aggregate router statistics from my experiments. It includes a clean Python implementation of my selection rules, the reference selections and small evaluation tables. The actual model was evaluated separately.

## Run locally

Python 3.10 or newer. No third-party packages, GPU, login or network calls.

```bash
python selector.py --verify
python selector.py --domain math --keep 80 --output math80.json
python selector.py --domain code --keep 80 --output code80.json
python selector.py --domain math --keep 80 --no-indic
python results.py
python -m unittest -v
```

Verification checks 496 layer selections against the saved runs. The reference file is opened only during verification. Normal selection uses the statistics alone. The output JSON maps layer numbers to sorted original expert IDs. Existing output files are never overwritten.

## What changed

These are recorded, teacher-forced KL divergences from the full model to each pruned model on held-out positions. Lower means closer. The reference distribution and the pruned distribution are evaluated on the same prefixes.

| Target and selection | Target KL | Indic KL | General KL |
|---|---:|---:|---:|
| Math, no Indic allocation | 0.07560 | 8.69285 | 0.51328 |
| Math, eight reserved slots | 0.07972 | **0.92174** | 0.52681 |
| Code, no Indic allocation | 0.16996 | 8.40566 | 0.51943 |
| Code, blended allocation | 0.17161 | **0.86977** | 0.48751 |

The reserved slots made the math model substantially closer to the reference on Indic text. General-text KL rose slightly. On code, blending Indic mass into the common ranking worked well. These measurements do not establish real-world language quality. A separate generative evaluation of Indic tasks is still needed.

At 80 experts the selection removes 1,488 routed-expert instances across 31 layers. The experiment estimates 68.6B parameters remaining out of about 106B. The router still chooses eight active experts and the shared expert stays in place. Storage savings do not imply a proportional speed gain.

## Selection algorithm

The starting point is [REAP](https://arxiv.org/abs/2510.13999). My changes are a domain-aware ranking, explicit Indic allocation and checks for specialist experts that could otherwise be lost.

1. For each layer, accumulate the routing weight times the output-vector norm for each routed expert. Divide by tokens in each corpus half, including tokens that did not use that expert. Add the two normalised halves. A rare expert with a large conditional mean therefore competes on total contribution.
2. For the math recipe, select 56 experts using a 70/30 math/general blend. Add 16 by remaining math score, then eight by Indic score. For code, select 64 with a 60/20/20 code/general/Indic blend and add 16 by code score. Only the core size varies with the total budget.
3. Check the dropped share of router-weighted mass around reasoning closure, sequence endings and domain-specific structure. If a share exceeds 1.25 times the loss on reasoning tokens plus 0.02, swap the most important dropped specialist for the lowest-ranked unprotected expert by domain score. Make at most two swaps per class. The coefficients and limits are experimental choices.

The reference set contains two recipes at 72, 80, 88, 96, 104, 112 and 120 experts, plus two 80-expert baselines without Indic allocation. Other budgets can be explored. They have no measured quality result here.

## How much do decoding limits matter?

At temperature 1.0, the pruned NVFP4 math model produced 108 correct completions in 120 attempts on 30 AIME 2025 problems. This is average sample accuracy, with four samples per problem. The four attempts on one problem are correlated. The script resamples whole problems for the uncertainty interval.

| Recorded completion length allowed | Correct completions | Share of all attempts |
|---|---:|---:|
| 16,384 tokens | 80 | 66.7% |
| 32,768 tokens | 102 | 85.0% |
| 65,536 tokens | 108 | 90.0% |

This is a replay of observed lengths. A shorter budget could change how a model answers. HMMT February 2025 produced 23 correct answers on 30 questions. The code model passed 10/10 easy, 8/10 medium and 5/10 hard problems in a small LiveCodeBench slice. The raw score of 76.7% becomes about 71% with an illustrative 24/31/45 difficulty mix. The slice used a simplified grader. There is no matched full-size generation control in this repo.

## Data and limits

- [Sarvam BF16](https://huggingface.co/sarvamai/sarvam-105b-1711-bf16), revision `a57c9d7a039433d097809c065ab6e71890950fd5`, supplied calibration statistics. Generation used the [NVFP4 release](https://huggingface.co/sarvamai/sarvam-105b-1711). See [Sarvam’s release notes](https://www.sarvam.ai/blogs/sarvam-105b-1711).
- `data/router.csv.gz` contains 31 × 128 aggregate rows from roughly seven million tokens of math, code, general and Indic text. Inputs included Nemotron Math, OpenMathReasoning, OpenR1, Codeforces reasoning traces, OpenThoughts, SmolTalk and FineWeb2. Ten Indic languages contributed calibration tokens. The Indic screen covered Hindi, Tamil and Bengali.
- `data/reference.json.gz` contains expert indices. [screen.csv](data/screen.csv) contains 18 historical measurements. [generation.csv](data/generation.csv) contains 180 anonymised scalar outcomes. The latter includes no questions, solutions, reasoning traces or judge cases.
- For another calibration file, use `--stats my_stats.csv`. Use one row per layer and expert, one-based layer IDs and zero-based expert IDs. Supply the four normalised contribution columns and raw structural mass columns listed in `selector.FIELDS`. Use the same scale within a domain for all four of its structural columns.
- The released code reproduces the selection and the analysis of logged evaluations. Collecting statistics, slicing weight tensors and rerunning model inference require the separate GPU pipeline. No checkpoint is distributed.

Garvin Bhati · December 2026
