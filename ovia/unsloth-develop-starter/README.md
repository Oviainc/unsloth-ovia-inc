# OVIA local fine tuning starter

The develop half of the Unsloth fork, ready to run. The fork holds the
upstream base. This kit is the OVIA layer on top: dataset preparation,
a hardware preflight, a run config, and a before and after evaluation
that turns a training run into proof a client can read.

Target on record: Qwen4 35B A3B, GGUF LoRA, documented at 8 GB VRAM
with 32 GB RAM, with free Colab and Kaggle notebooks beside the local
path. No figure from that announcement is repeated as an OVIA result.
Results count only when a saved run record from this kit shows them.

## Run order

1. `python3 preflight.py` on the machine that would train. It measures
   GPU, RAM and disk against the documented target and names the route:
   local, or the free notebook path. On the current VM it reports no
   GPU and about 8 GB RAM, so the local path is closed there and the
   notebook or workstation route is the honest one.
2. `python3 prepare_dataset.py data/sample.jsonl --out out`
   Validates rows, removes exact duplicates, flags rows carrying
   email or phone patterns for review, and splits train and eval
   deterministically by content hash. Rejects are counted with
   reasons in `out/stats.json`. Nothing is rewritten or invented.
   Swap the sample for client rows in the same shape: instruction,
   optional input, output, in English, French or Spanish.
3. Score the base model on `out/eval.jsonl` before any training:
   save its answers as predictions JSONL, then
   `python3 evaluate.py out/eval.jsonl predictions-base.jsonl`
4. Train with the upstream Qwen4 notebook or local guide, using
   `config.example.json` as the run record. Pin the exact checkpoint
   id from the guide at run time. Save the printed loss, wall time
   and peak VRAM exactly as they come out.
5. Score the tuned model on the same eval file and keep both scores
   with the exported adapter or GGUF file name and size. That pair,
   before and after on held-out rows, is the sales proof.

## Serving check, separate from training

Strata, reported Dec 18, 2026, runs Qwen4 35B A3B for inference on a
6 GiB GPU by keeping part of the model in system RAM and on disk, with
OpenAI and Anthropic compatible local endpoints for coding tools. That
lowers the serving bar only. Training still needs the documented
8 GB VRAM and 32 GB RAM target or the free notebook route.

Packs on record: Compact 11.49 GB, Balanced 22.64 GB, Ultra 28.08 GB,
each plus a lookup table of at least 11.52 GB, so Compact needs about
23 GB of disk before the application. Recommended GPU memory runs
12 GB, 24 GB and 32 GB by pack. A 6 GiB card starts the model with
more weight movement from RAM and disk, so speed is the tradeoff and
no speed figure counts until measured on the target machine.

Use in the proof: after training, serve the tuned model through the
local endpoint, score it on the same held-out eval file, and record
pack, disk, RAM, GPU and measured response time beside the score.

## What this kit does not do

It does not train, download weights, or quote performance. Training
runs through the upstream tooling under its own licence, on hardware
that meets the target or on the free notebook route. The sample data
is fictional and exists to prove the pipeline end to end.

## Tests

The five tests in `tests/test_kit.py` cover the split, duplicate and blank
handling, the messages input form, contact-detail flags, and scoring.
