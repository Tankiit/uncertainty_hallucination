# ACL QA homogenization lab

The planner inspects a GitHub repository or an existing Git checkout for reusable RSUQ interfaces and writes a commit-pinned experiment plan. The QA tools then prepare AmbigNQ frames, emit generation jobs and score reviewed responses. Python 3.10+ and Git are enough for the planner, preparation and evaluation.

```bash
python3 lab.py plan https://github.com/Tankiit/uncertainty_hallucination --output plan.md
python3 lab.py plan /path/to/uncertainty_hallucination --output plan.md
```

The planner checks for the named symbols at the selected commit. Its experiment recommendations are a curated ACL QA protocol. Other repositories get the same protocol with a reuse section limited to interfaces actually detected.

## Prepare a pilot

Download the official [AmbigNQ light release](https://nlp.cs.washington.edu/ambigqa/data/ambignq_light.zip) from the [dataset repository](https://github.com/shmsw25/AmbigQA). Extract its JSON files.

```bash
python3 lab.py prepare train_light.json pilot_frames.jsonl --limit 64
python3 lab.py prepare dev_light.json holdout_frames.jsonl --limit 300
python3 lab.py prepare dev_light.json single_controls.jsonl --single --limit 50
```

The preparer uses the first eligible published annotation as a provisional interpretation frame and preserves every annotation for review. Inspect and freeze the frame, including interpretation IDs, disambiguated questions and answer aliases, before scoring the holdout. For questions with competing annotations, reconcile interpretations and aliases under one documented rule. The single-answer control requires every annotation to specify one reading and share at least one normalized alias. Keep the pilot and holdout question IDs disjoint.

```bash
python3 lab.py jobs pilot_frames.jsonl pilot_jobs.jsonl --draws 16 --conditions plain \
  --models Qwen/Qwen2.5-7B-Instruct mistralai/Mistral-7B-Instruct-v0.3
python3 lab.py jobs holdout_frames.jsonl holdout_jobs.jsonl --draws 32
python3 lab.py jobs audit_frames.jsonl clarified_jobs.jsonl --conditions clarified --draws 8
```

The default model list includes Qwen2.5, Mistral and Llama. The default conditions are `plain`, `warm`, and `consider`. The clarified run uses a separately selected subset of the same frozen frames. Save it as `audit_frames.jsonl`. A clarified job carries the targeted interpretation ID as metadata and supplies only its disambiguated question to the model.

## Generate and review answers

Run the jobs on your preferred existing infrastructure. The output JSONL adds `answer` to each job. Preserve the `qid`, `model`, `condition`, `draw` and `target` fields as its key, along with seed, checkpoint revision, output token count, and truncation status. Keep all sampled outputs in the file, including those that cannot be validated.

An optional single-GPU runner requires a CUDA-enabled PyTorch install plus `transformers` and `huggingface_hub`. Authenticate with Hugging Face before using a gated model. Each invocation writes one completed shard.

```bash
python3 generate_hf.py pilot_jobs.jsonl qwen_plain_0000.jsonl \
  --model Qwen/Qwen2.5-7B-Instruct --condition plain --start 0 --count 128
```

For longer runs, reuse the immutable resolved revision recorded in the first shard via `--revision`. Combine only shards with different draw keys before scoring. The runner is deliberately sequential per GPU and uses deterministic per-job seeds, with exact reproducibility depending on runtime and hardware.

```bash
python3 lab.py label pilot_frames.jsonl raw_responses.jsonl candidate_labels.jsonl
python3 lab.py score pilot_frames.jsonl reviewed_labels.jsonl pilot_metrics.json --prefixes 4 8 16
```

The alias matcher is a starting point for annotation. Review unmatched, truncated and shared-alias outputs and audit accepted exact matches. Save reviewed rows with one of these status labels.

| Status | Focal list |
|---|---|
| `valid` | One or more interpretation IDs compatible with the same valid single answer |
| `outside` | Empty. This is a validated reading outside the frozen inventory |
| `invalid` | Empty. The response is judged factually invalid or gives no answer |
| `multiple` | Empty. The answer gives distinct alternatives despite the one-answer instruction |
| `unresolved` | Empty. Validation or assignment is still pending |

For each model and condition the scorer produces prefix coverage bounds, expected coverage under uniform focal-set splitting, validity, lexical diversity, within-model repetition, and per-reading belief/plausibility. It reports paired changes against plain decoding, plus model-pair agreement and a label-shuffle expectation. Coverage uses adjudicated in-frame answers over the first k draws. Repetition and agreement condition on having enough validated draws. Incomplete prefixes and sample sizes are reported explicitly. For clarified conditions, see the target recovery metrics. The outer bounds on coverage change account for assignment ambiguity in both conditions. Question-level bootstrap intervals on estimates or bound endpoints represent sampling variability. They do not account for unresolved outputs, frame incompleteness or annotation errors.

## Library-backed random sets

Use the pinned evtools backend for per-reading belief, plausibility and pignistic probability. The scorer builds one empirical mass function per question, model, condition and sampling prefix from validated in-frame draws.

```bash
python3 -m pip install -r requirements-evtools.txt
python3 lab.py score pilot_frames.jsonl reviewed_labels.jsonl pilot_metrics.json \
  --mass-backend evtools --prefixes 4 8 16
```

With Python 3.13 or newer, add the Probly check for the exact credal hull.

```bash
python3.13 -m pip install -r requirements-probly.txt
python3.13 lab.py score pilot_frames.jsonl reviewed_labels.jsonl pilot_metrics.json \
  --mass-backend evtools --probly-check --prefixes 4 8 16
```

The check compares Probly's lower and upper probabilities with singleton belief and plausibility. Each question-level result reports `passed`, `no_valid_draws`, or `allocation_limit`. The default limit is 4,096 allocations per cell and can be set with `--probly-max-allocations`. Keep coverage and cross-model agreement computed from the individual draws. The standard-library scorer is available by default without installing either check.

## Smoke test

The bundled files are synthetic examples for checking the workflow.

```bash
python3 lab.py prepare example/ambignq.json frames.jsonl
python3 lab.py jobs frames.jsonl demo_jobs.jsonl --draws 2 --conditions plain warm --models A B
python3 lab.py label frames.jsonl example/responses.jsonl demo_labels.jsonl
python3 lab.py score frames.jsonl demo_labels.jsonl demo_metrics.json --prefixes 1 2
```
