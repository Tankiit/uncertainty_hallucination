"""Generate one shard of responses with a Hugging Face causal model."""
import argparse
from itertools import chain, islice
import json
from pathlib import Path
import tempfile

from lab import positive, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs")
    parser.add_argument("output")
    parser.add_argument("--model", required=True, help="exact model ID in the jobs file")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--condition", help="optional condition filter")
    parser.add_argument("--start", type=int, default=0, help="zero-based offset after filtering")
    parser.add_argument("--count", type=positive)
    parser.add_argument("--disable-thinking", action="store_true", help="for Qwen3 checkpoints")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        parser.error("output already exists; choose a fresh shard path")
    if args.start < 0:
        parser.error("--start must be nonnegative")

    import torch
    import transformers
    from huggingface_hub import model_info
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if not torch.cuda.is_available():
        parser.error("a CUDA device is required for this runner")
    matching = (job for job in read_rows(args.jobs) if job["model"] == args.model
                and (args.condition is None or job["condition"] == args.condition))
    stop = args.start + args.count if args.count is not None else None
    jobs = iter(islice(matching, args.start, stop))
    first = next(jobs, None)
    if first is None:
        parser.error("no jobs matched this shard")
    revision = model_info(args.model, revision=args.revision).sha
    if not revision:
        parser.error("the model revision could not be resolved to a commit")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, torch_dtype=dtype)
    model.to("cuda").eval()
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    scratch = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                                         delete=False) as file, torch.inference_mode():
            scratch = Path(file.name)
            for job in chain([first], jobs):
                set_seed(job["seed"])
                messages = [{"role": "user", "content": job["prompt"]}]
                template_options = {"enable_thinking": False} if args.disable_thinking else {}
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **template_options
                )
                inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
                continuation = model.generate(
                    **inputs, do_sample=True, temperature=job["temperature"], top_p=job["top_p"],
                    top_k=0, max_new_tokens=job["max_new_tokens"], pad_token_id=pad,
                    repetition_penalty=1.0,
                    min_new_tokens=0,
                )[0, inputs["input_ids"].shape[-1]:].tolist()
                terminated = bool(continuation) and continuation[-1] in eos_ids
                answer_ids = continuation[:-1] if terminated else continuation
                row = {
                    **job, "answer": tokenizer.decode(answer_ids, skip_special_tokens=True).strip(),
                    "output_tokens": len(answer_ids), "input_tokens": inputs["input_ids"].shape[-1],
                    "truncated": not terminated and len(continuation) >= job["max_new_tokens"],
                    "revision": revision, "torch_version": str(torch.__version__),
                    "transformers_version": transformers.__version__, "dtype": str(dtype),
                    "thinking_disabled": args.disable_thinking,
                }
                print(json.dumps(row, ensure_ascii=False), file=file)
        # Install the completed shard without overwriting a concurrent output.
        output.hardlink_to(scratch)
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
