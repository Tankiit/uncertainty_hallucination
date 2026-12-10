"""Plan and score a QA homogenization study. Python 3.10+."""
import argparse
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unicodedata

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/Tankiit/uncertainty_hallucination"
MODELS = (
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "meta-llama/Llama-3.1-8B-Instruct",
)
PROMPT = "Give exactly one short factual answer. Output the answer only."
CONDITIONS = {
    "plain": (0.7, PROMPT),
    "warm": (1.0, PROMPT),
    "consider": (0.7, "Consider the possible meanings silently. " + PROMPT),
    "clarified": (0.7, PROMPT),
}
REUSE = {
    "rsuq/align.py": ("map_span_to_tokens", "Reuse answer-span alignment for optional hidden-state checks."),
    "rsuq/extract.py": ("collect_states", "Adapt state collection for generated answers if a representation ablation is needed."),
    "rsuq/core/frame.py": ("ContextFrame", "Use the per-context frame interface as a design reference. Implement overlapping interpretation sets separately."),
    "rsuq/core/beliefs.py": ("pignistic", "Cross-check the point baseline concept. The existing partition-based tensor implementation has a different frame."),
    "rsuq/core/signals.py": ("credal_width", "Use the width implementation only when reproducing the partition baseline."),
    "rsuq/diagnostics/__init__.py": ("bootstrap_ci", "Reuse the bootstrap pattern with whole questions as resampling units."),
    "rsuq/qa_data.py": ("load_qa_instances", "Use the data-loading style. Add an AmbigNQ interpretation adapter."),
    "analyse_hf.py": ("load_states", "Reuse model and cache conventions when available. Start with fresh one-answer generations."),
}


def git(*args):
    result = subprocess.run(["git", *args], text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "git command failed")
    return result.stdout.strip()


def inspect_checkout(path, link=None):
    anchor = git("-C", str(path), "rev-parse", "HEAD")
    paths = set(git("-C", str(path), "ls-tree", "-r", "--name-only", anchor).splitlines())
    evidence = []
    for name, (symbol, advice) in REUSE.items():
        if name in paths and re.search(
            rf"^(?:class|def) {re.escape(symbol)}\b",
            git("-C", str(path), "show", f"{anchor}:{name}"),
            re.MULTILINE,
        ):
            label = f"`{name}`"
            if link:
                label = f"[{name}]({link}/blob/{anchor}/{name})"
            evidence.append(f"| {label} | `{symbol}` | {advice} |")
    return anchor, paths, evidence


def plan(args):
    source = args.source
    remote = re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/?", source, re.ASCII)
    if remote:
        source = source.rstrip("/").removesuffix(".git")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "repo"
            git("clone", "--quiet", "--depth", "1", "--no-checkout", "--", source + ".git", str(path))
            anchor, paths, evidence = inspect_checkout(path, source)
    else:
        path = Path(source)
        if not path.is_dir():
            raise ValueError("Provide a GitHub HTTPS repository URL or a local Git checkout")
        try:
            origin = git("-C", str(path), "remote", "get-url", "origin")
        except ValueError:
            origin = ""
        link = origin.rstrip("/").removesuffix(".git")
        if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", link, re.ASCII):
            link = None
        anchor, paths, evidence = inspect_checkout(path, link)
    label = f"[{source}]({source})" if remote else f"`{source}`"
    provenance = [
        f"Repository inspected · {label}",
        f"Commit · `{anchor}` ({len(paths):,} tracked paths)",
        "",
        "| Path | Verified symbol | ACL use |",
        "|---|---|---|",
        *evidence,
    ]
    if not evidence:
        provenance.append("| — | — | No known RSUQ interfaces detected. Use the standalone QA workflow. |")
    protocol = (ROOT / "protocol.md").read_text(encoding="utf-8")
    heading, rest = protocol.split("\n", 1)
    report = heading + "\n\n" + "\n".join(provenance) + "\n" + rest
    if args.output:
        Path(args.output).write_text(report, encoding="utf-8")
    else:
        print(report, end="")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    with open(path, encoding="utf-8") as file:
        for index, line in enumerate(file, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("each JSONL line must be an object")
                    yield row
                except ValueError as exc:
                    raise ValueError(f"{path}:{index}: {exc}") from exc


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=file)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().strip()
    return " ".join(text.rstrip(".!?").split())


def prepare(args):
    eligible = {}
    seen = set()
    for item in read_json(args.input):
        qid = item["id"]
        if qid in seen:
            raise ValueError(f"duplicate question ID {qid}")
        seen.add(qid)
        for index, annotation in enumerate(item["annotations"]):
            if annotation["type"] != ("singleAnswer" if args.single else "multipleQAs"):
                continue
            pairs = annotation.get("qaPairs", [{"question": item["question"], "answer": annotation.get("answer", [])}])
            if not (len(pairs) == 1 if args.single else 2 <= len(pairs) <= args.max_frame):
                continue
            if args.single:
                annotations = item["annotations"]
                if any(a["type"] != "singleAnswer" for a in annotations):
                    continue
                aliases = [{normalize(alias) for alias in a["answer"]} for a in annotations]
                if not set.intersection(*aliases):
                    continue
            if any(not p["answer"] or not p["question"].strip() for p in pairs):
                continue
            eligible[qid] = {
                "qid": qid,
                "question": item["question"],
                "source_annotation": index,
                "source_annotations": item["annotations"],
                "frame": {
                    f"i{j}": {"question": pair["question"], "aliases": pair["answer"]}
                    for j, pair in enumerate(pairs, 1)
                },
            }
            break
    ids = sorted(eligible)
    if args.limit:
        if len(ids) < args.limit:
            raise ValueError(f"requested {args.limit} questions but only {len(ids)} qualified")
        ids = sorted(random.Random(args.seed).sample(ids, args.limit))
    if not ids:
        raise ValueError("no eligible questions found")
    write_rows(args.output, (eligible[qid] for qid in ids))
    print(f"Prepared {len(ids)} questions with provisional frames.", file=sys.stderr)


def frames(path):
    items = {}
    for item in read_rows(path):
        qid = item["qid"]
        if qid in items or not item["frame"] or len(item["frame"]) > 12:
            raise ValueError(f"{qid}: expected a unique question and a frame with 1 to 12 interpretations")
        items[qid] = item
    if not items:
        raise ValueError("no question frames found")
    return items


def make_jobs(args):
    rng = random.Random(args.seed)
    for qid, item in frames(args.frames).items():
        for model in dict.fromkeys(args.models):
            for condition in dict.fromkeys(args.conditions):
                temp, instruction = CONDITIONS[condition]
                targets = item["frame"] if condition == "clarified" else {None: item}
                for target, variant in targets.items():
                    for draw in range(1, args.draws + 1):
                        yield {
                            "qid": qid, "model": model, "condition": condition,
                            "target": target, "draw": draw, "seed": rng.getrandbits(32),
                            "temperature": temp, "top_p": 0.95, "max_new_tokens": 40,
                            "prompt": instruction + "\n\nQuestion: " + variant["question"],
                        }


def label(args):
    items = frames(args.frames)
    def labeled():
        for row in read_rows(args.responses):
            if "status" in row or "focal" in row:
                raise ValueError("label expects unlabeled responses")
            frame = items[row["qid"]]["frame"]
            answer = normalize(row["answer"])
            matched = [
                key for key, info in frame.items()
                if answer and any(answer == normalize(alias) for alias in info["aliases"])
            ]
            if row.get("truncated"):
                matched = []
            status = "valid" if matched else "unresolved"
            yield {**row, "status": status, "focal": matched, "annotation": "exact_alias"}
    write_rows(args.output, labeled())


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main():
    from scoring import score
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    parser = commands.add_parser("plan", help="inspect a GitHub repository or checkout and recommend experiments")
    parser.add_argument("source", nargs="?", default=REPO)
    parser.add_argument("--output")
    parser.set_defaults(run=plan)
    parser = commands.add_parser("prepare", help="prepare reference frames from the official AmbigNQ JSON")
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--limit", type=positive)
    parser.add_argument("--max-frame", type=int, choices=range(2, 13), default=8)
    parser.add_argument("--single", action="store_true", help="prepare consensus single-reading controls")
    parser.add_argument("--seed", type=int, default=27)
    parser.set_defaults(run=prepare)
    parser = commands.add_parser("jobs", help="emit generation prompts and reproducible draw keys")
    parser.add_argument("frames")
    parser.add_argument("output")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=("plain", "warm", "consider"))
    parser.add_argument("--draws", type=positive, default=16)
    parser.add_argument("--seed", type=int, default=27)
    parser.set_defaults(run=lambda args: write_rows(args.output, make_jobs(args)))
    parser = commands.add_parser("label", help="assign exact aliases and flag remaining answers for review")
    parser.add_argument("frames")
    parser.add_argument("responses")
    parser.add_argument("output")
    parser.set_defaults(run=label)
    parser = commands.add_parser("score", help="compute coverage, concentration and agreement")
    parser.add_argument("frames")
    parser.add_argument("responses")
    parser.add_argument("output")
    parser.add_argument("--prefixes", type=positive, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--bootstrap", type=positive, default=1000)
    parser.add_argument("--mass-backend", choices=("builtin", "evtools"), default="builtin",
                        help="backend for per-reading belief, plausibility and pignistic probability")
    parser.add_argument("--probly-check", action="store_true",
                        help="cross-check mass-function bounds against the exact credal hull")
    parser.add_argument("--probly-max-allocations", type=positive, default=4096,
                        help="skip the Probly check when the number of allocations exceeds this value")
    parser.add_argument("--seed", type=int, default=27)
    parser.set_defaults(run=score)
    args = cli.parse_args()
    try:
        if args.command in {"prepare", "jobs", "label", "score"}:
            output = Path(args.output).resolve()
            inputs = [getattr(args, name) for name in ("input", "frames", "responses")
                      if hasattr(args, name)]
            if output in {Path(path).resolve() for path in inputs}:
                raise ValueError("use a different path for the output and inputs")
        args.run(args)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        cli.exit(1, f"{args.command}: {exc}\n")


if __name__ == "__main__":
    main()
