"""Metrics over validated, question-specific sets of readings."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import mean

from mass_backends import builtin_readings, empirical_mass, evtools_backend, probly_checker

STATUSES = ("valid", "outside", "invalid", "unresolved", "multiple")
CELLS = (
    "coverage_lower", "coverage_point", "coverage_upper", "valid_rate",
    "lexical_unique_rate", "repetition_lower", "repetition_point", "repetition_upper",
    "target_lower", "target_point", "target_upper",
)
PAIRED = ("coverage_point", "valid_rate")


def reachable_counts(focals, ids):
    """Minimum/maximum attainable coverage, and expected split-mass coverage."""
    bits = {label: 1 << idx for idx, label in enumerate(ids)}
    reachable = {0}
    missing = dict.fromkeys(ids, 1.0)
    for focal in focals:
        reachable = {union | bits[label] for union in reachable for label in focal}
        for label in focal:
            missing[label] *= 1 - 1 / len(focal)
    lengths = [union.bit_count() / len(ids) for union in reachable]
    return min(lengths), sum(1 - value for value in missing.values()) / len(ids), max(lengths)


def agreement(first, second):
    common = len(first & second)
    return (int(len(first) == len(second) == common == 1),
            common / (len(first) * len(second)),
            int(common > 0))


def average_triples(rows):
    samples = list(rows)
    return tuple(map(mean, zip(*samples))) if samples else (None, None, None)


def cell(rows, ids, target, read_mass, check_probly):
    from lab import normalize
    counts = Counter(row["status"] for row in rows)
    focals = [frozenset(row["focal"]) for row in rows if row["status"] == "valid"]
    k = len(rows)
    rate = {f"{status}_rate": counts[status] / k for status in STATUSES}
    mass = empirical_mass(focals)
    labels = list(ids)
    mentions = read_mass(labels, mass)
    audit = {"probly_check": check_probly(labels, mass, mentions)} if check_probly else {}
    lo, point, hi = reachable_counts(focals, ids)
    rep_l, rep_p, rep_u = average_triples(agreement(a, b) for a, b in combinations(focals, 2))
    choices = {"target_lower": None, "target_point": None, "target_upper": None}
    if target is not None:
        choices = {
            "target_lower": sum(f == {target} for f in focals) / k,
            "target_point": sum(1 / len(f) for f in focals if target in f) / k,
            "target_upper": sum(target in f for f in focals) / k,
        }
    return {
        **rate, **choices, **audit, "coverage_lower": lo, "coverage_point": point, "coverage_upper": hi,
        "valid_draws": len(focals), "overlap_rate_among_valid":
            sum(len(f) > 1 for f in focals) / len(focals) if focals else None,
        "lexical_unique_rate": len({normalize(row["answer"]) for row in rows if row["answer"].strip()}) / k,
        "repetition_lower": rep_l, "repetition_point": rep_p, "repetition_upper": rep_u,
        "readings_conditional_on_valid": mentions,
        "truncated_rate": sum(bool(row.get("truncated")) for row in rows) / k,
        "mean_output_tokens": mean([row["output_tokens"] for row in rows])
            if all("output_tokens" in row for row in rows) else None,
    }, focals


def bootstrap(values, count, rng):
    if len(values) < 2:
        return None
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(count))
    return [samples[round(0.025 * (count - 1))], samples[round(0.975 * (count - 1))]]


def collect(items, path):
    from lab import read_rows
    groups = defaultdict(dict)
    for row in read_rows(path):
        qid, model, condition, draw = (row[key] for key in ("qid", "model", "condition", "draw"))
        target = row.get("target")
        frame = items[qid]["frame"]
        if (condition == "clarified" and target not in frame) or (condition != "clarified" and target is not None):
            raise ValueError(f"{qid}: clarified rows require a target interpretation; other conditions omit it")
        group = groups[qid, model, condition, target]
        if type(draw) is not int or draw < 1 or draw in group:
            raise ValueError(f"{qid}/{model}/{condition}/{target}: draw must be a unique positive integer")
        if not isinstance(row["answer"], str) or row["status"] not in STATUSES:
            raise ValueError(f"{qid}: answer must be text and status must be one of {STATUSES}")
        focal = row.get("focal", [])
        if (not isinstance(focal, list) or set(focal) - frame.keys() or len(set(focal)) != len(focal)
                or bool(focal) != (row["status"] == "valid")):
            raise ValueError(f"{qid}: valid rows need unique in-frame focal IDs; other statuses need an empty focal")
        group[draw] = {**row, "focal": focal}
    if not groups:
        raise ValueError("no response rows found")
    return groups


def summarize(rows, keys):
    result = {}
    for key in keys:
        samples = [row[key] for row in rows if row[key] is not None]
        result[key] = mean(samples) if samples else None
        result[f"{key}_n"] = len(samples)
    return result


def score(args):
    from lab import frames
    items = frames(args.frames)
    groups = collect(items, args.responses)
    rng = random.Random(args.seed)
    read_mass = evtools_backend() if args.mass_backend == "evtools" else builtin_readings
    check_probly = probly_checker(args.probly_max_allocations) if args.probly_check else None
    question_rows, summaries, cross_model, condition_deltas, incomplete = [], [], [], [], []
    for k in sorted(set(args.prefixes)):
        by_cell = defaultdict(dict)
        for (qid, model, condition, target), draws in sorted(groups.items()):
            if any(i not in draws for i in range(1, k + 1)):
                incomplete.append({"qid": qid, "model": model, "condition": condition, "target": target, "k": k})
                continue
            ids = items[qid]["frame"]
            try:
                metrics, focals = cell([draws[i] for i in range(1, k + 1)], ids, target, read_mass, check_probly)
            except ValueError as exc:
                raise ValueError(f"{qid}/{model}/{condition}/{target}, k={k}: {exc}") from exc
            entry = {"qid": qid, "model": model, "condition": condition, "target": target, "k": k, **metrics}
            question_rows.append(entry)
            by_cell[model, condition][qid, target] = metrics, focals

        for (model, condition), results in sorted(by_cell.items()):
            if condition == "clarified":
                # Macro-average target scores within each question first.
                per_question = defaultdict(list)
                for (qid, target), (metrics, _) in results.items():
                    per_question[qid].append(metrics)
                complete = [rows for qid, rows in per_question.items() if len(rows) == len(items[qid]["frame"])]
                keys = ("target_lower", "target_point", "target_upper", "valid_rate", "unresolved_rate")
                rows = [summarize(group, keys) for group in complete]
            else:
                rows = [metrics for metrics, _ in results.values()]
                keys = (*CELLS[:-3], *(f"{s}_rate" for s in STATUSES if s != "valid"),
                        "overlap_rate_among_valid", "truncated_rate", "mean_output_tokens")
            summaries.append({"model": model, "condition": condition, "k": k, "questions": len(rows),
                              **summarize(rows, keys)})

            base = by_cell.get((model, "plain"), {})
            if condition not in ("plain", "clarified") and base:
                common = sorted(results.keys() & base.keys())
                deltas = {}
                for metric in PAIRED:
                    values = [results[key][0][metric] - base[key][0][metric] for key in common]
                    deltas[metric] = {"change": mean(values) if values else None,
                                      "ci95": bootstrap(values, args.bootstrap, rng)}
                for bound, opposite in (("lower", "upper"), ("upper", "lower")):
                    values = [results[key][0][f"coverage_{bound}"] - base[key][0][f"coverage_{opposite}"]
                              for key in common]
                    deltas[f"coverage_{bound}"] = {"change": mean(values) if values else None,
                                                    "ci95": bootstrap(values, args.bootstrap, rng)}
                condition_deltas.append({"model": model, "condition": condition, "reference": "plain",
                                         "k": k, "paired_questions": len(common), **deltas})

        for (model_a, cond_a), (model_b, cond_b) in combinations(sorted(by_cell), 2):
            if cond_a != cond_b or cond_a == "clarified":
                continue
            first, second = by_cell[model_a, cond_a], by_cell[model_b, cond_b]
            pairs, chances = [], []
            overlap = sorted(first.keys() & second.keys())
            for key in overlap:
                focals_a, focals_b = first[key][1], second[key][1]
                if focals_a and focals_b:
                    pairs.append(average_triples(agreement(a, b) for a in focals_a for b in focals_b))
                    chances.append(1 / len(items[key[0]]["frame"]))
            lo, mid, hi = average_triples(pairs)
            differences = [triple[1] - chance for triple, chance in zip(pairs, chances)]
            ci = bootstrap(differences, args.bootstrap, rng)
            cross_model.append({"models": [model_a, model_b], "condition": cond_a, "k": k,
                                "shared_questions": len(overlap), "questions_with_valid_in_both": len(pairs),
                                "agreement_lower": lo, "agreement_point": mid, "agreement_upper": hi,
                                "label_shuffle_expectation": mean(chances) if chances else None,
                                "point_above_chance_ci95": ci})

    out = {"model_condition_summary": summaries, "paired_condition_deltas": condition_deltas,
           "cross_model": cross_model, "question_metrics": question_rows, "incomplete_prefixes": incomplete}
    Path(args.output).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
