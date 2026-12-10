"""DeepSeek Base-correct replay pilot on fold 0's internal validation groups."""

import argparse
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiment_pipeline.aggregate import load_id_map, validate_records
from experiment_pipeline.common import VARIANTS
from experiment_pipeline.evaluate import resolve_checkpoint, resolve_reference_fold
from utils.artifacts import file_identity
from utils.config import load_experiment
from utils.io import read_json, read_jsonl, write_json, write_jsonl
from utils.scoring import SYMPY_VERSION

CONFIG = ROOT / "configs/dspr_deepseek_replay.yaml"
SETTINGS = load_experiment(CONFIG, "dspr")
COMMON = SETTINGS["common"]
FOLDS = ROOT / COMMON["fold_root"]
REPLAY_INPUTS = ROOT / SETTINGS["training"]["prefix_replay_root"]
BASE = ROOT / SETTINGS["aggregation"]["base"]
PILOT = ROOT / COMMON["result_root"] / "validation_fold_0"


def fold_ids(fold, split):
    return set(read_json(FOLDS / f"fold_{fold}" / f"{split}_ids.json")["all"])


def scored_base():
    qc = read_json(BASE.with_name("generation_qc.json"))
    evaluator = qc.get("answer_evaluator", {})
    if (qc["run"]["model_name"] != COMMON["model_name"] or qc["baseline"] != "base"
            or qc["mode"] != "greedy" or qc["status"] != "completed"
            or evaluator.get("sympy") != SYMPY_VERSION
            or evaluator.get("records_sha256") != file_identity(BASE)["sha256"]):
        raise ValueError(f"Expected the completed DeepSeek greedy Base scored with SymPy {SYMPY_VERSION}: {BASE}")
    return load_id_map(read_jsonl(BASE), BASE)


def prepare():
    base = scored_base()
    canonical = ROOT / COMMON["problem_dataset"]
    problems = load_id_map(read_jsonl(canonical), canonical)
    validate_records(base, set(problems), "base", 1, False)
    for fold in COMMON["folds"]:
        train_ids = fold_ids(fold, "train")
        if train_ids & (fold_ids(fold, "val") | fold_ids(fold, "test")):
            raise ValueError(f"Fold {fold} has overlapping training and held-out problem IDs")
        rows = []
        for pid in sorted(train_ids):
            for variant in VARIANTS:
                item = base[pid][variant]
                sample, = item["samples"]
                if item["problem"].strip() != problems[pid][variant]["problem"].strip():
                    raise ValueError(f"Base prompt differs from canonical problem {pid}/{variant}")
                if not (sample["valid"] and sample["correct"]):
                    continue
                row = dict(problem_id=pid, variant_type=variant, problem=item["problem"], response=sample["response"])
                if variant != "original":
                    row["target_alpha"] = float(variant == "hard")
                rows.append(row)
        path = REPLAY_INPUTS / f"fold_{fold}.jsonl"
        if not path.exists():
            write_jsonl(path, rows)
        elif list(read_jsonl(path)) != rows:
            raise ValueError(f"Replay inputs changed for an existing experiment: {path}")
        counts = Counter(row["variant_type"] for row in rows)
        print(f"fold {fold}: {len(rows)} replay answers, {len({r['problem_id'] for r in rows})} groups, {dict(counts)}")
    print(f"Training-machine inputs: {REPLAY_INPUTS.relative_to(ROOT)}")


def run(gpu):
    if not (REPLAY_INPUTS / "fold_0.jsonl").is_file():
        prepare()
    reference = load_experiment(ROOT / "configs/dspr_deepseek.yaml", "dspr")["common"]
    weights, _, saved_command = resolve_reference_fold(
        ROOT / reference["result_root"], ROOT / reference["checkpoint_root"], 0, sorted(fold_ids(0, "test")),
    )
    replay_fold = ROOT / COMMON["checkpoint_root"] / "fold_0"
    status = replay_fold / "run_status.json"
    if not status.exists() or read_json(status)["status"] != "succeeded":
        subprocess.run([sys.executable, "scripts/train_kfold.py", "dspr", "--config", str(CONFIG),
                        "--folds", "0", "--gpus", gpu], cwd=ROOT, check=True)
    replay_weights, _ = resolve_checkpoint(replay_fold)
    val_ids = fold_ids(0, "val")
    canonical = ROOT / COMMON["problem_dataset"]
    problems = load_id_map(read_jsonl(canonical), canonical)
    inputs = PILOT / "problems.jsonl"
    write_jsonl(inputs, (problems[pid] for pid in sorted(val_ids)))
    for label, checkpoint in [("original_dspr", weights), ("replay_dspr", replay_weights)]:
        dest = PILOT / label
        qc = dest / "generation_qc.json"
        if qc.is_file():
            previous = read_json(qc)
            if previous["run"]["checkpoint"] != str(checkpoint):
                raise ValueError(f"Existing pilot output belongs to another checkpoint: {dest}")
            if previous["status"] == "completed":
                records = load_id_map(read_jsonl(dest / "all_records.jsonl"), dest)
                if set(records) != val_ids or previous["generations"] != len(val_ids) * len(VARIANTS):
                    raise ValueError(f"Existing pilot output does not cover the validation set: {dest}")
                continue
        command = [sys.executable, str(ROOT / "scripts/inference.py"), *saved_command[2:]]
        for option, value in [("--checkpoint", checkpoint), ("--data_path", inputs), ("--output_dir", dest)]:
            command[command.index(option) + 1] = str(value)
        command.remove("--emit-progress-events")
        print(f"{label}: greedy generation on {len(val_ids)} validation groups", flush=True)
        subprocess.run(command, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, check=True)
    print(f"Copy {PILOT.relative_to(ROOT)} to the scoring machine, then run "
          "python scripts/run_deepseek_prefix_pilot.py score")


def score():
    ids = fold_ids(0, "val")
    base = scored_base()
    records = {"base": {pid: base[pid] for pid in ids}}
    dirs = [PILOT / name for name in ("original_dspr", "replay_dspr")]
    for path in dirs:
        qc = read_json(path / "generation_qc.json")
        if qc["status"] != "completed" or qc["generations"] != len(ids) * len(VARIANTS):
            raise ValueError(f"Incomplete pilot generation: {path}")
    subprocess.run([sys.executable, "scripts/score_answers.py", *map(str, dirs)], cwd=ROOT, check=True)
    for path in dirs:
        current = load_id_map(read_jsonl(path / "all_records.jsonl"), path)
        validate_records(current, ids, path.name, 1, True)
        for pid in ids:
            for variant in VARIANTS:
                for key in ("problem", "ground_truth", "ground_truth_type"):
                    if current[pid][variant][key] != base[pid][variant][key]:
                        raise ValueError(f"Mismatched {key} at {pid}/{variant} in {path}")
        records[path.name] = current

    summary = {}
    for label in ("overall", *VARIANTS):
        variants = VARIANTS if label == "overall" else (label,)
        correct = {name: {(pid, v) for pid in ids for v in variants if rows[pid][v]["samples"][0]["correct"]}
                   for name, rows in records.items()}
        base_hits, old, new = (correct[name] for name in ("base", "original_dspr", "replay_dspr"))
        summary[label] = {
            "answers": len(ids) * len(variants), "correct": {k: len(v) for k, v in correct.items()},
            "regained_base_correct_lost_by_original_dspr": len((base_hits - old) & new),
            "base_correct_lost_by_original_dspr": len(base_hits - old),
            "original_dspr_gains_retained": len((old - base_hits) & new),
            "original_dspr_gains_total": len(old - base_hits),
            "replay_gains_vs_base": len(new - base_hits), "replay_losses_vs_base": len(base_hits - new),
        }
        print(f"{label} (n={summary[label]['answers']}): {summary[label]['correct']}")
    totals = summary["overall"]["correct"]
    advance = totals["replay_dspr"] > max(totals["base"], totals["original_dspr"])
    paired = summary["overall"]
    print(f"Recovered {paired['regained_base_correct_lost_by_original_dspr']}/"
          f"{paired['base_correct_lost_by_original_dspr']} original DSPR losses and retained "
          f"{paired['original_dspr_gains_retained']}/{paired['original_dspr_gains_total']} original DSPR gains.")
    write_json(PILOT / "comparison.json", {
        "fold": 0, "split": "validation", "advance_to_five_folds": advance, "results": summary,
    })
    print(f"Advance to five folds: {advance}. Paired results: {PILOT / 'comparison.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "score"), nargs="?", default="run")
    parser.add_argument("--gpu", default="0", help="Physical GPU for training and generation")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "score":
        score()
    else:
        run(args.gpu)


if __name__ == "__main__":
    main()
