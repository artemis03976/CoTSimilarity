"""Write Base-correct prefix replay examples into each existing training fold."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiment_pipeline.aggregate import load_id_map, validate_records
from utils.artifacts import file_identity
from utils.config import load_experiment
from utils.io import read_json, read_jsonl, write_jsonl
from utils.scoring import SYMPY_VERSION, VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dspr_deepseek_replay.yaml")
    settings = load_experiment(parser.parse_args().config, "dspr")
    common = settings["common"]
    base_path = ROOT / settings["aggregation"]["base"]
    qc = read_json(base_path.with_name("generation_qc.json"))
    evaluator = qc.get("answer_evaluator", {})
    if (qc["run"]["model_name"] != common["model_name"] or qc["baseline"] != "base"
            or qc["mode"] != "greedy" or qc["status"] != "completed"
            or evaluator.get("sympy") != SYMPY_VERSION
            or evaluator.get("records_sha256") != file_identity(base_path)["sha256"]):
        raise ValueError(f"Expected scored greedy Base answers for {common['model_name']}: {base_path}")
    base = load_id_map(read_jsonl(base_path), base_path)
    canonical = ROOT / common["problem_dataset"]
    problems = load_id_map(read_jsonl(canonical), canonical)
    validate_records(base, set(problems), "base", 1, False)
    for fold in common["folds"]:
        fold_dir = ROOT / common["fold_root"] / f"fold_{fold}"
        train, val, test = (set(read_json(fold_dir / f"{split}_ids.json")["all"])
                            for split in ("train", "val", "test"))
        if train & (val | test):
            raise ValueError(f"Fold {fold} has overlapping training and held-out problem IDs")
        rows = []
        for pid in sorted(train):
            for variant in VARIANTS:
                item = base[pid][variant]
                sample, = item["samples"]
                if item["problem"].strip() != problems[pid][variant]["problem"].strip():
                    raise ValueError(f"Base prompt differs from canonical problem {pid}/{variant}")
                if sample["valid"] and sample["correct"]:
                    row = dict(problem_id=pid, variant_type=variant, problem=item["problem"], response=sample["response"])
                    if variant != "original":
                        row["target_alpha"] = float(variant == "hard")
                    rows.append(row)
        path = fold_dir / "replay.jsonl"
        if not path.exists():
            write_jsonl(path, rows)
        elif list(read_jsonl(path)) != rows:
            raise ValueError(f"Replay inputs changed for an existing split: {path}")
        print(f"{path}: {len(rows)} answers, {dict(Counter(row['variant_type'] for row in rows))}")


if __name__ == "__main__":
    main()
