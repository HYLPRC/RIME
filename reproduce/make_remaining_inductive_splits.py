#!/usr/bin/env python3
"""Build semi-inductive cold-start splits for the remaining benchmark datasets."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


Triple = tuple[str, str, str]


@dataclass(frozen=True)
class SplitSpec:
    name: str
    input_dir: Path
    output_dir: Path
    target_relations: tuple[str, ...]
    split_side: str
    split_entity_label: str


SPECS = [
    SplitSpec(
        name="Disease-Gene",
        input_dir=Path("data/Disease-Gene"),
        output_dir=Path("data/Disease-Gene_inductive_disease_seed42"),
        target_relations=("disease_gene",),
        split_side="head",
        split_entity_label="disease heads",
    ),
    SplitSpec(
        name="lnctardppi",
        input_dir=Path("data/lnctardppi"),
        output_dir=Path("data/lnctardppi_inductive_head_seed42"),
        target_relations=(
            "ceRNA or sponge",
            "expression association",
            "interact with protein",
            "transcriptional regulation",
            "epigenetic regulation",
            "interact with mRNA",
        ),
        split_side="head",
        split_entity_label="target-file heads",
    ),
    SplitSpec(
        name="adrenal_gland_42",
        input_dir=Path("data/disease_files/adrenal_gland_42"),
        output_dir=Path("data/disease_files/adrenal_gland_42_inductive_disease_seed42"),
        target_relations=("indication", "contraindication", "off-label_use"),
        split_side="tail",
        split_entity_label="disease tails",
    ),
    SplitSpec(
        name="anemia_42",
        input_dir=Path("data/disease_files/anemia_42"),
        output_dir=Path("data/disease_files/anemia_42_inductive_disease_seed42"),
        target_relations=("indication", "contraindication", "off-label_use"),
        split_side="tail",
        split_entity_label="disease tails",
    ),
    SplitSpec(
        name="cardiovascular_42",
        input_dir=Path("data/disease_files/cardiovascular_42"),
        output_dir=Path("data/disease_files/cardiovascular_42_inductive_disease_seed42"),
        target_relations=("indication", "contraindication", "off-label_use"),
        split_side="tail",
        split_entity_label="disease tails",
    ),
    SplitSpec(
        name="cell_proliferation_42",
        input_dir=Path("data/disease_files/cell_proliferation_42"),
        output_dir=Path("data/disease_files/cell_proliferation_42_inductive_disease_seed42"),
        target_relations=("indication", "contraindication", "off-label_use"),
        split_side="tail",
        split_entity_label="disease tails",
    ),
    SplitSpec(
        name="mental_health_42",
        input_dir=Path("data/disease_files/mental_health_42"),
        output_dir=Path("data/disease_files/mental_health_42_inductive_disease_seed42"),
        target_relations=("indication", "contraindication", "off-label_use"),
        split_side="tail",
        split_entity_label="disease tails",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="Optional dataset names from the built-in specs.")
    return parser.parse_args()


def read_triples(path: Path) -> list[Triple]:
    triples = []
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise ValueError(f"{path}:{line_no} expected 3 tab-separated columns, got {len(parts)}")
            triples.append((parts[0], parts[1], parts[2]))
    return triples


def write_triples(path: Path, triples: list[Triple]) -> None:
    with path.open("w") as handle:
        for h, r, t in triples:
            handle.write(f"{h}\t{r}\t{t}\n")


def write_lines(path: Path, values: list[str]) -> None:
    with path.open("w") as handle:
        for value in values:
            handle.write(f"{value}\n")


def split_key(triple: Triple, side: str) -> str:
    if side == "head":
        return triple[0]
    if side == "tail":
        return triple[2]
    raise ValueError(f"Unsupported split side: {side}")


def split_entities(entities: set[str], seed: int, valid_ratio: float, test_ratio: float) -> tuple[set[str], set[str], set[str]]:
    if not 0 <= valid_ratio < 1 or not 0 <= test_ratio < 1 or valid_ratio + test_ratio >= 1:
        raise ValueError("valid/test ratios must be non-negative and sum to less than 1")
    ordered = sorted(entities)
    random.Random(seed).shuffle(ordered)
    n_valid = int(round(len(ordered) * valid_ratio))
    n_test = int(round(len(ordered) * test_ratio))
    n_train = len(ordered) - n_valid - n_test
    if min(n_train, n_valid, n_test) <= 0:
        raise ValueError(f"Split too small: train={n_train}, valid={n_valid}, test={n_test}")
    return set(ordered[:n_train]), set(ordered[n_train : n_train + n_valid]), set(ordered[n_train + n_valid :])


def stream_entities(path: Path) -> set[str]:
    nodes: set[str] = set()
    with path.open() as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                nodes.add(parts[0])
                nodes.add(parts[2])
    return nodes


def copy_metadata(input_dir: Path, output_dir: Path) -> list[str]:
    copied = []
    for src in input_dir.iterdir():
        if src.is_file() and src.suffix != ".txt":
            shutil.copy2(src, output_dir / src.name)
            copied.append(src.name)
    for name in ("entity_names.txt", "entity_types.txt", "entities.dict", "relations.dict"):
        src = input_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)
            copied.append(name)
    return sorted(set(copied))


def relation_counts(triples: list[Triple]) -> dict[str, int]:
    return dict(sorted(Counter(r for _, r, _ in triples).items()))


def average_targets_per_split_entity(triples: list[Triple], side: str) -> float:
    grouped: dict[str, set[str]] = defaultdict(set)
    for h, _, t in triples:
        key = h if side == "head" else t
        other = t if side == "head" else h
        grouped[key].add(other)
    if not grouped:
        return 0.0
    return sum(len(values) for values in grouped.values()) / len(grouped)


def make_split(spec: SplitSpec, seed: int, valid_ratio: float, test_ratio: float, overwrite: bool) -> dict[str, object]:
    if not spec.input_dir.exists():
        raise FileNotFoundError(spec.input_dir)
    if spec.output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{spec.output_dir} already exists; pass --overwrite")
        shutil.rmtree(spec.output_dir)
    spec.output_dir.mkdir(parents=True)

    train1_src = spec.input_dir / "train1.txt"
    if not train1_src.exists():
        raise FileNotFoundError(train1_src)
    shutil.copy2(train1_src, spec.output_dir / "train1.txt")

    target_source_files = [spec.input_dir / name for name in ("train2.txt", "valid.txt", "test.txt")]
    target_relations = set(spec.target_relations)
    all_target: list[Triple] = []
    non_target_from_target_files: list[Triple] = []
    original_counts = {}
    for path in target_source_files:
        triples = read_triples(path)
        original_counts[path.name] = {"lines": len(triples), "relations": relation_counts(triples)}
        for triple in triples:
            if triple[1] in target_relations:
                all_target.append(triple)
            else:
                non_target_from_target_files.append(triple)

    split_entities_all = {split_key(triple, spec.split_side) for triple in all_target}
    train_entities, valid_entities, test_entities = split_entities(
        split_entities_all, seed, valid_ratio, test_ratio
    )

    train_target: list[Triple] = []
    valid_target: list[Triple] = []
    test_target: list[Triple] = []
    for triple in all_target:
        key = split_key(triple, spec.split_side)
        if key in train_entities:
            train_target.append(triple)
        elif key in valid_entities:
            valid_target.append(triple)
        elif key in test_entities:
            test_target.append(triple)
        else:
            raise AssertionError(f"Unassigned split entity: {key}")

    if non_target_from_target_files:
        with (spec.output_dir / "train1.txt").open("a") as handle:
            for h, r, t in non_target_from_target_files:
                handle.write(f"{h}\t{r}\t{t}\n")

    write_triples(spec.output_dir / "train2.txt", train_target)
    write_triples(spec.output_dir / "valid.txt", valid_target)
    write_triples(spec.output_dir / "test.txt", test_target)

    if spec.name.endswith("_42"):
        for rel, filename in (
            ("indication", "test_indi.txt"),
            ("contraindication", "test_contra.txt"),
            ("off-label_use", "test_off.txt"),
        ):
            write_triples(spec.output_dir / filename, [triple for triple in test_target if triple[1] == rel])

    copied_metadata = copy_metadata(spec.input_dir, spec.output_dir)
    write_lines(spec.output_dir / "inductive_train_entities.txt", sorted(train_entities))
    write_lines(spec.output_dir / "inductive_valid_entities.txt", sorted(valid_entities))
    write_lines(spec.output_dir / "inductive_test_entities.txt", sorted(test_entities))

    train1_nodes = stream_entities(spec.output_dir / "train1.txt")
    train_target_nodes = {node for h, _, t in train_target for node in (h, t)}
    train_vocab = train1_nodes | train_target_nodes
    target_train_keys = {split_key(triple, spec.split_side) for triple in train_target}
    leakage = {
        "split_entity_sets_disjoint": not (
            train_entities & valid_entities or train_entities & test_entities or valid_entities & test_entities
        ),
        "no_valid_test_split_entity_target_in_train": not (target_train_keys & (valid_entities | test_entities)),
        "no_exact_valid_test_target_triple_in_train": not (set(train_target) & (set(valid_target) | set(test_target))),
        "metadata_files_preserved": bool(copied_metadata),
    }
    failed = [name for name, ok in leakage.items() if not ok]
    if failed:
        raise RuntimeError(f"{spec.name} leakage checks failed: {failed}")

    stats: dict[str, object] = {
        "name": spec.name,
        "input_dir": str(spec.input_dir),
        "output_dir": str(spec.output_dir),
        "seed": seed,
        "valid_ratio": valid_ratio,
        "test_ratio": test_ratio,
        "target_relations": list(spec.target_relations),
        "split_side": spec.split_side,
        "split_entity_label": spec.split_entity_label,
        "original": original_counts,
        "new_split": {
            "train_split_entities": len(train_entities),
            "valid_split_entities": len(valid_entities),
            "test_split_entities": len(test_entities),
            "train_target_triples": len(train_target),
            "valid_target_triples": len(valid_target),
            "test_target_triples": len(test_target),
            "train_relation_counts": relation_counts(train_target),
            "valid_relation_counts": relation_counts(valid_target),
            "test_relation_counts": relation_counts(test_target),
            "avg_targets_per_train_split_entity": average_targets_per_split_entity(train_target, spec.split_side),
            "avg_targets_per_valid_split_entity": average_targets_per_split_entity(valid_target, spec.split_side),
            "avg_targets_per_test_split_entity": average_targets_per_split_entity(test_target, spec.split_side),
            "valid_split_entities_with_auxiliary_edges": len(valid_entities & train1_nodes),
            "valid_split_entities_without_auxiliary_edges": len(valid_entities - train1_nodes),
            "test_split_entities_with_auxiliary_edges": len(test_entities & train1_nodes),
            "test_split_entities_without_auxiliary_edges": len(test_entities - train1_nodes),
            "valid_split_entities_new_vs_training_graph": len(valid_entities - train_vocab),
            "test_split_entities_new_vs_training_graph": len(test_entities - train_vocab),
            "non_target_triples_moved_to_train1": len(non_target_from_target_files),
        },
        "leakage_checks": leakage,
        "metadata_files_preserved": copied_metadata,
    }
    with (spec.output_dir / "inductive_split_stats.json").open("w") as handle:
        json.dump(stats, handle, indent=2, sort_keys=True)
        handle.write("\n")
    (spec.output_dir / "inductive_split_report.md").write_text(make_report(stats))
    return stats


def make_report(stats: dict[str, object]) -> str:
    split = stats["new_split"]
    return f"""# {stats["name"]} Inductive Split Report

- Path: `{stats["output_dir"]}`
- Input: `{stats["input_dir"]}`
- Target relations: {", ".join(stats["target_relations"])}
- Split unit: {stats["split_entity_label"]} (`{stats["split_side"]}`)
- Seed: `{stats["seed"]}`
- Validation ratio: `{stats["valid_ratio"]}`
- Test ratio: `{stats["test_ratio"]}`

## Definition

This is a semi-inductive cold-start split. The background graph in `train1.txt` is preserved, and target triples from the original `train2.txt`, `valid.txt`, and `test.txt` are reassigned by held-out split entities. Validation and test split entities have no target-relation triples in `train2.txt`, but they may still appear in the auxiliary/background graph.

## New Split

- Train split entities: {split["train_split_entities"]}
- Validation split entities: {split["valid_split_entities"]}
- Test split entities: {split["test_split_entities"]}
- Train target triples: {split["train_target_triples"]}
- Validation target triples: {split["valid_target_triples"]}
- Test target triples: {split["test_target_triples"]}
- Train relation counts: `{split["train_relation_counts"]}`
- Validation relation counts: `{split["valid_relation_counts"]}`
- Test relation counts: `{split["test_relation_counts"]}`
- Validation split entities with auxiliary edges: {split["valid_split_entities_with_auxiliary_edges"]}
- Test split entities with auxiliary edges: {split["test_split_entities_with_auxiliary_edges"]}

## Leakage Checks

- Split entity sets are disjoint: {stats["leakage_checks"]["split_entity_sets_disjoint"]}
- No validation/test split entity has target triples in training: {stats["leakage_checks"]["no_valid_test_split_entity_target_in_train"]}
- No exact validation/test target triple appears in training: {stats["leakage_checks"]["no_exact_valid_test_target_triple_in_train"]}
- Metadata files preserved: {stats["leakage_checks"]["metadata_files_preserved"]}
"""


def main() -> None:
    args = parse_args()
    specs = SPECS
    if args.only:
        wanted = set(args.only)
        specs = [spec for spec in SPECS if spec.name in wanted]
        missing = wanted - {spec.name for spec in specs}
        if missing:
            raise ValueError(f"Unknown specs requested: {sorted(missing)}")
    all_stats = []
    for spec in specs:
        stats = make_split(spec, args.seed, args.valid_ratio, args.test_ratio, args.overwrite)
        all_stats.append(stats)
        split = stats["new_split"]
        print(
            f"{spec.name}: train/valid/test target triples = "
            f"{split['train_target_triples']}/{split['valid_target_triples']}/{split['test_target_triples']}"
        )
    summary_path = Path("data/remaining_inductive_splits_seed42_summary.json")
    with summary_path.open("w") as handle:
        json.dump(all_stats, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Wrote summary: {summary_path}")


if __name__ == "__main__":
    main()
