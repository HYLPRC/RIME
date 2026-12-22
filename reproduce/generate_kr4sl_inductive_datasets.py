#!/usr/bin/env python3
"""Generate BioPathNet-compatible inductive datasets from KR4SL inductive data."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd


Triple = Tuple[str, str, str]


DEFAULT_SOURCE = Path("data/KR4SL/data")
DEFAULT_SCORE_FILE = Path("data/Human_SL.csv")


@dataclass(frozen=True)
class EntityRecord:
    name: str
    source_id: str
    type_name: str


def read_triples(path: Path) -> List[Triple]:
    triples: List[Triple] = []
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"{path}:{line_no} expected 3 columns, found {len(parts)}")
            triples.append((parts[0], parts[1], parts[2]))
    return triples


def write_triples(path: Path, triples: Sequence[Triple]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerows(triples)


def read_entities(path: Path) -> Dict[str, EntityRecord]:
    entities: Dict[str, EntityRecord] = {}
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 3:
                raise ValueError(f"{path}:{line_no} expected 3 columns, found {len(parts)}")
            entities[parts[0]] = EntityRecord(parts[0], parts[1], parts[2])
    return entities


def read_relations(path: Path) -> Dict[str, int]:
    relations: Dict[str, int] = {}
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 2:
                raise ValueError(f"{path}:{line_no} expected 2 columns, found {len(parts)}")
            relations[parts[0]] = int(parts[1])
    return relations


def pair_key(a: str, b: str) -> Tuple[str, str]:
    return tuple(sorted((a, b)))


def load_score_map(score_file: Path) -> Dict[Tuple[str, str], float]:
    raw = pd.read_csv(score_file, encoding="utf-8-sig")
    required = {"n1.name", "n2.name", "r.statistic_score"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{score_file} is missing required columns: {sorted(missing)}")

    scores: Dict[Tuple[str, str], float] = {}
    for row in raw[["n1.name", "n2.name", "r.statistic_score"]].itertuples(index=False):
        h, t, score = row
        if pd.isna(h) or pd.isna(t) or pd.isna(score):
            continue
        key = pair_key(str(h), str(t))
        value = float(score)
        scores[key] = max(scores.get(key, value), value)
    return scores


def filter_by_threshold(
    triples: Sequence[Triple],
    threshold: float,
    score_map: Dict[Tuple[str, str], float],
) -> Tuple[List[Triple], Counter]:
    stats = Counter()
    if threshold <= 0.0:
        stats["kept_threshold_disabled"] = len(triples)
        return list(triples), stats

    kept: List[Triple] = []
    for h, r, t in triples:
        if r != "SL_GsG":
            kept.append((h, r, t))
            stats["kept_non_sl"] += 1
            continue
        score = score_map.get(pair_key(h, t))
        if score is None:
            kept.append((h, r, t))
            stats["kept_no_score"] += 1
        elif score >= threshold:
            kept.append((h, r, t))
            stats["kept_score_ge_threshold"] += 1
        else:
            stats["removed_score_lt_threshold"] += 1
    return kept, stats


def entities_in_triples(triples: Iterable[Triple]) -> Set[str]:
    entities: Set[str] = set()
    for h, _, t in triples:
        entities.add(h)
        entities.add(t)
    return entities


def undirected_sl_pairs(triples: Iterable[Triple]) -> Set[Tuple[str, str]]:
    return {pair_key(h, t) for h, r, t in triples if r == "SL_GsG"}


def write_entity_files(output_dir: Path, entities: Dict[str, EntityRecord], used_entities: Set[str]) -> None:
    missing = sorted(used_entities - set(entities))
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(f"{len(missing)} output entities are missing from KR4SL entities.txt files: {preview}")

    records = [entities[name] for name in sorted(used_entities, key=lambda n: (entities[n].type_name, n))]
    type_ids: Dict[str, int] = {}
    for record in records:
        if record.type_name not in type_ids:
            type_ids[record.type_name] = len(type_ids)

    with (output_dir / "entity_names.txt").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for record in records:
            writer.writerow([record.name, record.name])

    with (output_dir / "entity_types.txt").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for record in records:
            writer.writerow([record.name, type_ids[record.type_name]])

    with (output_dir / "entities.dict").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for idx, record in enumerate(records):
            writer.writerow([idx, record.name])


def write_relation_dict(output_dir: Path, triples_by_file: Dict[str, List[Triple]]) -> None:
    relations = sorted({r for triples in triples_by_file.values() for _, r, _ in triples})
    with (output_dir / "relations.dict").open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for idx, relation in enumerate(relations):
            writer.writerow([idx, relation])


def split_train_graph(triples: Sequence[Triple]) -> Tuple[List[Triple], List[Triple]]:
    train1 = [triple for triple in triples if triple[1] != "SL_GsG"]
    train2 = [triple for triple in triples if triple[1] == "SL_GsG"]
    return train1, train2


def dataset_stats(output_dir: Path, triples_by_file: Dict[str, List[Triple]]) -> Dict[str, object]:
    train = triples_by_file["train1.txt"] + triples_by_file["train2.txt"]
    valid = triples_by_file["valid.txt"]
    test = triples_by_file["test.txt"]
    test_graph = triples_by_file["test_graph.txt"]
    ind_valid = triples_by_file["ind_valid.txt"]

    train_entities = entities_in_triples(train)
    valid_entities = entities_in_triples(valid)
    test_entities = entities_in_triples(test)
    all_entities = entities_in_triples(tr for triples in triples_by_file.values() for tr in triples)
    all_relations = {r for triples in triples_by_file.values() for _, r, _ in triples}

    train_message_pairs = undirected_sl_pairs(train)
    test_message_pairs = undirected_sl_pairs(test_graph)
    valid_pairs = undirected_sl_pairs(valid)
    test_pairs = undirected_sl_pairs(test)
    ind_valid_pairs = undirected_sl_pairs(ind_valid)

    return {
        "output_dir": str(output_dir),
        "num_entities": len(all_entities),
        "num_relations": len(all_relations),
        "num_train_triples": len(train),
        "num_train1_triples": len(triples_by_file["train1.txt"]),
        "num_train2_triples": len(triples_by_file["train2.txt"]),
        "num_valid_triples": len(valid),
        "num_test_triples": len(test),
        "num_test_graph_triples": len(test_graph),
        "num_ind_valid_triples": len(ind_valid),
        "unique_train_entities": len(train_entities),
        "unique_valid_entities": len(valid_entities),
        "unique_test_entities": len(test_entities),
        "unseen_valid_entities_vs_train": len(valid_entities - train_entities),
        "unseen_test_entities_vs_train": len(test_entities - train_entities),
        "unseen_test_entities_vs_test_graph": len(test_entities - entities_in_triples(test_graph)),
        "valid_target_pairs_in_train_message_graph": len(valid_pairs & train_message_pairs),
        "test_target_pairs_in_train_message_graph": len(test_pairs & train_message_pairs),
        "test_target_pairs_in_test_graph": len(test_pairs & test_message_pairs),
        "ind_valid_target_pairs_in_test_graph": len(ind_valid_pairs & test_message_pairs),
    }


def validate_biopathnet_inductive_files(output_dir: Path) -> Dict[str, object]:
    files = ["train1.txt", "train2.txt", "valid.txt", "test_graph.txt", "test.txt"]
    train_entities: Set[str] = set()
    test_entities: Set[str] = set()
    train_relations: Set[str] = set()
    test_relations: Set[str] = set()
    num_samples: Dict[str, int] = {}

    for file_name in files[:3]:
        triples = read_triples(output_dir / file_name)
        num_samples[file_name] = len(triples)
        train_entities.update(entities_in_triples(triples))
        train_relations.update(r for _, r, _ in triples)

    for file_name in files[3:]:
        triples = read_triples(output_dir / file_name)
        num_samples[file_name] = len(triples)
        test_entities.update(entities_in_triples(triples))
        test_relations.update(r for _, r, _ in triples)

    type_entities = set()
    with (output_dir / "entity_types.txt").open() as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 2:
                raise ValueError(f"{output_dir / 'entity_types.txt'} has a non-2-column row")
            type_entities.add(parts[0])

    relation_ok = test_relations <= train_relations
    entity_types_ok = (train_entities | test_entities) <= type_entities
    if not relation_ok:
        raise ValueError(f"Test relations absent from train relation vocab: {sorted(test_relations - train_relations)}")
    if not entity_types_ok:
        raise ValueError(f"Entities absent from entity_types.txt: {sorted((train_entities | test_entities) - type_entities)[:10]}")

    return {
        "files": files,
        "num_samples": num_samples,
        "train_entity_vocab_size": len(train_entities),
        "test_entity_vocab_size": len(test_entities),
        "train_relations": sorted(train_relations),
        "test_relations": sorted(test_relations),
        "relation_vocab_check": relation_ok,
        "entity_type_check": entity_types_ok,
    }


def generate_dataset(
    source_dir: Path,
    score_file: Path,
    output_dir: Path,
    threshold: float,
    overwrite: bool,
) -> Dict[str, object]:
    sl_dir = source_dir / "inductive" / "SL"
    ind_dir = source_dir / "inductive" / "SL_ind"
    if not sl_dir.is_dir() or not ind_dir.is_dir():
        raise FileNotFoundError("Expected KR4SL inductive/SL and inductive/SL_ind directories")

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{output_dir} exists; pass --overwrite to replace generated files")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    score_map = load_score_map(score_file)

    sl_train_raw = read_triples(sl_dir / "train.txt")
    sl_valid_raw = read_triples(sl_dir / "valid.txt")
    sl_test_raw = read_triples(sl_dir / "test.txt")
    ind_train_raw = read_triples(ind_dir / "train.txt")
    ind_valid_raw = read_triples(ind_dir / "valid.txt")
    ind_test_raw = read_triples(ind_dir / "test.txt")

    filter_stats: Dict[str, Counter] = {}
    sl_train, filter_stats["SL/train.txt"] = filter_by_threshold(sl_train_raw, threshold, score_map)
    sl_valid, filter_stats["SL/valid.txt"] = filter_by_threshold(sl_valid_raw, threshold, score_map)
    sl_test, filter_stats["SL/test.txt"] = filter_by_threshold(sl_test_raw, threshold, score_map)
    ind_train, filter_stats["SL_ind/train.txt"] = filter_by_threshold(ind_train_raw, threshold, score_map)
    ind_valid, filter_stats["SL_ind/valid.txt"] = filter_by_threshold(ind_valid_raw, threshold, score_map)
    ind_test, filter_stats["SL_ind/test.txt"] = filter_by_threshold(ind_test_raw, threshold, score_map)

    train1, train2 = split_train_graph(sl_train)
    triples_by_file = {
        "train1.txt": train1,
        "train2.txt": train2,
        "valid.txt": sl_valid,
        "transductive_test.txt": sl_test,
        "test_graph.txt": ind_train,
        "ind_valid.txt": ind_valid,
        "test.txt": ind_test,
    }

    for file_name, triples in triples_by_file.items():
        write_triples(output_dir / file_name, triples)

    entities = read_entities(sl_dir / "entities.txt")
    entities.update(read_entities(ind_dir / "entities.txt"))
    used_entities = entities_in_triples(tr for triples in triples_by_file.values() for tr in triples)
    write_entity_files(output_dir, entities, used_entities)
    write_relation_dict(output_dir, triples_by_file)

    stats = dataset_stats(output_dir, triples_by_file)
    verification = validate_biopathnet_inductive_files(output_dir)
    metadata = {
        "threshold": threshold,
        "source_dir": str(source_dir),
        "score_file": str(score_file),
        "output_dir": str(output_dir),
        "files_used": [
            "inductive/SL/train.txt",
            "inductive/SL/valid.txt",
            "inductive/SL/test.txt",
            "inductive/SL/entities.txt",
            "inductive/SL/relations.txt",
            "inductive/SL_ind/train.txt",
            "inductive/SL_ind/valid.txt",
            "inductive/SL_ind/test.txt",
            "inductive/SL_ind/entities.txt",
        ],
        "filter_stats": {name: dict(counter) for name, counter in filter_stats.items()},
        "stats": stats,
        "verification": verification,
        "protocol": "official KR4SL inductive / semi-inductive BioPathNet encoding",
        "support_graph_note": (
            "test_graph.txt is copied from threshold-filtered KR4SL inductive/SL_ind/train.txt. "
            "It is the inductive inference support graph and includes KG context plus SL_GsG support "
            "edges from the official KR4SL inductive training graph, but not valid.txt, ind_valid.txt, "
            "or test.txt target edges."
        ),
    }
    with (output_dir / "generation_metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return metadata


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--score-file", type=Path, default=DEFAULT_SCORE_FILE)
    parser.add_argument("--threshold", type=float, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, action="append", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if len(args.threshold) != len(args.output_dir):
        raise SystemExit("--threshold and --output-dir must be provided the same number of times")

    outputs = []
    for threshold, output_dir in zip(args.threshold, args.output_dir):
        outputs.append(generate_dataset(args.source_dir, args.score_file, output_dir, threshold, args.overwrite))

    print(json.dumps({"generated": [item["output_dir"] for item in outputs]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
