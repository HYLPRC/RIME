#!/usr/bin/env python3
"""Create a gene-cold-start inductive split for PC_KEGG gene function data."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


Triple = tuple[str, str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a KEGG gene-function inductive split by holding out genes."
    )
    parser.add_argument("--input_dir", default="data/PC_KEGG_0602")
    parser.add_argument("--output_dir", default="data/PC_KEGG_0602_inductive_gene_seed42")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.2)
    return parser.parse_args()


def read_triples(path: Path) -> list[Triple]:
    triples: list[Triple] = []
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


def read_entity_types(path: Path) -> dict[str, str]:
    entity_types: dict[str, str] = {}
    if not path.exists():
        return entity_types
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"{path}:{line_no} expected 2 tab-separated columns, got {len(parts)}")
            entity_types[parts[0]] = parts[1]
    return entity_types


def detect_split_files(input_dir: Path) -> tuple[list[Path], Path | None, Path, Path]:
    valid_path = input_dir / "valid.txt"
    test_path = input_dir / "test.txt"
    if not valid_path.exists() or not test_path.exists():
        raise FileNotFoundError("Expected valid.txt and test.txt in the input directory")

    train_candidates = sorted(input_dir.glob("train*.txt"))
    if not train_candidates and (input_dir / "train.txt").exists():
        train_candidates = [input_dir / "train.txt"]
    if not train_candidates:
        raise FileNotFoundError("Expected train*.txt or train.txt in the input directory")

    target_train_path = input_dir / "train2.txt" if (input_dir / "train2.txt").exists() else None
    return train_candidates, target_train_path, valid_path, test_path


def relation_statistics(
    triples_by_file: dict[str, list[Triple]], entity_types: dict[str, str]
) -> dict[str, dict[str, object]]:
    stats: dict[str, dict[str, object]] = {}
    rel_entities: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    rel_file_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for file_name, triples in triples_by_file.items():
        for h, r, t in triples:
            rel_file_counts[r][file_name] += 1
            rel_entities[r]["heads"].add(h)
            rel_entities[r]["tails"].add(t)
            rel_entities[r]["head_types"].add(entity_types.get(h, "UNKNOWN"))
            rel_entities[r]["tail_types"].add(entity_types.get(t, "UNKNOWN"))

    for rel, entities in rel_entities.items():
        stats[rel] = {
            "count": sum(rel_file_counts[rel].values()),
            "file_counts": dict(sorted(rel_file_counts[rel].items())),
            "num_heads": len(entities["heads"]),
            "num_tails": len(entities["tails"]),
            "head_types": sorted(entities["head_types"]),
            "tail_types": sorted(entities["tail_types"]),
        }
    return dict(sorted(stats.items(), key=lambda item: (-item[1]["count"], item[0])))


def choose_target_relation(relation_stats: dict[str, dict[str, object]]) -> str:
    candidates: list[str] = []
    for rel, stats in relation_stats.items():
        head_types = set(stats["head_types"])
        tail_types = set(stats["tail_types"])
        rel_l = rel.lower()
        if "kegg" in rel_l or "KEGG" in tail_types or "KEGG" in head_types:
            if "genes" in head_types and "KEGG" in tail_types:
                candidates.append(rel)

    if len(candidates) == 1:
        return candidates[0]

    diagnostic = json.dumps(relation_stats, indent=2, sort_keys=True)
    if not candidates:
        raise RuntimeError(
            "Could not identify a unique KEGG gene-function target relation. "
            f"Relation-level statistics:\n{diagnostic}"
        )
    raise RuntimeError(
        "Multiple plausible KEGG target relations found; refusing to guess silently: "
        f"{candidates}\nRelation-level statistics:\n{diagnostic}"
    )


def target_gene_and_term(triple: Triple, entity_types: dict[str, str]) -> tuple[str, str]:
    h, _, t = triple
    h_type = entity_types.get(h)
    t_type = entity_types.get(t)
    if h_type == "genes" and t_type == "KEGG":
        return h, t
    if t_type == "genes" and h_type == "KEGG":
        return t, h
    raise ValueError(f"Target triple is not gene <-> KEGG by entity_types: {triple}")


def split_genes(genes: set[str], seed: int, valid_ratio: float, test_ratio: float) -> tuple[set[str], set[str], set[str]]:
    if not 0 <= valid_ratio < 1 or not 0 <= test_ratio < 1 or valid_ratio + test_ratio >= 1:
        raise ValueError("--valid_ratio and --test_ratio must be non-negative and sum to less than 1")

    ordered = sorted(genes)
    random.Random(seed).shuffle(ordered)
    n_total = len(ordered)
    n_valid = int(round(n_total * valid_ratio))
    n_test = int(round(n_total * test_ratio))
    n_train = n_total - n_valid - n_test
    if n_train <= 0 or n_valid <= 0 or n_test <= 0:
        raise ValueError(f"Split is too small: train={n_train}, valid={n_valid}, test={n_test}")

    train = set(ordered[:n_train])
    valid = set(ordered[n_train : n_train + n_valid])
    test = set(ordered[n_train + n_valid :])
    return train, valid, test


def labels_per_gene(triples: list[Triple], entity_types: dict[str, str]) -> dict[str, set[str]]:
    by_gene: dict[str, set[str]] = defaultdict(set)
    for triple in triples:
        gene, term = target_gene_and_term(triple, entity_types)
        by_gene[gene].add(term)
    return by_gene


def average_labels(triples: list[Triple], entity_types: dict[str, str]) -> float:
    by_gene = labels_per_gene(triples, entity_types)
    if not by_gene:
        return 0.0
    return sum(len(labels) for labels in by_gene.values()) / len(by_gene)


def terms_in(triples: list[Triple], entity_types: dict[str, str]) -> set[str]:
    return {target_gene_and_term(triple, entity_types)[1] for triple in triples}


def write_lines(path: Path, values: list[str]) -> None:
    with path.open("w") as handle:
        for value in values:
            handle.write(f"{value}\n")


def format_int(value: int) -> str:
    return f"{value:,}"


def make_report(stats: dict[str, object], output_dir: Path, top_level: bool) -> str:
    leakage = stats["leakage_checks"]
    split = stats["new_split"]
    original = stats["original"]
    target_relation = stats["target_relation"]
    path_text = str(output_dir)
    title = "PC_KEGG_0602 Gene-Inductive Split Report" if top_level else "Inductive Split Report"

    return f"""# {title}

## Generated dataset

- Path: `{path_text}`
- Target relation: `{target_relation}`
- Split seed: `{stats["seed"]}`
- Validation ratio: `{stats["valid_ratio"]}`
- Test ratio: `{stats["test_ratio"]}`

## Original dataset statistics

- Entities: {format_int(original["num_entities"])}
- Relations: {format_int(original["num_relations"])}
- Total triples: {format_int(original["total_triples"])}
- KEGG target triples: {format_int(original["target_triples"])}
- Auxiliary non-target triples: {format_int(original["auxiliary_triples"])}
- Original split files: {", ".join(original["split_files"])}

## Target relation identification

`{target_relation}` was selected because its heads are typed as `genes`, its tails are typed as `KEGG`, and it is the only relation matching the KEGG gene-function annotation pattern. Relation-level diagnostics are stored in `inductive_split_stats.json`.

## Inductive split definition

This is a gene-cold-start split for KEGG gene function prediction. Genes/proteins with at least one `{target_relation}` annotation were randomly split into train, validation, and test gene sets. KEGG pathway/function terms were not split; they remain known label nodes and may be shared across train, validation, and test.

The split is not pathway-cold-start: validation and test evaluate cold-start genes/proteins, not unseen KEGG pathway/function labels.

## New split statistics

- Train genes: {format_int(split["train_genes"])}
- Validation genes: {format_int(split["valid_genes"])}
- Test genes: {format_int(split["test_genes"])}
- Train KEGG target triples: {format_int(split["train_target_triples"])}
- Validation KEGG target triples: {format_int(split["valid_target_triples"])}
- Test KEGG target triples: {format_int(split["test_target_triples"])}
- Average KEGG labels per train gene: {split["avg_labels_per_train_gene"]:.4f}
- Average KEGG labels per validation gene: {split["avg_labels_per_valid_gene"]:.4f}
- Average KEGG labels per test gene: {split["avg_labels_per_test_gene"]:.4f}
- Train KEGG terms: {format_int(split["train_kegg_terms"])}
- Validation KEGG terms: {format_int(split["valid_kegg_terms"])}
- Test KEGG terms: {format_int(split["test_kegg_terms"])}
- Train/validation KEGG term overlap: {format_int(split["train_valid_kegg_term_overlap"])}
- Train/test KEGG term overlap: {format_int(split["train_test_kegg_term_overlap"])}
- Validation/test KEGG term overlap: {format_int(split["valid_test_kegg_term_overlap"])}
- Validation genes with auxiliary training/message edges: {format_int(split["valid_genes_with_auxiliary_edges"])}
- Validation genes without auxiliary training/message edges: {format_int(split["valid_genes_without_auxiliary_edges"])}
- Test genes with auxiliary training/message edges: {format_int(split["test_genes_with_auxiliary_edges"])}
- Test genes without auxiliary training/message edges: {format_int(split["test_genes_without_auxiliary_edges"])}

## Leakage checks

- Train/validation/test gene sets are disjoint: {leakage["gene_sets_disjoint"]}
- No validation/test gene has target triples in training: {leakage["no_valid_test_gene_target_in_train"]}
- No exact validation/test target triple appears in training: {leakage["no_valid_test_target_triple_in_train"]}
- KEGG pathway/function nodes are shared labels, not split entities: {leakage["kegg_terms_not_split"]}
- Entity and relation dictionary/config files preserved where present: {leakage["metadata_files_preserved"]}

## Suitability

- BioPathNet: suitable for evaluating KEGG function prediction on genes whose KEGG labels are absent from training.
- QueryAdaptive/QA: suitable if configured to use the generated train/valid/test files and the `{target_relation}` query relation.
- BIONIC and graph-based models: suitable for practical label-inductive evaluation because non-target auxiliary edges are retained in the training/message graph.

## Caveats

Validation/test genes are cold-start with respect to KEGG labels, but not necessarily isolated from the auxiliary graph. Some validation/test genes may still have PC/PPI/network edges in `train1.txt`; this is intentional for BIONIC and other representation-learning pipelines. Genes without auxiliary edges may be harder or impossible for purely graph-based encoders to represent unless node features or other side information are available.

## Recommended next steps

Run downstream loaders in dry-run or data-inspection mode first, confirm they consume `train1.txt`, `train2.txt`, `valid.txt`, and `test.txt` as expected, then launch model training separately.
"""


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Output directory must be different from input directory")

    train_files, target_train_file, valid_file, test_file = detect_split_files(input_dir)
    triple_files = {path.name: read_triples(path) for path in train_files + [valid_file, test_file]}
    entity_types = read_entity_types(input_dir / "entity_types.txt")
    relation_stats = relation_statistics(triple_files, entity_types)
    target_relation = choose_target_relation(relation_stats)

    all_original_triples = [triple for triples in triple_files.values() for triple in triples]
    all_target_triples = [triple for triple in all_original_triples if triple[1] == target_relation]
    all_auxiliary_triples = [triple for triple in all_original_triples if triple[1] != target_relation]
    target_genes = {target_gene_and_term(triple, entity_types)[0] for triple in all_target_triples}
    train_genes, valid_genes, test_genes = split_genes(
        target_genes, args.seed, args.valid_ratio, args.test_ratio
    )

    train_target: list[Triple] = []
    valid_target: list[Triple] = []
    test_target: list[Triple] = []
    for triple in all_target_triples:
        gene, _ = target_gene_and_term(triple, entity_types)
        if gene in train_genes:
            train_target.append(triple)
        elif gene in valid_genes:
            valid_target.append(triple)
        elif gene in test_genes:
            test_target.append(triple)
        else:
            raise AssertionError(f"Target gene was not assigned to a split: {gene}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for existing in ["train1.txt", "train2.txt", "train.txt", "valid.txt", "test.txt"]:
        path = output_dir / existing
        if path.exists():
            path.unlink()

    train1_name = "train1.txt" if any(path.name == "train1.txt" for path in train_files) else "train.txt"
    train2_name = target_train_file.name if target_train_file is not None else train1_name
    if train2_name == train1_name:
        write_triples(output_dir / train1_name, all_auxiliary_triples + train_target)
    else:
        write_triples(output_dir / train1_name, all_auxiliary_triples)
        write_triples(output_dir / train2_name, train_target)
    write_triples(output_dir / "valid.txt", valid_target)
    write_triples(output_dir / "test.txt", test_target)

    metadata_preserved = []
    for path in input_dir.iterdir():
        if path.is_file() and path.suffix != ".txt":
            shutil.copy2(path, output_dir / path.name)
            metadata_preserved.append(path.name)
    for name in ["entity_names.txt", "entity_types.txt", "entities.dict", "relations.dict"]:
        src = input_dir / name
        if src.exists():
            shutil.copy2(src, output_dir / name)
            metadata_preserved.append(name)

    write_lines(output_dir / "inductive_train_genes.txt", sorted(train_genes))
    write_lines(output_dir / "inductive_valid_genes.txt", sorted(valid_genes))
    write_lines(output_dir / "inductive_test_genes.txt", sorted(test_genes))

    aux_nodes = {node for h, _, t in all_auxiliary_triples for node in (h, t)}
    valid_with_aux = valid_genes & aux_nodes
    test_with_aux = test_genes & aux_nodes
    train_terms = terms_in(train_target, entity_types)
    valid_terms = terms_in(valid_target, entity_types)
    test_terms = terms_in(test_target, entity_types)

    train_target_set = set(train_target)
    valid_test_target_set = set(valid_target) | set(test_target)
    train_target_genes = {target_gene_and_term(triple, entity_types)[0] for triple in train_target}

    stats: dict[str, object] = {
        "seed": args.seed,
        "valid_ratio": args.valid_ratio,
        "test_ratio": args.test_ratio,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "target_relation": target_relation,
        "relation_stats": relation_stats,
        "original": {
            "num_entities": len(entity_types) if entity_types else len({n for h, _, t in all_original_triples for n in (h, t)}),
            "num_relations": len({r for _, r, _ in all_original_triples}),
            "total_triples": len(all_original_triples),
            "target_triples": len(all_target_triples),
            "auxiliary_triples": len(all_auxiliary_triples),
            "split_files": sorted(triple_files),
        },
        "new_split": {
            "train_genes": len(train_genes),
            "valid_genes": len(valid_genes),
            "test_genes": len(test_genes),
            "train_target_triples": len(train_target),
            "valid_target_triples": len(valid_target),
            "test_target_triples": len(test_target),
            "avg_labels_per_train_gene": average_labels(train_target, entity_types),
            "avg_labels_per_valid_gene": average_labels(valid_target, entity_types),
            "avg_labels_per_test_gene": average_labels(test_target, entity_types),
            "train_kegg_terms": len(train_terms),
            "valid_kegg_terms": len(valid_terms),
            "test_kegg_terms": len(test_terms),
            "train_valid_kegg_term_overlap": len(train_terms & valid_terms),
            "train_test_kegg_term_overlap": len(train_terms & test_terms),
            "valid_test_kegg_term_overlap": len(valid_terms & test_terms),
            "valid_genes_with_auxiliary_edges": len(valid_with_aux),
            "valid_genes_without_auxiliary_edges": len(valid_genes - aux_nodes),
            "test_genes_with_auxiliary_edges": len(test_with_aux),
            "test_genes_without_auxiliary_edges": len(test_genes - aux_nodes),
        },
        "leakage_checks": {
            "gene_sets_disjoint": not (train_genes & valid_genes or train_genes & test_genes or valid_genes & test_genes),
            "no_valid_test_gene_target_in_train": not (train_target_genes & (valid_genes | test_genes)),
            "no_valid_test_target_triple_in_train": not (train_target_set & valid_test_target_set),
            "kegg_terms_not_split": True,
            "metadata_files_preserved": bool(metadata_preserved),
        },
        "metadata_files_preserved": sorted(set(metadata_preserved)),
    }

    failed = [name for name, ok in stats["leakage_checks"].items() if not ok]
    if failed:
        raise RuntimeError(f"Leakage checks failed: {failed}")

    with (output_dir / "inductive_split_stats.json").open("w") as handle:
        json.dump(stats, handle, indent=2, sort_keys=True)
        handle.write("\n")
    (output_dir / "inductive_split_report.md").write_text(
        make_report(stats, output_dir, top_level=False)
    )
    top_report = input_dir.parent / "PC_KEGG_0602_INDUCTIVE_GENE_SPLIT_REPORT.md"
    top_report.write_text(make_report(stats, output_dir, top_level=True))

    print(f"Wrote inductive split to {output_dir}")
    print(f"Target relation: {target_relation}")
    print(json.dumps(stats["new_split"], indent=2, sort_keys=True))
    print(json.dumps(stats["leakage_checks"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
