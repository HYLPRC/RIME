"""Train or evaluate the full RIME model."""
import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict
from torchdrug import core

from . import dataset, model, task
from .util import build_solver


GRAPH_BUFFERS = {
    "graph", "valid_filter_graph", "symmetric_relation_mask",
    "fact_graph", "fact_graph_supervision", "train_graph", "valid_graph",
    "test_graph", "full_valid_graph", "full_test_graph",
}


def evaluate(solver, split):
    solver.model.split = split
    return {key: float(value) for key, value in solver.evaluate(split).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Override the config's dataset directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, help="Use one CUDA device. The default device is CPU.")
    parser.add_argument("--checkpoint", type=Path, help="Path to checkpoint for evaluation")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    config["engine"]["gpus"] = [args.gpu] if args.gpu is not None else None
    if args.data is not None:
        config["dataset"]["path"] = str(args.data)
    directory = Path(config["dataset"]["path"])
    loader = dataset.BiomedicalInductive if config["dataset"]["class"] == "BiomedicalInductive" else dataset.biomedical
    required_files = loader.files
    if loader is dataset.biomedical and not config["dataset"].get("include_factgraph", True):
        required_files = required_files[1:]
    missing = [directory / name for name in (*required_files, "entity_types.txt")
               if not (directory / name).is_file()]
    if missing:
        parser.error("Missing dataset files: " + ", ".join(map(str, missing)))
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    epochs = config["train"]["num_epoch"]
    if epochs < 1:
        parser.error("Training configs require a positive num_epoch")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    record = copy.deepcopy(config)
    record.update(seed=args.seed, checkpoint=str(args.checkpoint) if args.checkpoint else None)
    (args.output / "resolved_config.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    cfg = EasyDict(config)
    graph = core.Configurable.load_config_dict(cfg.dataset)
    solver = build_solver(cfg, graph)
    best_epoch = None
    if args.checkpoint is None:
        interval = math.ceil(epochs / 10)
        best = -float("inf")
        validation_history = []
        for completed in range(0, epochs, interval):
            solver.model.split = "train"
            solver.train(num_epoch=min(interval, epochs-completed))
            scores = evaluate(solver, "valid")
            validation_history.append({"epoch": solver.epoch, **scores})
            print(json.dumps({"epoch": solver.epoch, "valid": scores}, allow_nan=False), flush=True)
            if scores["mrr"] > best:
                best, best_epoch = scores["mrr"], solver.epoch
                args.checkpoint = args.output / "best.pt"
                params = {key: value for key, value in solver.model.state_dict().items()
                          if key not in GRAPH_BUFFERS}
                torch.save({"model": params, "epoch": best_epoch}, args.checkpoint)
        (args.output / "validation_history.json").write_text(
            json.dumps(validation_history, indent=2, allow_nan=False) + "\n"
        )

    saved = torch.load(args.checkpoint, map_location=solver.device, weights_only=True)
    state = {key: value for key, value in saved["model"].items() if key not in GRAPH_BUFFERS}
    missing, unexpected = solver.model.load_state_dict(state, strict=False)
    if set(missing) - GRAPH_BUFFERS or unexpected:
        raise ValueError(f"Incompatible checkpoint. Missing: {missing}; unexpected: {unexpected}")
    result = {"seed": args.seed, "best_epoch": saved.get("epoch", best_epoch),
              "valid": evaluate(solver, "valid"), "test": evaluate(solver, "test")}
    text = json.dumps(result, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
