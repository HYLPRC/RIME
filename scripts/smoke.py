"""Run the full transductive RIME CLI on a temporary synthetic graph."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


def main():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/transductive/sl_three.yaml").read_text())
    config["task"]["model"]["hidden_dims"] = [8, 8]
    config["task"]["model"]["input_dim"] = 8
    config["task"]["num_negative"] = 4
    config["engine"]["batch_size"] = 4
    config["train"]["num_epoch"] = 1
    with TemporaryDirectory(prefix="rime-smoke-") as temp:
        path = Path(temp)
        (path / "config.yaml").write_text(yaml.safe_dump(config))
        (path / "entity_types.txt").write_text("".join(f"n{i} Gene\n" for i in range(12)))
        for name, offset in (("train1", 1), ("train2", 2), ("valid", 3), ("test", 4)):
            edges = "".join(f"n{i}\tinteracts\tn{(i + offset) % 12}\n" for i in range(12))
            (path / f"{name}.txt").write_text(edges)
        command = [sys.executable, "-m", "rime.run", "--config", str(path / "config.yaml"),
                   "--data", str(path)]
        subprocess.run([*command, "--output", str(path / "training")], cwd=root, check=True)
        subprocess.run([*command, "--output", str(path / "evaluation"), "--checkpoint",
                        str(path / "training/best.pt")], cwd=root, check=True)
        if (path / "training/metrics.json").read_bytes() != (path / "evaluation/metrics.json").read_bytes():
            raise RuntimeError("Checkpoint reload changed the reported metrics")


if __name__ == "__main__":
    main()
