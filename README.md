# RIME

RIME is a path-based framework for link prediction in biomedical knowledge graphs. It extends the neural Bellman–Ford backbone from NBFNet and the biomedical training and evaluation pipeline from BioPathNet. [NBFNet paper](https://arxiv.org/abs/2106.06935) · [BioPathNet paper](https://doi.org/10.1038/s41551-025-01598-z)

The implementation uses all three RIME modules. **M1** computes hop logits from the query relation embedding. **M2** adds a learned hop prior for each directed relation. **M3** applies a residual feature gate to the concatenated path representation and query embedding before link scoring. These modules are part of every model instantiated by the release configs.

## Installation

Use Python 3.10 on Linux. TorchDrug compiles a native extension at first use, so a C++ compiler and Ninja are required. GPU runs additionally require a compatible CUDA toolkit with `nvcc`. The commands below use PyTorch 2.0.1 with CUDA 11.8. For a CPU-only environment use the PyTorch CPU index and the `torch-2.0.1+cpu.html` scatter wheel index.

```bash
conda create -n rime python=3.10 pip -y
conda activate rime
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.0.1+cu118.html
python -m pip install ninja
python -m pip install -e .
```

## Run RIME
To check the CPU training and checkpoint evaluation paths on a synthetic graph, run `python scripts/smoke.py`.

Execute the examples from the repository root. Retrieve the LncTarD benchmark split from the pinned BioPathNet revision. The copy command verifies the checksums. The data guide also describes direct file retrieval. The default device is CPU when `--gpu` is omitted.

```bash
git clone --depth 1 https://github.com/emyyue/BioPathNet.git ../BioPathNet
git -C ../BioPathNet fetch --depth 1 origin b051a9003a1363b5655cdb7dfdad60609c0e4fe3
git -C ../BioPathNet checkout --detach b051a9003a1363b5655cdb7dfdad60609c0e4fe3
python scripts/data_files.py data/lnctardppi --from-biopathnet ../BioPathNet
python -m rime.run --config configs/transductive/lnctard.yaml --gpu 0 --seed 0 --output runs/lnctard/seed0
```

The runner selects one checkpoint by validation MRR and evaluates it on both validation and test. Each run saves the resolved config, validation history, best checkpoint, and filtered MRR and Hits@1/3/10. Set `--data` to use a dataset outside the default `data/` directory.

```bash
python -m rime.run --config configs/transductive/lnctard.yaml --gpu 0 --checkpoint runs/lnctard/seed0/best.pt --output runs/lnctard/evaluation
```

## Repository layout

| Path | Contents |
| --- | --- |
| [rime/](rime/) | Full RIME model, relational convolution, data loaders, tasks, and training and evaluation entry point |
| [configs/](configs/) | Ten transductive configurations and corresponding held-out entity or separate-graph configurations |
| [data/](data/README.md) | File format, primary dataset sources, and checksums for the benchmark inputs |
| [reproduce/](reproduce/README.md) | Inductive split scripts and protocol |
| [scripts/](scripts/) | Dataset retrieval and checksum verification, plus a CPU smoke test |

The release configurations use the full RIME model. Some historical checkpoint snapshots used different module settings. See the [dataset split guide](reproduce/README.md) for held-out entity and separate support-graph protocols.

## Benchmark hyperparameters

The transductive and inductive configs train for 8 epochs. Adv. temp. is the negative-sampling temperature.

| Dataset | Hidden dim. | Layers | Learning rate | Neg. samples | Adv. temp. | Batch size |
|---|---:|---:|---:|---:|---:|---:|
| Disease–Gene | 32 | 6 | 0.001 | 64 | 1.0 | 8 |
| Gene Function | 32 | 6 | 0.005 | 32 | 1.0 | 16 |
| lncRNA–Target | 32 | 6 | 0.005 | 64 | 0.5 | 16 |
| SL (threshold = 0.0) | 32 | 5 | 0.005 | 64 | 0.5 | 16 |
| SL (threshold = 0.3) | 32 | 5 | 0.005 | 64 | 0.5 | 16 |
| Adrenal gland disorders | 32 | 6 | 0.005 | 64 | 0.5 | 8 |
| Anaemia | 32 | 6 | 0.001 | 64 | 1.0 | 8 |
| Cardiovascular diseases | 32 | 5 | 0.001 | 64 | 0.5 | 8 |
| Cell proliferation | 32 | 6 | 0.001 | 64 | 1.0 | 8 |
| Mental health | 32 | 6 | 0.005 | 64 | 1.0 | 8 |

## Attribution and license

The released model is RIME. Credit for the neural Bellman–Ford backbone and the biomedical graph pipeline belongs to NBFNet and BioPathNet, respectively. Cite both papers when using the corresponding implementation. The MIT copyright notice from those projects is retained. Dataset terms are set by each upstream provider. [NBFNet repository](https://github.com/DeepGraphLearning/NBFNet) · [BioPathNet repository](https://github.com/emyyue/BioPathNet) · [License](LICENSE)
