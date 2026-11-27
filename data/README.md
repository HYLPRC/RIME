# Benchmark data

Each edge file contains tab-separated `head<TAB>relation<TAB>tail` records without a header. Supply `entity_types.txt` with one whitespace-separated entity ID and type per row. For transductive and semi-inductive tasks, `train1.txt` contains the background graph, `train2.txt` contains supervised training edges, and `valid.txt` and `test.txt` contain held-out supervision. Evaluation propagates over the training fact graph and filters candidates with the known true edges. The separate-graph SL tasks additionally use `test_graph.txt` as the support graph for test predictions.

| Configuration | Default dataset directory | Upstream source and split availability |
| --- | --- | --- |
| `disease_gene` | `data/Disease-Gene` | The benchmark in this repository expects the three-relation prepared graph in the manifest. A matching public download for this specific split has not been verified. [BioGraphFusion Disease–Gene benchmark](https://github.com/Y-TARL/BioGraphFusion) is a related dataset reference. |
| `gene_function` | `data/PC_KEGG_0602` | [Pathway Commons v12](https://download.baderlab.org/PathwayCommons/PC2/v12/) and [BioPathNet preprocessing notebook](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/reproduce/genefun/prepare_data.ipynb). BioPathNet's checked-in split has different hashes from the manuscript inputs. Use a prepared split matching the manifest for exact reproduction. |
| `lnctard` | `data/lnctardppi` | [LncTarD 2.0](https://lnctard.bio-database.com/) and [pinned BioPathNet dataset](https://github.com/emyyue/BioPathNet/tree/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/data/lnctardppi). All required files match the benchmark manifest. |
| `sl_zero`, `sl_three` | `data/SL_thr_zero`, `data/SL_thr_three` | [KR4SL and SynLethDB inputs](https://github.com/JieZheng-ShanghaiTech/KR4SL) and [BioPathNet preparation](https://github.com/emyyue/BioPathNet/tree/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/reproduce/synleth). Use the processed split for threshold 0.0 or 0.3 and verify the manifest. |
| `adrenal_gland`, `anemia`, `cardiovascular`, `cell_proliferation`, `mental_health` | `data/disease_files/<name>_42` | [PrimeKG](https://github.com/mims-harvard/PrimeKG), [TxGNN](https://github.com/mims-harvard/TxGNN), and the [BioPathNet split adapter](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/reproduce/primekg/01_get_datasplit.py). Check the processed seed-42 splits against the manifest. |

[Benchmark manifest](manifests/benchmarks.json) lists SHA-256 hashes of the exact prepared files and counts newline characters for convenient inspection. The raw upstream resources and preprocessing references alone do not establish byte-for-byte reproduction of a split. A reproducible data deposit should link the exact prepared files for each dataset where redistribution is allowed, or provide a verified procedure that produces matching hashes.

```bash
python scripts/data_files.py data/SL_thr_three --directory /path/to/SL_thr_three
```

For SL, the transductive files contain 35,318 and 26,677 distinct unordered SL pairs at thresholds 0.0 and 0.3, respectively. Of these, 14,858 and 11,177 pairs are in `train1.txt`. No validation or test SL pair occurs in its transductive message-passing graph when reversed endpoints are treated as the same pair. The [inductive preparation guide](../reproduce/README.md#held-out-entities-and-separate-support-graphs) specifies two separate support-graph benchmarks.


The [main README](../README.md#run-rime) shows how to copy the verified LncTarD files from a pinned checkout. To fetch the same files individually over HTTPS, use:

```bash
python scripts/data_files.py data/lnctardppi --download
```
