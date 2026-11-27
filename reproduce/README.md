# Dataset splits

## Held-out entities and separate support graphs

The semi-inductive configurations hold out target-edge supervision by entity and retain the background graph. Disease–Gene splits by disease head, Gene Function by gene, LncTarD by target-file head, and the five PrimeKG domains by disease tail. The split seed is 42.

```bash
python reproduce/make_remaining_inductive_splits.py --seed 42 --only lnctardppi
python scripts/data_files.py data/lnctardppi_inductive_head_seed42
python reproduce/make_pc_kegg_gene_inductive_split.py --seed 42
```

The two SL inductive configurations use distinct train and test support graphs. To generate these inputs, obtain KR4SL's inductive source files and the corresponding SynLethDB `Human_SL.csv`. The split generator requires pandas. Verify the resulting files before running the corresponding config.

```bash
python -m pip install pandas
python reproduce/generate_kr4sl_inductive_datasets.py \
  --source-dir data/KR4SL/data --score-file data/Human_SL.csv \
  --threshold 0.0 --output-dir data/KR4SL_inductive_thr0_0 \
  --threshold 0.3 --output-dir data/KR4SL_inductive_thr0_3_train_valid
python scripts/data_files.py data/KR4SL_inductive_thr0_3_train_valid
```

Both release configs select checkpoints using the KR4SL train-side validation split. The archived threshold-0.3 directory used the test-support-side validation file as `valid.txt` and preserved the train-side file as `trans_valid.txt`. Both file sets have manifest entries. The threshold-0.3 release recipe uses the distinct `_train_valid` directory and evaluates the same test targets.
