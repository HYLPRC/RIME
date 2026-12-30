"""Regression tests for the four audit fixes in RIME."""
import os
import sys
import types
import tempfile
from pathlib import Path

import torch
from torch.utils import data as torch_data
from torchdrug import data

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rime.model import RIME
from rime.task import KnowledgeGraphCompletionBiomed, KnowledgeGraphCompletionBiomedInductive
from rime.dataset import biomedical


def _make_tiny_dataset(triplets, node_types, train_n, valid_n, test_n, rel_names=None):
    num_node = len(node_types)
    num_rel = max(r for _, _, r in triplets) + 1
    graph = data.Graph(triplets, num_node=num_node, num_relation=num_rel)
    with graph.node():
        graph.node_type = torch.tensor(node_types, dtype=torch.long)

    class _DummyDataset(torch_data.Dataset):
        def __init__(self):
            self.graph = graph
            self.num_entity = num_node
            self.num_relation = num_rel
            self.inv_relation_vocab = {
                (rel_names[i] if rel_names else f"r{i}"): i for i in range(num_rel)
            }
            self.triplets = triplets

        def __len__(self):
            return len(self.triplets)

        def __getitem__(self, idx):
            return torch.tensor(self.triplets[idx], dtype=torch.long)

    ds = _DummyDataset()
    train_set = torch_data.Subset(ds, list(range(0, train_n)))
    valid_set = torch_data.Subset(ds, list(range(train_n, train_n + valid_n)))
    test_set = torch_data.Subset(ds, list(range(train_n + valid_n, train_n + valid_n + test_n)))
    return ds, train_set, valid_set, test_set


def test_1_validation_filtering_excludes_test_answers():
    # Node 0 (disease) -> Node 1 (train), Node 2 (valid), Node 3 (test), Node 4 (other gene)
    # Include a second unrelated background edge (5 -> 4, r=0) so TorchDrug PerfectHash has >= 2 keys
    triplets = [
        (5, 4, 0),  # background/train
        (0, 1, 0),  # train
        (0, 2, 0),  # valid
        (0, 3, 0),  # test
    ]
    node_types = [0, 1, 1, 1, 1, 0]
    ds, train_set, valid_set, test_set = _make_tiny_dataset(triplets, node_types, 2, 1, 1)
    model = RIME(input_dim=8, hidden_dims=[8, 8], num_relation=1)
    task = KnowledgeGraphCompletionBiomed(
        model=model,
        num_negative=2,
        heterogeneous_negative=True,
        heterogeneous_evaluation=True,
        strict_negative=True,
        sample_weight=False,
    )
    task.preprocess(train_set, valid_set, test_set)

    valid_batch = torch.tensor([[0, 2, 0]], dtype=torch.long)
    task.split = "valid"
    valid_mask, _ = task.target(valid_batch)
    t_mask_valid = valid_mask[0, 0]
    assert not t_mask_valid[1], "Train positive must be filtered during validation"
    assert not t_mask_valid[2], "Own valid positive must be filtered during validation"
    assert t_mask_valid[3], "Test positive MUST NOT be filtered during validation!"
    assert t_mask_valid[4], "Unrelated same-type entity must remain candidate"

    test_batch = torch.tensor([[0, 3, 0]], dtype=torch.long)
    task.split = "test"
    test_mask, _ = task.target(test_batch)
    t_mask_test = test_mask[0, 0]
    assert not t_mask_test[1] and not t_mask_test[2] and not t_mask_test[3], (
        "All known positives (train+valid+test) must be filtered during test"
    )
    assert t_mask_test[4], "Unrelated same-type entity must remain candidate during test"
    print("PASS test_1_validation_filtering_excludes_test_answers")


def test_2_empty_negative_candidates_synthetic_and_real_lnctard():
    # Type 0: nodes 0,1,2,3 (multiple heads); Type 1: node 4 (singleton tail!); Type 2: node 5 (singleton head!)
    # Triple A: (0 -> 4, r=0) has 0 valid tail negatives, 3 valid head negatives -> must flip to head corruption
    # Triple B: (1 -> 2, r=0) has valid tail and head negatives
    # Triple C: (5 -> 4, r=0) has 0 valid tail AND 0 valid head negatives -> must be skipped safely
    triplets = [
        (0, 4, 0),
        (1, 2, 0),
        (2, 3, 0),
        (5, 4, 0),
        (0, 1, 0),  # valid
        (2, 0, 0),  # test
    ]
    node_types = [0, 0, 0, 0, 1, 2]
    ds, train_set, valid_set, test_set = _make_tiny_dataset(triplets, node_types, 4, 1, 1)
    model = RIME(input_dim=8, hidden_dims=[8, 8], num_relation=1)
    task = KnowledgeGraphCompletionBiomed(
        model=model,
        num_negative=4,
        heterogeneous_negative=True,
        heterogeneous_evaluation=True,
        strict_negative=True,
        sample_weight=False,
    )
    task.preprocess(train_set, valid_set, test_set)

    # Order 1: empty group first [0, >0]
    batch1 = torch.tensor([[0, 4, 0], [1, 2, 0], [2, 3, 0], [1, 2, 0]], dtype=torch.long)
    loss1, _ = task.forward(batch1)
    assert torch.isfinite(loss1), "Loss must be finite when empty-candidate row is first"
    assert task._neg_flip_count >= 1, "Singleton-tail triple must flip to head corruption"

    # Order 2: empty group last [>0, 0]
    batch2 = torch.tensor([[1, 2, 0], [0, 4, 0], [2, 3, 0], [1, 2, 0]], dtype=torch.long)
    loss2, _ = task.forward(batch2)
    assert torch.isfinite(loss2), "Loss must be finite when empty-candidate row is last"

    # Order 3: double-singleton triple (5 -> 4) must skip gracefully without crash
    batch3 = torch.tensor([[5, 4, 0], [1, 2, 0]], dtype=torch.long)
    loss3, _ = task.forward(batch3)
    assert torch.isfinite(loss3) and task._neg_skip_count == 1, "Double-singleton triple must skip cleanly"

    # Real LncTarD check if available on disk
    lnctard_dir = Path("/home/hyc/haoyuanli/data/lnctardppi")
    if lnctard_dir.is_dir():
        real_ds = biomedical(str(lnctard_dir), include_factgraph=True, verbose=0)
        tr, va, te = real_ds.split()
        real_model = RIME(input_dim=8, hidden_dims=[8, 8], num_relation=real_ds.num_relation)
        real_task = KnowledgeGraphCompletionBiomed(
            model=real_model,
            num_negative=64,
            heterogeneous_negative=True,
            heterogeneous_evaluation=True,
            strict_negative=True,
            sample_weight=False,
        )
        real_task.preprocess(tr, va, te)
        # Locate SNHG10 -> SCARNA13 and STAT3 -> RN7SK
        h1, t1 = real_ds.inv_entity_vocab["SNHG10"], real_ds.inv_entity_vocab["SCARNA13"]
        h2, t2 = real_ds.inv_entity_vocab["STAT3"], real_ds.inv_entity_vocab["RN7SK"]
        r_expr = real_ds.inv_relation_vocab["expression association"]
        # Put both singleton-tail triples in the FIRST half (tail-corrupt half!)
        real_batch = torch.tensor([
            [h1, t1, r_expr],
            [h2, t2, r_expr],
            real_ds[tr.indices[0]].tolist(),
            real_ds[tr.indices[1]].tolist(),
        ], dtype=torch.long)
        h_idx, t_idx, r_idx, valid_rows = real_task._strict_negative_triples(
            real_batch[:, 0], real_batch[:, 1], real_batch[:, 2],
            fact_graph=real_task.fact_graph,
            node_type=real_task.fact_graph.node_type,
            num_entity=real_task.num_entity,
        )
        assert valid_rows.all(), "Both LncTarD singleton-tail triples should succeed via head-flip"
        assert real_task._neg_flip_count == 2, f"Expected 2 flips on real LncTarD, got {real_task._neg_flip_count}"
        # Both rows 0 and 1 must keep their singleton tail fixed and corrupt head instead
        assert (t_idx[0] == t1).all() and (h_idx[0, 1:] != h1).all()
        assert (t_idx[1] == t2).all() and (h_idx[1, 1:] != h2).all()
        print("PASS test_2 (including REAL LncTarD SNHG10->SCARNA13 and STAT3->RN7SK)")
    else:
        print("PASS test_2 (synthetic only)")


def test_3_sl_symmetric_unordered_pairs():
    # Relation 0 = "SL_GsG" (symmetric), Relation 1 = "regulates" (directed)
    # Train has (1 -> 0, SL_GsG) and (1 -> 0, regulates) plus background edges for PerfectHash
    # Test has (0 -> 2, SL_GsG) and (0 -> 2, regulates)
    triplets = [
        (1, 0, 0),  # train SL_GsG: B->A
        (1, 0, 1),  # train regulates: B->A
        (3, 4, 1),  # train regulates background
        (3, 4, 0),  # valid
        (0, 2, 0),  # test SL_GsG: A->C
        (0, 2, 1),  # test regulates: A->C
    ]
    node_types = [0, 0, 0, 0, 0]
    ds, train_set, valid_set, test_set = _make_tiny_dataset(
        triplets, node_types, 3, 1, 2, rel_names=["SL_GsG", "regulates"]
    )
    model = RIME(input_dim=8, hidden_dims=[8, 8], num_relation=2)
    task = KnowledgeGraphCompletionBiomed(
        model=model,
        num_negative=2,
        heterogeneous_negative=True,
        heterogeneous_evaluation=True,
        strict_negative=True,
        sample_weight=False,
        symmetric_relations=["SL_GsG"],
    )
    task.preprocess(train_set, valid_set, test_set)

    # Test evaluation on (0, 2, SL_GsG): tail query (0, SL_GsG, ?) must mask 1 (reverse known!), 0 (self!), and 2 (self-target)
    task.split = "test"
    mask_sl, _ = task.target(torch.tensor([[0, 2, 0]], dtype=torch.long))
    t_mask_sl = mask_sl[0, 0]
    assert not t_mask_sl[0], "Self-pairing (0,0) must be masked for symmetric SL_GsG"
    assert not t_mask_sl[1], "Reverse known pair (1->0) must be masked for tail query (0, SL_GsG, ?)"
    assert not t_mask_sl[2], "True target must be masked"
    assert t_mask_sl[3] and t_mask_sl[4], "Unrelated genes must remain candidates"

    # Directed relation regulates: tail query (0, regulates, ?) must NOT mask reverse (1->0) or self
    mask_dir, _ = task.target(torch.tensor([[0, 2, 1]], dtype=torch.long))
    t_mask_dir = mask_dir[0, 0]
    assert t_mask_dir[1], "Directed relation must NOT mask reverse edge"

    # Negative sampling on symmetric relation must never sample reverse known partner or self
    for _ in range(20):
        h_idx, t_idx, _, _ = task._strict_negative_triples(
            torch.tensor([0, 3]), torch.tensor([2, 4]), torch.tensor([0, 0]),
            fact_graph=task.fact_graph,
            node_type=task.fact_graph.node_type,
            num_entity=task.num_entity,
        )
        # Row 0 corrupts tail of (0, SL_GsG, ?): must never sample 0 (self) or 1 (reverse positive in fact_graph)
        assert not (t_idx[0, 1:] == 0).any(), "Negative sampler sampled self-loop on symmetric SL"
        assert not (t_idx[0, 1:] == 1).any(), "Negative sampler sampled reverse known positive on symmetric SL"

    print("PASS test_3_sl_symmetric_unordered_pairs")


def test_4_visualize_disconnected_and_connected_paths():
    # Exact counterexample from audit report:
    # Component 1: 1 -- 0 (undirected edges (1,0,0), (0,1,0))
    # Component 2: 2 -- 3 (undirected edges (2,3,0), (3,2,0))
    # Query: 1 -> 3 (disconnected!) -> MUST return 0 paths for both num_beam=1 and num_beam=10!
    model = RIME(input_dim=8, hidden_dims=[8, 8], num_relation=1, num_beam=10, path_topk=10)
    disc_edges = [(1, 0, 0), (0, 1, 0), (2, 3, 0), (3, 2, 0)]
    g_disc = data.Graph(disc_edges, num_node=4, num_relation=1)
    with g_disc.edge():
        g_disc.edge_grad = torch.ones(g_disc.num_edge)

    for nb in (1, 10):
        dists, backs = model.beam_search_distance([g_disc, g_disc], h_index=1, t_index=3, num_beam=nb)
        paths, weights = model.topk_average_length(dists, backs, t_index=3, k=10, h_index=1, graphs=[g_disc, g_disc])
        assert paths == [] and weights == [], f"Disconnected graph returned fake paths (beam={nb}): {paths}"

    # End-to-end RIME.visualize() on disconnected graph
    paths_e2e, weights_e2e = model.visualize(
        g_disc, torch.tensor([1]), torch.tensor([3]), torch.tensor([0])
    )
    assert paths_e2e == [] and weights_e2e == [], f"visualize() returned fake paths: {paths_e2e}"

    # Leaf / dead-end graph: 0 -> 1, 2 -> 3 (no path 0 -> 3)
    leaf_edges = [(0, 1, 0), (2, 3, 0)]
    g_leaf = data.Graph(leaf_edges, num_node=4, num_relation=1)
    with g_leaf.edge():
        g_leaf.edge_grad = torch.ones(g_leaf.num_edge)
    dists_l, backs_l = model.beam_search_distance([g_leaf, g_leaf], h_index=0, t_index=3, num_beam=10)
    paths_l, _ = model.topk_average_length(dists_l, backs_l, t_index=3, k=10, h_index=0, graphs=[g_leaf, g_leaf])
    assert paths_l == [], f"Leaf-node disconnected graph returned fake paths: {paths_l}"

    # Valid connected 2-hop graph: 0 -> 1 -> 2
    conn_edges = [(0, 1, 0), (1, 2, 0)]
    g_conn = data.Graph(conn_edges, num_node=3, num_relation=1)
    with g_conn.edge():
        g_conn.edge_grad = torch.tensor([2.0, 3.0])
    dists_c, backs_c = model.beam_search_distance([g_conn, g_conn], h_index=0, t_index=2, num_beam=5)
    paths_c, weights_c = model.topk_average_length(dists_c, backs_c, t_index=2, k=5, h_index=0, graphs=[g_conn, g_conn])
    assert paths_c == [[(0, 1, 0), (1, 2, 0)]], f"Expected valid 2-hop path, got {paths_c}"
    assert abs(weights_c[0] - 2.5) < 1e-5, f"Unexpected path avg weight: {weights_c}"

    # End-to-end RIME.visualize() on valid connected graph
    paths_v, weights_v = model.visualize(
        g_conn, torch.tensor([0]), torch.tensor([2]), torch.tensor([0])
    )
    assert len(paths_v) >= 1 and paths_v[0][0][0] == 0 and paths_v[0][-1][1] == 2, f"visualize() failed on connected graph: {paths_v}"
    print("PASS test_4_visualize_disconnected_and_connected_paths")


if __name__ == "__main__":
    test_1_validation_filtering_excludes_test_answers()
    test_2_empty_negative_candidates_synthetic_and_real_lnctard()
    test_3_sl_symmetric_unordered_pairs()
    test_4_visualize_disconnected_and_connected_paths()
    print("\nALL 4 AUDIT FIX TESTS PASSED!")
