import math

import torch
from torch.nn import functional as F
from torch.utils import data as torch_data

from ogb import linkproppred

from torchdrug import core, tasks, metrics
from torchdrug.layers import functional
from torchdrug.core import Registry as R
import torch_scatter
import numpy as np
from scipy import sparse
import logging
from tqdm import tqdm
from . import util


logger = logging.getLogger(__file__)


Evaluator = core.make_configurable(linkproppred.Evaluator)
Evaluator = R.register("ogb.linkproppred.Evaluator")(Evaluator)
setattr(linkproppred, "Evaluator", Evaluator)

  
@R.register("tasks.KnowledgeGraphCompletionBiomed")
class KnowledgeGraphCompletionBiomed(tasks.KnowledgeGraphCompletion, core.Configurable):

    def __init__(self, model, criterion="bce",
                 metric=("mr", "mrr",
                        "hits@1", "hits@3", "hits@10", "hits@20", "hits@50", "hits@100",
                        "auroc", "ap", "aupr",
                        "ndcg@10", "ndcg@20", "ndcg@30", "ndcg@50",
                        "precision@10", "precision@20", "precision@30", "precision@50",
                        "recall@10", "recall@20", "recall@30", "recall@50"
                        ),
                 num_negative=128, margin=6, adversarial_temperature=0, strict_negative=True,
                 heterogeneous_negative=False, heterogeneous_evaluation=False, filtered_ranking=True,
                 fact_ratio=None, sample_weight=True,
                 full_batch_eval=False, 
                 neg_samp_strategy = None,
                 sans_rw_hops = "1000:2",
                 remove_pos=True, train2_in_factgraph=True,
                 symmetric_relations=None):
        super(KnowledgeGraphCompletionBiomed, self).__init__(model=model, criterion=criterion, metric=metric, 
                                                             num_negative=num_negative, margin=margin,
                                                             adversarial_temperature=adversarial_temperature, 
                                                             strict_negative=strict_negative,
                                                             filtered_ranking=filtered_ranking,fact_ratio=fact_ratio,
                                                             sample_weight=sample_weight, full_batch_eval=full_batch_eval)
        self.heterogeneous_negative = heterogeneous_negative
        self.heterogeneous_evaluation = heterogeneous_evaluation
        self.neg_samp_strategy = neg_samp_strategy
        self.remove_pos = remove_pos
        self.train2_in_factgraph = train2_in_factgraph
        self.sans_rw = int(sans_rw_hops.split(":")[0])
        self.sans_hops = int(sans_rw_hops.split(":")[1])
        self.symmetric_relations = list(symmetric_relations) if symmetric_relations is not None else []
        self._neg_flip_count = 0
        self._neg_skip_count = 0
        self._last_valid_row_mask = None

    def _register_symmetric_relation_mask(self, dataset):
        sym_mask = torch.zeros(self.num_relation, dtype=torch.bool)
        inv_rel_vocab = getattr(dataset, "inv_relation_vocab", None) or {}
        for rel in self.symmetric_relations:
            if isinstance(rel, int):
                if 0 <= rel < self.num_relation:
                    sym_mask[rel] = True
                else:
                    raise ValueError(f"Symmetric relation id out of range: {rel}")
            elif rel in inv_rel_vocab:
                sym_mask[inv_rel_vocab[rel]] = True
            else:
                raise ValueError(f"Unknown symmetric relation name: {rel}")
        self.register_buffer("symmetric_relation_mask", sym_mask)
        
    def preprocess(self, train_set, valid_set, test_set):
        if self.neg_samp_strategy not in ['sans', 'degree', 'inv_degree', None]:
            raise ValueError(
                f"Unknown negative sampling strategy: {self.neg_samp_strategy}; "
                "possible are 'sans', 'degree', 'inv_degree', and None."
                )
            
        if isinstance(train_set, torch_data.Subset):
            dataset = train_set.dataset
        else:
            dataset = train_set
        self.num_entity = dataset.num_entity
        self.num_relation = dataset.num_relation
        self.register_buffer("graph", dataset.graph)
        # Validation filtering must exclude test edges (train1 + train2 + valid only)
        valid_filter_mask = torch.ones(len(dataset), dtype=torch.bool)
        valid_filter_mask[test_set.indices] = 0
        self.register_buffer("valid_filter_graph", dataset.graph.edge_mask(valid_filter_mask))
        self._register_symmetric_relation_mask(dataset)
        fact_mask = torch.ones(len(dataset), dtype=torch.bool)
        fact_mask[valid_set.indices] = 0
        fact_mask[test_set.indices] = 0
        if self.fact_ratio:
            length = int(len(train_set) * self.fact_ratio)
            index = torch.randperm(len(train_set))[length:]
            train_indices = torch.tensor(train_set.indices)
            fact_mask[train_indices[index]] = 0
            train_set = torch_data.Subset(train_set, index)
        
        # If not train2_in_factgraph, create a separate fact_graph_supervision
        fact_graph_attr = "fact_graph" if self.train2_in_factgraph else "fact_graph_supervision"
        self.register_buffer(fact_graph_attr, dataset.graph.edge_mask(fact_mask))
        
        # Get degree per relation type per node and num of nodes
        if self.neg_samp_strategy in ['degree', 'inv_degree']:
            fact_graph = getattr(self, fact_graph_attr)
            with fact_graph.graph():
                fact_graph.in_degree_per_rel = self.get_in_degree_per_rel(
                    fact_graph.undirected(add_inverse=True)
                )
                fact_graph.num_nodes_per_type = torch.bincount(fact_graph.node_type)
        
        # Adjust fact_graph for message passing if train2 is not used
        if not self.train2_in_factgraph:
            fact_mask[train_set.indices] = 0
            self.register_buffer("fact_graph", dataset.graph.edge_mask(fact_mask))
    
        if self.sample_weight:
            degree_hr = torch.zeros(self.num_entity, self.num_relation, dtype=torch.long)
            degree_tr = torch.zeros(self.num_entity, self.num_relation, dtype=torch.long)
            for h, t, r in train_set:
                degree_hr[h, r] += 1
                degree_tr[t, r] += 1
            self.register_buffer("degree_hr", degree_hr)
            self.register_buffer("degree_tr", degree_tr)

        if self.neg_samp_strategy == 'sans':
            # Create a fact mask for train, valid, and test nodes
            fact_mask = torch.zeros(len(dataset), dtype=torch.bool)
            fact_mask[train_set.indices] = 1
            fact_mask[valid_set.indices] = 1
            fact_mask[test_set.indices] = 1         
            # Extract train graph based on fact mask
            train_graph = dataset.graph.edge_mask(fact_mask)
            
            # Identify unique node types for random walks
            node_indices = train_graph.edge_list[:, :2].flatten()
            rw_nodetypes = torch.unique(self.graph.node_type[torch.unique(node_indices)])
            
            # Perform random walks and build k-matrix
            with self.fact_graph.graph():
                self.fact_graph.k_mat = self.build_k_rw(rw_nodetypes, n_rw=self.sans_rw, k_hop=self.sans_hops)

        return train_set, valid_set, test_set

    def forward(self, batch, all_loss=None, metric=None):
        all_loss = torch.tensor(0, dtype=torch.float32, device=self.device)
        metric = {}

        pred = self.predict(batch, all_loss, metric)
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        if self._last_valid_row_mask is not None:
            valid_rows = self._last_valid_row_mask
            if not valid_rows.any():
                return all_loss, metric
            pos_h_index = pos_h_index[valid_rows]
            pos_t_index = pos_t_index[valid_rows]
            pos_r_index = pos_r_index[valid_rows]

        for criterion, weight in self.criterion.items():
            if criterion == "bce":
                target = torch.zeros_like(pred)
                target[:, 0] = 1
                loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")

                neg_weight = torch.ones_like(pred)
                if self.adversarial_temperature > 0:
                    with torch.no_grad():
                        neg_weight[:, 1:] = F.softmax(pred[:, 1:] / self.adversarial_temperature, dim=-1)
                else:
                    neg_weight[:, 1:] = 1 / self.num_negative
                loss = (loss * neg_weight).sum(dim=-1) / neg_weight.sum(dim=-1)
            elif criterion == "ce":
                target = torch.zeros(len(pred), dtype=torch.long, device=self.device)
                loss = F.cross_entropy(pred, target, reduction="none")
            elif criterion == "ranking":
                positive = pred[:, :1]
                negative = pred[:, 1:]
                target = torch.ones_like(negative)
                loss = F.margin_ranking_loss(positive, negative, target, margin=self.margin, reduction="none")
                loss = loss.mean(dim=-1)
            else:
                raise ValueError("Unknown criterion `%s`" % criterion)

            if self.sample_weight:
                sample_weight = self.degree_hr[pos_h_index, pos_r_index] * self.degree_tr[pos_t_index, pos_r_index]
                sample_weight = 1 / sample_weight.float().sqrt()
                loss = (loss * sample_weight).sum() / sample_weight.sum()
            else:
                loss = loss.mean()

            name = tasks._get_criterion_name(criterion)
            metric[name] = loss
            all_loss += loss * weight

        return all_loss, metric
        
    def _get_adj_mat(self):
        """
        Code adapted from SANS implementation. Get a sparse adjacency matrix 
        of the undirected graph, where the relation types are disregarded
        """
        a_mat = sparse.dok_matrix((self.fact_graph.num_node, self.fact_graph.num_node))
        for (h, t, _) in self.fact_graph.edge_list:
            a_mat[t, h] = 1
            a_mat[h, t] = 1
        a_mat = a_mat.tocsr()
        return a_mat
    
    def build_k_hop(self, k_hop):
        """
        Code adapted from SANS implementation. Get k-hop adjacency matrix.
        """
        if k_hop == 0:
            return None
        
        _a_mat = self._get_adj_mat()
        _k_mat = _a_mat ** (k_hop - 1)
        k_mat = _k_mat * _a_mat + _k_mat

        return k_mat
    
    def build_k_rw(self, rw_nodetypes, n_rw=1000, k_hop=2):
        """
        Get a k-hop adjacency matrix from random walks
        Returns:
            k_mat: sparse |V| * |V| adjacency matrix
        """
        logger.warning('Preprocessing for Structure Aware Negative Sampling (SANS)')
        logger.warning(f'\tApproximation of neighborhood k={self.sans_hops} hop neighborhood using n={self.sans_rw} random walks')
        logger.warning('Set seed for Random Walks to 0')
        np.random.seed(0)

        if n_rw == 0 or k_hop == 0:
            return None

        a_mat = self._get_adj_mat()
        k_mat = sparse.dok_matrix((self.fact_graph.num_node, self.fact_graph.num_node))

        randomly_sampled = 0
        # only perform for those of node type
        rw_nodes = torch.where(torch.isin(self.fact_graph.node_type, rw_nodetypes))[0]
        for i in tqdm(rw_nodes):
            i = i.item()
            neighbors = a_mat[i]
            if len(neighbors.indices) == 0:
                randomly_sampled += 1
                walker = np.random.randint(self.fact_graph.num_node, size=n_rw)
                k_mat[i, walker] = 1
            else:
                for _ in range(0, n_rw):
                    walker = i
                    for _ in range(0, k_hop):
                        idx = np.random.randint(len(neighbors.indices))
                        walker = neighbors.indices[idx]
                        neighbors = a_mat[walker]
                    k_mat[i, walker] += 1
        logger.warning(f'During randomwalks for SANS: randomly_sampled: {randomly_sampled}')
        k_mat = k_mat.tocoo()
        
        # convert to torch.sparse_coo
        values = k_mat.data
        indices = np.vstack((k_mat.row, k_mat.col))
        i = torch.LongTensor(indices)
        v = torch.FloatTensor(values)
        shape = k_mat.shape
        k_mat_torch_coalesced = torch.sparse.FloatTensor(i, v, torch.Size(shape)).coalesce()

        return k_mat_torch_coalesced
    
    def get_in_degree_per_rel(self, graph):  
        """
        Get in degree per node per relation type. Returns a tensor of shape (num_relation, num_node)
        """

        # count the number of occurrence for each relation type for each node
        myindex = graph.edge_list[:, 0]
        relation_type = graph.edge_list[:, 2]
        # one hot encoding of relation types
        myinput = torch.t(F.one_hot(relation_type))
        # calculate
        degree_in_type = myinput.new_zeros(graph.num_relation,  graph.num_node) # which output dim
        degree_in_type = torch_scatter.scatter_add(myinput, myindex, out=degree_in_type)
        
        return degree_in_type
        
        
    def _build_candidate_mask(
        self,
        match_graph,
        pos_h_index,
        pos_t_index,
        pos_r_index,
        corrupt_tail=True,
        remove_pos=True,
        heterogeneous=False,
        node_type=None,
        num_entity=None,
    ):
        batch_size = len(pos_h_index)
        num_ent = self.num_entity if num_entity is None else num_entity
        mask = torch.ones(batch_size, num_ent, dtype=torch.bool, device=self.device)
        if batch_size == 0:
            return mask

        if heterogeneous:
            ref_type = node_type[pos_t_index] if corrupt_tail else node_type[pos_h_index]
            mask[node_type.unsqueeze(0) != ref_type.unsqueeze(-1)] = 0

        if remove_pos:
            any_idx = -torch.ones_like(pos_h_index)
            if corrupt_tail:
                pattern = torch.stack([pos_h_index, any_idx, pos_r_index], dim=-1)
                edge_index, num_truth = match_graph.match(pattern)
                truth_index = match_graph.edge_list[edge_index, 1]
            else:
                pattern = torch.stack([any_idx, pos_t_index, pos_r_index], dim=-1)
                edge_index, num_truth = match_graph.match(pattern)
                truth_index = match_graph.edge_list[edge_index, 0]
            pos_index = torch.repeat_interleave(num_truth)
            mask[pos_index, truth_index] = 0

            # Symmetric unordered relations: also mask reverse known pairs and self-pairing
            if hasattr(self, "symmetric_relation_mask") and self.symmetric_relation_mask.any():
                sym_rows = torch.where(self.symmetric_relation_mask[pos_r_index])[0]
                if len(sym_rows) > 0:
                    sym_any = -torch.ones_like(sym_rows)
                    sym_r = pos_r_index[sym_rows]
                    if corrupt_tail:
                        sym_anchor = pos_h_index[sym_rows]
                        rev_pattern = torch.stack([sym_any, sym_anchor, sym_r], dim=-1)
                        rev_edge_index, num_rev = match_graph.match(rev_pattern)
                        rev_truth = match_graph.edge_list[rev_edge_index, 0]
                    else:
                        sym_anchor = pos_t_index[sym_rows]
                        rev_pattern = torch.stack([sym_anchor, sym_any, sym_r], dim=-1)
                        rev_edge_index, num_rev = match_graph.match(rev_pattern)
                        rev_truth = match_graph.edge_list[rev_edge_index, 1]
                    rev_rows = sym_rows[torch.repeat_interleave(num_rev)]
                    mask[rev_rows, rev_truth] = 0
                    mask[sym_rows, sym_anchor] = 0

        return mask

    def target(self, batch):
        # Use train1+train2+valid graph during validation; full graph only during test
        split = getattr(self, "split", "test")
        if split == "valid" and hasattr(self, "valid_filter_graph"):
            match_graph = self.valid_filter_graph
        else:
            match_graph = self.graph

        pos_h_index, pos_t_index, pos_r_index = batch.t()
        node_type = self.fact_graph.node_type

        t_mask = self._build_candidate_mask(
            match_graph,
            pos_h_index,
            pos_t_index,
            pos_r_index,
            corrupt_tail=True,
            remove_pos=self.remove_pos,
            heterogeneous=self.heterogeneous_evaluation,
            node_type=node_type,
            num_entity=self.num_entity,
        )
        h_mask = self._build_candidate_mask(
            match_graph,
            pos_h_index,
            pos_t_index,
            pos_r_index,
            corrupt_tail=False,
            remove_pos=self.remove_pos,
            heterogeneous=self.heterogeneous_evaluation,
            node_type=node_type,
            num_entity=self.num_entity,
        )

        mask = torch.stack([t_mask, h_mask], dim=1)
        target = torch.stack([pos_t_index, pos_h_index], dim=1)

        # in case of GPU OOM
        return mask.cpu(), target.cpu()

    def evaluate(self, pred, target):
        mask, target = target

        # pred: [batch_size, 2, num_entity]
        # target: [batch_size, 2]
        # index 0 is tail prediction, index 1 is head prediction
        pos_pred = pred.gather(-1, target.unsqueeze(-1))

        if self.filtered_ranking:
            ranking = torch.sum((pos_pred <= pred) & mask, dim=-1) + 1
        else:
            unfiltered_mask = torch.ones_like(mask, dtype=torch.bool)
            unfiltered_mask.scatter_(-1, target.unsqueeze(-1), False)
            ranking = torch.sum((pos_pred <= pred) & unfiltered_mask, dim=-1) + 1

        need_binary = any(m in {"auroc", "ap", "aupr", "auprc"} for m in self.metric)
        if need_binary:
            prob = mask.long().float()

            neg_t = functional.multinomial(prob[:, 0, :], 1, replacement=True)
            neg_h = functional.multinomial(prob[:, 1, :], 1, replacement=True)

            mask_neg = torch.cat((neg_t, neg_h), -1)
            neg_pred = pred.gather(-1, mask_neg.unsqueeze(-1))

            binary_pred = torch.stack((pos_pred.flatten(), neg_pred.flatten()), 1)
            binary_target = torch.zeros_like(binary_pred)
            binary_target[:, 0] = 1

            binary_pred = binary_pred.flatten()
            binary_target = binary_target.flatten()

        metric = {}

        need_topk = any(m.startswith(("precision@", "recall@")) for m in self.metric)
        if need_topk:
            filtered_pred = pred.clone()
            filtered_pred[~mask] = -float("inf")
            filtered_pred.scatter_(-1, target.unsqueeze(-1), pos_pred)

        def get_topk_hit(k):
            k = min(k, filtered_pred.shape[-1])
            topk_index = filtered_pred.topk(k, dim=-1).indices
            hit = (topk_index == target.unsqueeze(-1)).any(dim=-1).float()
            return hit

        def get_precision_at_k(k):
            hit = get_topk_hit(k)
            return (hit / k).mean()

        def get_recall_at_k(k):
            hit = get_topk_hit(k)
            return hit.mean()

        def get_ndcg_at_k(k):
            rank = ranking.float()
            ndcg = torch.where(
                rank <= k,
                1.0 / torch.log2(rank + 1),
                torch.zeros_like(rank)
            )
            return ndcg.mean()

        for _metric in self.metric:
            if _metric == "mr":
                score = ranking.float().mean()

            elif _metric == "mrr":
                score = (1 / ranking.float()).mean()

            elif _metric.startswith("hits@"):
                threshold = int(_metric[5:])
                score = (ranking <= threshold).float().mean()

            elif _metric == "auroc":
                score = metrics.area_under_roc(binary_pred, binary_target)

            elif _metric in ["ap", "aupr", "auprc"]:
                score = metrics.area_under_prc(binary_pred, binary_target)

            elif _metric.startswith("ndcg@"):
                k = int(_metric.split("@")[1])
                score = get_ndcg_at_k(k)

            elif _metric.startswith("precision@"):
                k = int(_metric.split("@")[1])
                score = get_precision_at_k(k)

            elif _metric.startswith("recall@"):
                k = int(_metric.split("@")[1])
                score = get_recall_at_k(k)

            else:
                continue

            if _metric == "aupr":
                name = "aupr"
            elif _metric == "auprc":
                name = "auprc"
            elif _metric.startswith("ndcg@"):
                name = _metric
            elif _metric.startswith("precision@"):
                name = _metric
            elif _metric.startswith("recall@"):
                name = _metric
            else:
                name = tasks._get_metric_name(_metric)

            metric[name] = score

        return metric
    
    def predict(self, batch, all_loss=None, metric=None):
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        batch_size = len(batch)

        if all_loss is None:
            # test
            all_index = torch.arange(self.num_entity, device=self.device) # evaluate against all nodes
            t_preds = []
            h_preds = []
            num_negative = self.num_entity if self.full_batch_eval else self.num_negative
            for neg_index in all_index.split(num_negative):
                r_index = pos_r_index.unsqueeze(-1).expand(-1, len(neg_index))
                h_index, t_index = torch.meshgrid(pos_h_index, neg_index)
                fact_graph = self.fact_graph
                t_pred = self.model(fact_graph, h_index, t_index, r_index, all_loss=all_loss, metric=metric)
                t_preds.append(t_pred)
            t_pred = torch.cat(t_preds, dim=-1)
            for neg_index in all_index.split(num_negative):
                r_index = pos_r_index.unsqueeze(-1).expand(-1, len(neg_index))
                t_index, h_index = torch.meshgrid(pos_t_index, neg_index)
                fact_graph = self.fact_graph
                h_pred = self.model(fact_graph, h_index, t_index, r_index, all_loss=all_loss, metric=metric)

                h_preds.append(h_pred)
                
            h_pred = torch.cat(h_preds, dim=-1)
            pred = torch.stack([t_pred, h_pred], dim=1)
            # in case of GPU OOM
            pred = pred.cpu()
        else:
            # train
            fact_graph = self.fact_graph
            if self.strict_negative:
                h_index, t_index, r_index, valid_rows = self._strict_negative_triples(
                    pos_h_index,
                    pos_t_index,
                    pos_r_index,
                    fact_graph=self.fact_graph if self.train2_in_factgraph else self.fact_graph_supervision,
                    node_type=self.fact_graph.node_type,
                    num_entity=self.num_entity,
                )
                self._last_valid_row_mask = valid_rows
                if not valid_rows.any():
                    return torch.zeros(0, self.num_negative + 1, device=self.device)
            else:
                self._last_valid_row_mask = None
                neg_index = torch.randint(self.num_entity, (batch_size, self.num_negative), device=self.device)
                h_index = pos_h_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
                t_index = pos_t_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
                r_index = pos_r_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
                t_index[:batch_size // 2, 1:] = neg_index[:batch_size // 2]
                h_index[batch_size // 2:, 1:] = neg_index[batch_size // 2:]
            pred = self.model(fact_graph, h_index, t_index, r_index, all_loss=all_loss, metric=metric)
        return pred

    @torch.no_grad()
    def _sample_negatives_from_mask(self, mask, pos_h, pos_t, pos_r, fact_graph, node_type, corrupt_tail=True):
        if len(mask) == 0:
            return torch.empty((0, self.num_negative), dtype=torch.long, device=self.device)
        num_candidate = mask.sum(dim=-1)
        if not (num_candidate > 0).all():
            raise RuntimeError("Empty negative candidate set passed to negative sampler")

        if self.neg_samp_strategy in ['sans', 'degree', 'inv_degree']:
            if self.neg_samp_strategy == "sans":
                k_mat = self.fact_graph.k_mat
                anchor = pos_t if corrupt_tail else pos_h
                rw = util.get_sparse_rows(k_mat, anchor)
                prob = torch.zeros_like(rw, dtype=torch.float)
                prob[mask] = rw[mask] + 1
            else:
                degree_in_rel = fact_graph.in_degree_per_rel
                num_nodes_per_type = fact_graph.num_nodes_per_type
                if corrupt_tail:
                    if self.neg_samp_strategy == "degree":
                        degree_values = degree_in_rel[pos_r + self.graph.num_relation].float()
                    else:
                        pos_h_type = node_type[pos_h]
                        degree_values = num_nodes_per_type[pos_h_type].unsqueeze(1) - degree_in_rel[pos_r + self.graph.num_relation].float()
                else:
                    if self.neg_samp_strategy == "degree":
                        degree_values = degree_in_rel[pos_r].float()
                    else:
                        pos_t_type = node_type[pos_t]
                        degree_values = num_nodes_per_type[pos_t_type].unsqueeze(1) - degree_in_rel[pos_r].float()
                prob = torch.zeros_like(degree_values, dtype=torch.float)
                prob[mask] = degree_values[mask] + 1
            neg = functional.multinomial(prob, self.num_negative, replacement=True)
        else:
            neg_candidate = mask.nonzero()[:, 1]
            neg = functional.variadic_sample(neg_candidate, num_candidate, self.num_negative)

        # Verify every sampled negative is valid (respects entity type and excludes known positives)
        if not mask.gather(1, neg).all():
            raise AssertionError("Negative sampler produced an invalid or positive candidate")
        return neg

    @torch.no_grad()
    def _strict_negative_triples(self, pos_h_index, pos_t_index, pos_r_index, fact_graph, node_type, num_entity):
        batch_size = len(pos_h_index)
        corrupt_tail = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        corrupt_tail[:batch_size // 2] = True

        # Build masks for initial tail/head corruption split
        tail_rows = torch.where(corrupt_tail)[0]
        head_rows = torch.where(~corrupt_tail)[0]

        t_mask = self._build_candidate_mask(
            fact_graph, pos_h_index[tail_rows], pos_t_index[tail_rows], pos_r_index[tail_rows],
            corrupt_tail=True, remove_pos=True, heterogeneous=self.heterogeneous_negative,
            node_type=node_type, num_entity=num_entity,
        )
        h_mask = self._build_candidate_mask(
            fact_graph, pos_h_index[head_rows], pos_t_index[head_rows], pos_r_index[head_rows],
            corrupt_tail=False, remove_pos=True, heterogeneous=self.heterogeneous_negative,
            node_type=node_type, num_entity=num_entity,
        )

        empty_t = t_mask.sum(dim=-1) == 0
        empty_h = h_mask.sum(dim=-1) == 0
        valid_rows = torch.ones(batch_size, dtype=torch.bool, device=self.device)

        if empty_t.any() or empty_h.any():
            flipped_to_head = tail_rows[empty_t]
            flipped_to_tail = head_rows[empty_h]
            if len(flipped_to_head) > 0:
                corrupt_tail[flipped_to_head] = False
                self._neg_flip_count += int(len(flipped_to_head))
            if len(flipped_to_tail) > 0:
                corrupt_tail[flipped_to_tail] = True
                self._neg_flip_count += int(len(flipped_to_tail))

            # Recompute masks after flipping sides
            tail_rows = torch.where(corrupt_tail)[0]
            head_rows = torch.where(~corrupt_tail)[0]
            t_mask = self._build_candidate_mask(
                fact_graph, pos_h_index[tail_rows], pos_t_index[tail_rows], pos_r_index[tail_rows],
                corrupt_tail=True, remove_pos=True, heterogeneous=self.heterogeneous_negative,
                node_type=node_type, num_entity=num_entity,
            )
            h_mask = self._build_candidate_mask(
                fact_graph, pos_h_index[head_rows], pos_t_index[head_rows], pos_r_index[head_rows],
                corrupt_tail=False, remove_pos=True, heterogeneous=self.heterogeneous_negative,
                node_type=node_type, num_entity=num_entity,
            )

            still_empty_t = t_mask.sum(dim=-1) == 0
            still_empty_h = h_mask.sum(dim=-1) == 0
            if still_empty_t.any():
                valid_rows[tail_rows[still_empty_t]] = False
                self._neg_skip_count += int(still_empty_t.sum().item())
                tail_rows = tail_rows[~still_empty_t]
                t_mask = t_mask[~still_empty_t]
            if still_empty_h.any():
                valid_rows[head_rows[still_empty_h]] = False
                self._neg_skip_count += int(still_empty_h.sum().item())
                head_rows = head_rows[~still_empty_h]
                h_mask = h_mask[~still_empty_h]
            if still_empty_t.any() or still_empty_h.any():
                logger.warning(
                    "Skipped %d training triple(s) with zero valid head and tail negative candidates "
                    "(cumulative flips=%d, skips=%d).",
                    int((~valid_rows).sum().item()), self._neg_flip_count, self._neg_skip_count,
                )

        h_index = pos_h_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
        t_index = pos_t_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
        r_index = pos_r_index.unsqueeze(-1).repeat(1, self.num_negative + 1)

        if len(tail_rows) > 0:
            neg_t = self._sample_negatives_from_mask(
                t_mask, pos_h_index[tail_rows], pos_t_index[tail_rows], pos_r_index[tail_rows],
                fact_graph, node_type, corrupt_tail=True,
            )
            t_index[tail_rows, 1:] = neg_t
        if len(head_rows) > 0:
            neg_h = self._sample_negatives_from_mask(
                h_mask, pos_h_index[head_rows], pos_t_index[head_rows], pos_r_index[head_rows],
                fact_graph, node_type, corrupt_tail=False,
            )
            h_index[head_rows, 1:] = neg_h

        if not valid_rows.all():
            h_index = h_index[valid_rows]
            t_index = t_index[valid_rows]
            r_index = r_index[valid_rows]

        return h_index, t_index, r_index, valid_rows

    @torch.no_grad()
    def _strict_negative(self, pos_h_index, pos_t_index, pos_r_index):
        fact_graph = self.fact_graph if self.train2_in_factgraph else self.fact_graph_supervision
        h_index, t_index, _, valid_rows = self._strict_negative_triples(
            pos_h_index, pos_t_index, pos_r_index,
            fact_graph=fact_graph,
            node_type=self.fact_graph.node_type,
            num_entity=self.num_entity,
        )
        # Preserve legacy signature for callers inspecting negative indices
        neg_t = t_index[:, 1:]
        neg_h = h_index[:, 1:]
        corrupted_t = (t_index[:, 1:] != t_index[:, :1]).any(dim=-1)
        return torch.where(corrupted_t.unsqueeze(-1), neg_t, neg_h)
    
    
@R.register("tasks.KnowledgeGraphCompletionBiomedInductive")
class KnowledgeGraphCompletionBiomedInductive(KnowledgeGraphCompletionBiomed, core.Configurable):
    """
    Inductive reasoning class for biomedical data.
    
    This method is inherited from the KnowledgeGraphCompletionBiomed class and 
    performs inductive reasoning. Unlike traditional training—where the inference 
    and training graphs are the same—this implementation uses a distinct inference 
    graph.
    
    Conceptually, the same functions are available, but this method operates on 
    the separate training and inference graphs during training and testing time, 
    respectively.
    """

    def __init__(self, model, criterion="bce",
                metric=(
                            "mr", "mrr",
                            "hits@1", "hits@3", "hits@10", "hits@20", "hits@50", "hits@100",
                            "ndcg@10", "ndcg@20", "ndcg@30", "ndcg@50",
                            "precision@10", "precision@20", "precision@30", "precision@50",
                            "recall@10", "recall@20", "recall@30", "recall@50"
                        ),
                 num_negative=128, margin=6, adversarial_temperature=0, strict_negative=True,
                 heterogeneous_negative=False, heterogeneous_evaluation=False, filtered_ranking=True,
                 fact_ratio=None, sample_weight=True,
                 full_batch_eval=False, 
                 remove_pos=True,
                 symmetric_relations=None):
        super(KnowledgeGraphCompletionBiomedInductive, self).__init__(model=model, criterion=criterion, metric=metric, 
                                                             num_negative=num_negative, margin=margin,
                                                             adversarial_temperature=adversarial_temperature, 
                                                             strict_negative=strict_negative,
                                                             filtered_ranking=filtered_ranking, fact_ratio=fact_ratio,
                                                             sample_weight=sample_weight, full_batch_eval=full_batch_eval,
                                                             symmetric_relations=symmetric_relations)
        self.heterogeneous_negative = heterogeneous_negative
        self.heterogeneous_evaluation = heterogeneous_evaluation
        self.remove_pos = remove_pos
        
    def preprocess(self, train_set, valid_set, test_set):
        if isinstance(train_set, torch_data.Subset):
            dataset = train_set.dataset
        else:
            dataset = train_set
        self.num_entity = dataset.num_entity
        self.num_relation = dataset.num_relation
        self.register_buffer("fact_graph", dataset.graph)
        self._register_symmetric_relation_mask(dataset)

        if self.sample_weight:
            degree_hr = torch.zeros(self.num_entity, self.num_relation, dtype=torch.long)
            degree_tr = torch.zeros(self.num_entity, self.num_relation, dtype=torch.long)
            for h, t, r in train_set:
                degree_hr[h, r] += 1
                degree_tr[t, r] += 1
            self.register_buffer("degree_hr", degree_hr)
            self.register_buffer("degree_tr", degree_tr)


        self.register_buffer("train_graph", dataset.train_graph)
        self.register_buffer("valid_graph", dataset.valid_graph)
        self.register_buffer("test_graph", dataset.test_graph)
        self.register_buffer("full_valid_graph", dataset.full_valid_graph)
        self.register_buffer("full_test_graph", dataset.full_test_graph)


        return train_set, valid_set, test_set

    
    def target(self, batch):
        # test target
        batch_size = len(batch)
        # use the right graph to match the pattern for filtered protocol
        if self.split == "valid":
            match_graph = getattr(self, "full_valid_graph")
        elif self.split == "test":
            match_graph = getattr(self, "full_test_graph")
        else:
            raise ValueError(f"Unsupported evaluation split: {self.split}")
        graph = getattr(self, "%s_graph" % self.split)
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        node_type = graph.node_type

        t_mask = self._build_candidate_mask(
            match_graph,
            pos_h_index,
            pos_t_index,
            pos_r_index,
            corrupt_tail=True,
            remove_pos=self.remove_pos,
            heterogeneous=self.heterogeneous_evaluation,
            node_type=node_type,
            num_entity=graph.num_node,
        )
        h_mask = self._build_candidate_mask(
            match_graph,
            pos_h_index,
            pos_t_index,
            pos_r_index,
            corrupt_tail=False,
            remove_pos=self.remove_pos,
            heterogeneous=self.heterogeneous_evaluation,
            node_type=node_type,
            num_entity=graph.num_node,
        )

        mask = torch.stack([t_mask, h_mask], dim=1)
        target = torch.stack([pos_t_index, pos_h_index], dim=1)

        # in case of GPU OOM
        return mask.cpu(), target.cpu()
    
    def evaluate(self, pred, target):
        mask, target = target

        pos_pred = pred.gather(-1, target.unsqueeze(-1))
        if self.filtered_ranking:
            ranking = torch.sum((pos_pred <= pred) & mask, dim=-1) + 1
        else:
            unfiltered_mask = torch.ones_like(mask, dtype=torch.bool)
            unfiltered_mask.scatter_(-1, target.unsqueeze(-1), False)
            ranking = torch.sum((pos_pred <= pred) & unfiltered_mask, dim=-1) + 1

        metric = {}
        for _metric in self.metric:
            if _metric == "mr":
                score = ranking.float().mean()

            elif _metric == "mrr":
                score = (1 / ranking.float()).mean()

            elif _metric.startswith("hits@"):
                threshold = int(_metric[5:])
                score = (ranking <= threshold).float().mean()

            elif _metric.startswith("ndcg@"):
                k = int(_metric.split("@")[1])
                score = torch.where(
                    ranking <= k,
                    1.0 / torch.log2(ranking.float() + 1),
                    torch.zeros_like(ranking.float())
                ).mean()

            elif _metric.startswith("precision@"):
                k = int(_metric.split("@")[1])
                hit = (ranking <= k).float()
                score = (hit / k).mean()

            elif _metric.startswith("recall@"):
                k = int(_metric.split("@")[1])
                score = (ranking <= k).float().mean()

            else:
                raise ValueError("Unknown metric `%s`" % _metric)

            if (
                _metric.startswith("ndcg@")
                or _metric.startswith("precision@")
                or _metric.startswith("recall@")
            ):
                name = _metric
            else:
                name = tasks._get_metric_name(_metric)

            metric[name] = score

        return metric
    
    def predict(self, batch, all_loss=None, metric=None):
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        batch_size = len(batch)
        graph = getattr(self, "%s_graph" % self.split)

        if all_loss is None:
            # test
            all_index = torch.arange(graph.num_node, device=self.device)
            t_preds = []
            h_preds = []
            num_negative = graph.num_node if self.full_batch_eval else self.num_negative
            for neg_index in all_index.split(num_negative):
                r_index = pos_r_index.unsqueeze(-1).expand(-1, len(neg_index))
                h_index, t_index = torch.meshgrid(pos_h_index, neg_index)
                t_pred = self.model(graph, h_index, t_index, r_index, all_loss=all_loss, metric=metric)
                t_preds.append(t_pred)
            t_pred = torch.cat(t_preds, dim=-1)
            for neg_index in all_index.split(num_negative):
                r_index = pos_r_index.unsqueeze(-1).expand(-1, len(neg_index))
                t_index, h_index = torch.meshgrid(pos_t_index, neg_index)
                h_pred = self.model(graph, h_index, t_index, r_index, all_loss=all_loss, metric=metric)
                h_preds.append(h_pred)
            h_pred = torch.cat(h_preds, dim=-1)
            pred = torch.stack([t_pred, h_pred], dim=1)
            # in case of GPU OOM
            pred = pred.cpu()
        else:
            # train
            if self.strict_negative:
                h_index, t_index, r_index, valid_rows = self._strict_negative_triples(
                    pos_h_index,
                    pos_t_index,
                    pos_r_index,
                    fact_graph=graph,
                    node_type=graph.node_type,
                    num_entity=graph.num_node,
                )
                self._last_valid_row_mask = valid_rows
                if not valid_rows.any():
                    return torch.zeros(0, self.num_negative + 1, device=self.device)
            else:
                self._last_valid_row_mask = None
                neg_index = torch.randint(graph.num_node, (batch_size, self.num_negative), device=self.device)
                h_index = pos_h_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
                t_index = pos_t_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
                r_index = pos_r_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
                t_index[:batch_size // 2, 1:] = neg_index[:batch_size // 2]
                h_index[batch_size // 2:, 1:] = neg_index[batch_size // 2:]
            pred = self.model(graph, h_index, t_index, r_index, all_loss=all_loss, metric=metric)
        return pred

    @torch.no_grad()
    def _strict_negative(self, pos_h_index, pos_t_index, pos_r_index):
        graph = getattr(self, "%s_graph" % self.split)
        h_index, t_index, _, _ = self._strict_negative_triples(
            pos_h_index, pos_t_index, pos_r_index,
            fact_graph=graph,
            node_type=graph.node_type,
            num_entity=graph.num_node,
        )
        neg_t = t_index[:, 1:]
        neg_h = h_index[:, 1:]
        corrupted_t = (t_index[:, 1:] != t_index[:, :1]).any(dim=-1)
        return torch.where(corrupted_t.unsqueeze(-1), neg_t, neg_h)
