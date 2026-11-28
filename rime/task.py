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
                 remove_pos=True,  train2_in_factgraph=True,
                 use_sparse_positive_weight=False,
                 sparse_weight_lambda=0.5,
                 sparse_weight_max=3.0,
                 sparse_degree_threshold=None):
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
        self.use_sparse_positive_weight = use_sparse_positive_weight
        self.sparse_weight_lambda = sparse_weight_lambda
        self.sparse_weight_max = sparse_weight_max
        self.sparse_degree_threshold = sparse_degree_threshold
        self.sans_rw = int(sans_rw_hops.split(":")[0])
        self.sans_hops = int(sans_rw_hops.split(":")[1])
        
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

        if self.use_sparse_positive_weight:
            target_relation_degree = torch.zeros(self.num_relation, self.num_entity, dtype=torch.long)
            for h, t, r in train_set:
                target_relation_degree[r, t] += 1
            self.register_buffer("target_relation_degree", target_relation_degree)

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

    def _sparse_positive_stat(self, pos_t_index, pos_r_index):
        if not self.use_sparse_positive_weight:
            return None, None
        degree = self.target_relation_degree[pos_r_index, pos_t_index].float()
        sparse_weight = 1 + float(self.sparse_weight_lambda) / torch.sqrt(1 + degree)
        sparse_weight = sparse_weight.clamp(max=float(self.sparse_weight_max))
        if self.sparse_degree_threshold is not None:
            sparse_weight = torch.where(
                degree <= float(self.sparse_degree_threshold),
                sparse_weight,
                torch.ones_like(sparse_weight),
            )
        return degree, sparse_weight

    def forward(self, batch, all_loss=None, metric=None):
        all_loss = torch.tensor(0, dtype=torch.float32, device=self.device)
        metric = {}

        pred = self.predict(batch, all_loss, metric)
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        target_relation_degree, sparse_positive_weight = self._sparse_positive_stat(pos_t_index, pos_r_index)

        for criterion, weight in self.criterion.items():
            if criterion == "bce":
                target = torch.zeros_like(pred)
                target[:, 0] = 1
                loss = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
                if sparse_positive_weight is not None:
                    loss[:, 0] = loss[:, 0] * sparse_positive_weight.to(loss.device)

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
                if sparse_positive_weight is not None:
                    loss = loss * sparse_positive_weight.to(loss.device)
            elif criterion == "ranking":
                positive = pred[:, :1]
                negative = pred[:, 1:]
                target = torch.ones_like(negative)
                loss = F.margin_ranking_loss(positive, negative, target, margin=self.margin, reduction="none")
                loss = loss.mean(dim=-1)
                if sparse_positive_weight is not None:
                    loss = loss * sparse_positive_weight.to(loss.device)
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

        if target_relation_degree is not None:
            metric["sparse_positive_weight_mean"] = sparse_positive_weight.mean()
            metric["sparse_positive_weight_max"] = sparse_positive_weight.max()
            metric["target_relation_degree_mean"] = target_relation_degree.mean()
            metric["fraction deg_r(t) <= 1"] = (target_relation_degree <= 1).float().mean()
            metric["fraction deg_r(t) <= 5"] = (target_relation_degree <= 5).float().mean()
            metric["fraction deg_r(t) <= 10"] = (target_relation_degree <= 10).float().mean()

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
        
        
    def target(self, batch):
        # test target
        batch_size = len(batch)
        pos_h_index, pos_t_index, pos_r_index = batch.t()
        any = -torch.ones_like(pos_h_index)
        node_type = self.fact_graph.node_type

        pattern = torch.stack([pos_h_index, any, pos_r_index], dim=-1)
        edge_index, num_t_truth = self.graph.match(pattern)
        t_truth_index = self.graph.edge_list[edge_index, 1]
        pos_index = torch.repeat_interleave(num_t_truth)
        t_mask = torch.ones(batch_size, self.num_entity, dtype=torch.bool, device=self.device)
        if self.remove_pos:
            t_mask[pos_index, t_truth_index] = 0
        if self.heterogeneous_evaluation:
            t_mask[node_type.unsqueeze(0) != node_type[pos_t_index].unsqueeze(-1)] = 0

        pattern = torch.stack([any, pos_t_index, pos_r_index], dim=-1)
        edge_index, num_h_truth = self.graph.match(pattern)
        h_truth_index = self.graph.edge_list[edge_index, 0]
        pos_index = torch.repeat_interleave(num_h_truth)
        h_mask = torch.ones(batch_size, self.num_entity, dtype=torch.bool, device=self.device)
        if self.remove_pos:
            h_mask[pos_index, h_truth_index] = 0
        if self.heterogeneous_evaluation:
            h_mask[node_type.unsqueeze(0) != node_type[pos_h_index].unsqueeze(-1)] = 0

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
            if self.strict_negative:
                neg_index = self._strict_negative(pos_h_index, pos_t_index, pos_r_index)
            else:
                neg_index = torch.randint(self.num_entity, (batch_size, self.num_negative), device=self.device)
            h_index = pos_h_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
            t_index = pos_t_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
            r_index = pos_r_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
            t_index[:batch_size // 2, 1:] = neg_index[:batch_size // 2]
            h_index[batch_size // 2:, 1:] = neg_index[batch_size // 2:]
            fact_graph = self.fact_graph
            pred = self.model(fact_graph, h_index, t_index, r_index, all_loss=all_loss, metric=metric)
        return pred
    

    
    @torch.no_grad()
    def _strict_negative(self, pos_h_index, pos_t_index, pos_r_index):
        batch_size = len(pos_h_index)
        any = -torch.ones_like(pos_h_index)
        node_type = self.fact_graph.node_type
        fact_graph = self.fact_graph if self.train2_in_factgraph else self.fact_graph_supervision        
        
        ####################### 
        # sample negative tail # (pos_h, r, neg_t)
        ####################### 
        pattern = torch.stack([pos_h_index, any, pos_r_index], dim=-1)
        pattern = pattern[:batch_size // 2]
        pos_h_type = node_type[pattern[:, 0]]
        

        # Get positive indices
        edge_index, num_t_truth = fact_graph.match(pattern)
        t_truth_index = fact_graph.edge_list[edge_index, 1]
        if self.neg_samp_strategy in ['degree', 'inv_degree']:
            degree_in_rel = fact_graph.in_degree_per_rel
            num_nodes_per_type = fact_graph.num_nodes_per_type

        pos_index = torch.repeat_interleave(num_t_truth)
        
        
        # remove undesired node type
        if self.heterogeneous_negative:
            pos_t_type = node_type[pos_t_index[:batch_size // 2]]
            t_mask = pos_t_type.unsqueeze(-1) == node_type.unsqueeze(0)
        else:
            t_mask = torch.ones(len(pattern), self.num_entity, dtype=torch.bool, device=self.device)
        # remove positive
        t_mask[pos_index, t_truth_index] = 0 # remove positives
        
        ## sample tails not in fact graph
        if self.neg_samp_strategy in ['sans', 'degree', 'inv_degree']:
            if self.neg_samp_strategy == "sans":
                k_mat = self.fact_graph.k_mat
                pos_t = pos_t_index[:batch_size //2] # get pos_t
                rw = util.get_sparse_rows(k_mat, pos_t) # get random walks of pos_t nodes
                prob = torch.zeros_like(rw, dtype=torch.float)  # Initialize a result tensor
                prob[t_mask] = (rw[t_mask] + 1) # mask
            else:
                pos_r = pattern[:, 2]
                if self.neg_samp_strategy == "degree":
                    degree_values = degree_in_rel[pos_r + self.graph.num_relation].float()
                else:  # inv_degree
                    degree_values = num_nodes_per_type[pos_h_type].unsqueeze(1) - degree_in_rel[pos_r + self.graph.num_relation].float()
                prob = torch.zeros_like(degree_values, dtype=torch.float)
                prob[t_mask] = degree_values[t_mask] + 1
            neg_t_index = functional.multinomial(prob, self.num_negative, replacement=True)
        else: # variadic sampling of negatives uniformly
            # get the candidates in one list
            neg_t_candidate = t_mask.nonzero()[:, 1]
            # get number of candidates belonging to each triplet
            num_t_candidate = t_mask.sum(dim=-1)
            # sample num_negative from candidate list, knowing (over neg_t_candidate) how many belong to each triplet
            neg_t_index = functional.variadic_sample(neg_t_candidate, num_t_candidate, self.num_negative)


        ####################### 
        # sample negative heads # (neg_h, r-1, pos_t)
        ####################### 
        pattern = torch.stack([any, pos_t_index, pos_r_index], dim=-1)
        pattern = pattern[batch_size // 2:]
        pos_t_type = node_type[pattern[:, 1]]
        
        edge_index, num_h_truth = fact_graph.match(pattern)
        h_truth_index = fact_graph.edge_list[edge_index, 0]
            
        pos_index = torch.repeat_interleave(num_h_truth)
        # remove undesired node type
        if self.heterogeneous_negative:
            pos_h_type = node_type[pos_h_index[batch_size // 2:]]
            h_mask = pos_h_type.unsqueeze(-1) == node_type.unsqueeze(0)
        else:
            h_mask = torch.ones(len(pattern), self.num_entity, dtype=torch.bool, device=self.device)
        # remove positive
        h_mask[pos_index, h_truth_index] = 0
        
        if self.neg_samp_strategy in ['sans', 'degree', 'inv_degree']:
            if self.neg_samp_strategy == "sans":                
                pos_h = pos_h_index[batch_size // 2:] # get pos_h
                rw = util.get_sparse_rows(k_mat, pos_h) # get random walks of pos_h nodes
                prob = torch.zeros_like(rw, dtype=torch.float)  # Initialize a result tensor
                prob[h_mask] = (rw[h_mask] + 1) # mask
            else:
                pos_r = pattern[:, 2]
                if self.neg_samp_strategy == "degree":
                    degree_values = degree_in_rel[pos_r].float()
                else:   # inv_degree
                    degree_values = num_nodes_per_type[pos_t_type].unsqueeze(1) - degree_in_rel[pos_r].float()
                prob = torch.zeros_like(degree_values, dtype=torch.float)
                prob[h_mask] = degree_values[h_mask] + 1
            neg_h_index = functional.multinomial(prob, self.num_negative, replacement=True)
        else: # variadic sampling of negatives uniformly
            neg_h_candidate = h_mask.nonzero()[:, 1]
            num_h_candidate = h_mask.sum(dim=-1)
            neg_h_index = functional.variadic_sample(neg_h_candidate, num_h_candidate, self.num_negative)
        
        neg_index = torch.cat([neg_t_index, neg_h_index])
        return neg_index
    
    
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
                 remove_pos=True):
        super(KnowledgeGraphCompletionBiomedInductive, self).__init__(model=model, criterion=criterion, metric=metric, 
                                                             num_negative=num_negative, margin=margin,
                                                             adversarial_temperature=adversarial_temperature, 
                                                             strict_negative=strict_negative,
                                                             filtered_ranking=filtered_ranking, fact_ratio=fact_ratio,
                                                             sample_weight=sample_weight, full_batch_eval=full_batch_eval)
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
        any = -torch.ones_like(pos_h_index)
        node_type = graph.node_type

        pattern = torch.stack([pos_h_index, any, pos_r_index], dim=-1)
        edge_index, num_t_truth = match_graph.match(pattern)
        t_truth_index = match_graph.edge_list[edge_index, 1]
        pos_index = torch.repeat_interleave(num_t_truth)
        t_mask = torch.ones(batch_size, graph.num_node, dtype=torch.bool, device=self.device)
        if self.remove_pos:
            t_mask[pos_index, t_truth_index] = 0
        if self.heterogeneous_evaluation:
            t_mask[node_type.unsqueeze(0) != node_type[pos_t_index].unsqueeze(-1)] = 0

        pattern = torch.stack([any, pos_t_index, pos_r_index], dim=-1)
        edge_index, num_h_truth = match_graph.match(pattern)
        h_truth_index = match_graph.edge_list[edge_index, 0]
        pos_index = torch.repeat_interleave(num_h_truth)
        h_mask = torch.ones(batch_size, graph.num_node, dtype=torch.bool, device=self.device)
        if self.remove_pos:
            h_mask[pos_index, h_truth_index] = 0
        if self.heterogeneous_evaluation:
            h_mask[node_type.unsqueeze(0) != node_type[pos_h_index].unsqueeze(-1)] = 0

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
                neg_index = self._strict_negative(pos_h_index, pos_t_index, pos_r_index)
            else:
                neg_index = torch.randint(self.num_entity, (batch_size, self.num_negative), device=self.device)
            h_index = pos_h_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
            t_index = pos_t_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
            r_index = pos_r_index.unsqueeze(-1).repeat(1, self.num_negative + 1)
            t_index[:batch_size // 2, 1:] = neg_index[:batch_size // 2]
            h_index[batch_size // 2:, 1:] = neg_index[batch_size // 2:]
            pred = self.model(graph, h_index, t_index, r_index, all_loss=all_loss, metric=metric)
        return pred

    @torch.no_grad()
    def _strict_negative(self, pos_h_index, pos_t_index, pos_r_index):
        batch_size = len(pos_h_index)
        any = -torch.ones_like(pos_h_index)
        graph = getattr(self, "%s_graph" % self.split)
        node_type = graph.node_type
        fact_graph = graph
        
        ####################### 
        # sample negative heads # (pos_h, r, neg_t)
        ####################### 
        pattern = torch.stack([pos_h_index, any, pos_r_index], dim=-1)
        pattern = pattern[:batch_size // 2]
        pos_h_type = node_type[pattern[:, 0]]
        
        # Get positive indices
        edge_index, num_t_truth = fact_graph.match(pattern)
        t_truth_index = fact_graph.edge_list[edge_index, 1]
        pos_index = torch.repeat_interleave(num_t_truth)
        
        # remove undesired node type
        if self.heterogeneous_negative:
            pos_t_type = node_type[pos_t_index[:batch_size // 2]]
            t_mask = pos_t_type.unsqueeze(-1) == node_type.unsqueeze(0)
        else:
            t_mask = torch.ones(len(pattern), self.num_entity, dtype=torch.bool, device=self.device)
        # remove positive
        t_mask[pos_index, t_truth_index] = 0
        
        # variadic sampling of negatives uniformly
        neg_t_candidate = t_mask.nonzero()[:, 1]
        num_t_candidate = t_mask.sum(dim=-1)
        neg_t_index = functional.variadic_sample(neg_t_candidate, num_t_candidate, self.num_negative)


        ####################### 
        # sample negative heads # (neg_h, r-1, pos_t)
        ####################### 
        pattern = torch.stack([any, pos_t_index, pos_r_index], dim=-1)
        pattern = pattern[batch_size // 2:]
        pos_t_type = node_type[pattern[:, 1]]
        
        edge_index, num_h_truth = fact_graph.match(pattern)
        h_truth_index = fact_graph.edge_list[edge_index, 0]
            
        pos_index = torch.repeat_interleave(num_h_truth)
        
        # remove undesired node type
        if self.heterogeneous_negative:
            pos_h_type = node_type[pos_h_index[batch_size // 2:]]
            h_mask = pos_h_type.unsqueeze(-1) == node_type.unsqueeze(0)
        else:
            h_mask = torch.ones(len(pattern), self.num_entity, dtype=torch.bool, device=self.device)
        # remove positive
        h_mask[pos_index, h_truth_index] = 0
        
        # variadic sampling of negatives uniformly
        neg_h_candidate = h_mask.nonzero()[:, 1]
        num_h_candidate = h_mask.sum(dim=-1)
        neg_h_index = functional.variadic_sample(neg_h_candidate, num_h_candidate, self.num_negative)
    
        neg_index = torch.cat([neg_t_index, neg_h_index])
        return neg_index
