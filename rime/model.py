"""RIME path propagation with all three adaptive modules enabled."""
from collections.abc import Sequence

import torch
from torch import autograd, nn
from torch_scatter import scatter_add
from torchdrug import core, layers
from torchdrug.core import Registry as R
from torchdrug.layers import functional

from .layer import GeneralizedRelationalConv


@R.register("model.RIME")
class RIME(nn.Module, core.Configurable):
    """Relation-conditioned hop weighting, relation priors, and residual feature gating."""

    def __init__(self, input_dim, hidden_dims, num_relation, message_func="distmult",
                 aggregate_func="pna", short_cut=True, layer_norm=True, activation="relu",
                 dependent=True, remove_one_hop=True, hop_temperature=1.0,
                 residual_gate_lambda=1.0, num_mlp_layer=2, num_beam=10, path_topk=10):
        super().__init__()
        hidden_dims = list(hidden_dims) if isinstance(hidden_dims, Sequence) else [hidden_dims]
        if not hidden_dims or len(set(hidden_dims)) != 1:
            raise ValueError("RIME requires a nonempty sequence of equal hidden dimensions")
        if num_relation < 1 or hop_temperature <= 0:
            raise ValueError("RIME requires a positive relation count and hop temperature")
        self.num_relation = num_relation
        self.num_layer = len(hidden_dims)
        self.short_cut = short_cut
        self.remove_one_hop = remove_one_hop
        self.residual_gate_lambda = residual_gate_lambda
        self.num_beam = num_beam
        self.path_topk = path_topk
        dims = [input_dim, *hidden_dims]
        self.layers = nn.ModuleList([
            GeneralizedRelationalConv(src, dst, 2 * num_relation, input_dim, message_func,
                                      aggregate_func, layer_norm, activation, dependent)
            for src, dst in zip(dims, dims[1:])
        ])
        self.query = nn.Embedding(2 * num_relation, input_dim)
        width = max(input_dim, hidden_dims[-1])
        feature_dim = hidden_dims[-1] + input_dim
        # M1 computes relation-conditioned hop logits.
        self.hop_gate_mlp = nn.Sequential(nn.Linear(input_dim, width), nn.ReLU(),
                                          nn.Linear(width, self.num_layer))
        # M2 adds a learned prior for each directed relation.
        self.relation_hop_prior = nn.Embedding(2 * num_relation, self.num_layer)
        nn.init.zeros_(self.relation_hop_prior.weight)
        # M3 gates the concatenated path representation and query embedding.
        self.feature_gate_mlp = nn.Sequential(nn.Linear(input_dim, width), nn.ReLU(),
                                              nn.Linear(width, feature_dim), nn.Sigmoid())
        self.register_buffer("hop_temperature", torch.tensor(float(hop_temperature)))
        self.mlp = layers.MLP(feature_dim, [feature_dim] * (num_mlp_layer - 1) + [1])

    @property
    def device(self):
        return self.query.weight.device

    def compute_hop_weight(self, r_index, query):
        logits = self.hop_gate_mlp(query) + self.relation_hop_prior(r_index)
        return torch.softmax(logits / self.hop_temperature.clamp_min(1e-6), dim=-1)

    def bellmanford(self, graph, h_index, r_index, separate_grad=False):
        query = self.query(r_index)
        index = h_index.unsqueeze(-1).expand_as(query)
        boundary = query.new_zeros((int(graph.num_node), *query.shape))
        boundary.scatter_add_(0, index.unsqueeze(0), query.unsqueeze(0))
        with graph.graph():
            graph.query = query
        with graph.node():
            graph.boundary = boundary

        states, step_graphs = [], []
        hidden = boundary
        for layer in self.layers:
            step_graph = graph.clone().requires_grad_() if separate_grad else graph
            output = layer(step_graph, hidden)
            if self.short_cut and output.shape == hidden.shape:
                output = output + hidden
            states.append(output)
            step_graphs.append(step_graph)
            hidden = output

        weights = self.compute_hop_weight(r_index, query)
        fused = (torch.stack(states) * weights.T[:, None, :, None]).sum(0)
        features = torch.cat((fused, query.expand(int(graph.num_node), -1, -1)), dim=-1)
        return {"node_feature": features, "step_graphs": step_graphs, "hop_weight": weights}

    def apply_feature_gate(self, feature, query):
        gate = self.feature_gate_mlp(query).unsqueeze(1)
        return feature * (1 + self.residual_gate_lambda * gate)

    def score_feature(self, feature):
        return self.mlp(feature).squeeze(-1)

    def forward(self, graph, h_index, t_index, r_index, all_loss=None, metric=None):
        if all_loss is not None:
            graph = self.remove_easy_edges(graph, h_index, t_index, r_index)
        graph = graph.undirected(add_inverse=True)
        h_index, t_index, r_index = self.negative_sample_to_tail(h_index, t_index, r_index)
        output = self.bellmanford(graph, h_index[:, 0], r_index[:, 0])
        feature = self.gather_candidate_feature(output["node_feature"], t_index)
        feature = self.apply_feature_gate(feature, self.query(r_index[:, 0]))
        return self.score_feature(feature)

    def remove_easy_edges(self, graph, h_index, t_index, r_index=None):
        if self.remove_one_hop:
            h_index_ext = torch.cat([h_index, t_index], dim=-1)
            t_index_ext = torch.cat([t_index, h_index], dim=-1)
            if r_index is not None:
                any = -torch.ones_like(h_index_ext)
                pattern = torch.stack([h_index_ext, t_index_ext, any], dim=-1)
            else:
                pattern = torch.stack([h_index_ext, t_index_ext], dim=-1)
        else:
            if r_index is not None:
                pattern = torch.stack([h_index, t_index, r_index], dim=-1)
            else:
                pattern = torch.stack([h_index, t_index], dim=-1)
        pattern = pattern.flatten(0, -2)
        edge_index = graph.match(pattern)[0]
        edge_mask = ~functional.as_mask(edge_index, graph.num_edge)
        return graph.edge_mask(edge_mask)

    def negative_sample_to_tail(self, h_index, t_index, r_index):
        # convert p(h | t, r) to p(t' | h', r')
        is_t_neg = (h_index == h_index[:, [0]]).all(dim=-1, keepdim=True)
        new_h_index = torch.where(is_t_neg, h_index, t_index)
        new_t_index = torch.where(is_t_neg, t_index, h_index)
        new_r_index = torch.where(is_t_neg, r_index, r_index + self.num_relation)
        return new_h_index, new_t_index, new_r_index

    def gather_candidate_feature(self, node_feature, index):
        feature = node_feature.transpose(0, 1)
        gather_index = index.unsqueeze(-1).expand(-1, -1, feature.shape[-1])
        return feature.gather(1, gather_index)

    def visualize(self, graph, h_index, t_index, r_index):
        assert h_index.numel() == 1 and h_index.ndim == 1
        graph = graph.undirected(add_inverse=True)

        output = self.bellmanford(graph, h_index, r_index, separate_grad=True)
        feature = output["node_feature"]
        step_graphs = output["step_graphs"]

        index = t_index.unsqueeze(0).unsqueeze(-1).expand(-1, -1, feature.shape[-1])
        feature = feature.gather(0, index).squeeze(0)

        query = self.query(r_index).unsqueeze(0)  # [1, input_dim]
        feature = self.apply_feature_gate(feature.unsqueeze(0), query).squeeze(0)

        score = self.score_feature(feature)

        edge_weights = [graph.edge_weight for graph in step_graphs]
        edge_grads = autograd.grad(score, edge_weights)
        for graph_, edge_grad in zip(step_graphs, edge_grads):
            with graph_.edge():
                graph_.edge_grad = edge_grad

        distances, back_edges = self.beam_search_distance(step_graphs, h_index, t_index, self.num_beam)
        paths, weights = self.topk_average_length(distances, back_edges, t_index, self.path_topk)

        return paths, weights

    @torch.no_grad()
    def beam_search_distance(self, graphs, h_index, t_index, num_beam=10):
        num_node = graphs[0].num_node
        input = torch.full((num_node, num_beam), float("-inf"), device=self.device)
        input[h_index, 0] = 0

        distances = []
        back_edges = []
        for graph in graphs:
            graph = graph.edge_mask(graph.edge_list[:, 0] != t_index)
            node_in, node_out = graph.edge_list.t()[:2]

            message = input[node_in] + graph.edge_grad.unsqueeze(-1)
            msg_source = graph.edge_list.unsqueeze(1).expand(-1, num_beam, -1)

            is_duplicate = torch.isclose(message.unsqueeze(-1), message.unsqueeze(-2)) & \
                           (msg_source.unsqueeze(-2) == msg_source.unsqueeze(-3)).all(dim=-1)
            is_duplicate = is_duplicate.float() - \
                           torch.arange(num_beam, dtype=torch.float, device=self.device) / (num_beam + 1)
            prev_rank = is_duplicate.argmax(dim=-1, keepdim=True)
            msg_source = torch.cat([msg_source, prev_rank], dim=-1)

            node_out, order = node_out.sort()
            node_out_set = torch.unique(node_out)
            message = message[order].flatten()
            msg_source = msg_source[order].flatten(0, -2)
            size = scatter_add(torch.ones_like(node_out), node_out, dim_size=num_node)
            msg2out = torch.repeat_interleave(size[node_out_set] * num_beam)

            is_duplicate = (msg_source[1:] == msg_source[:-1]).all(dim=-1)
            is_duplicate = torch.cat([torch.zeros(1, dtype=torch.bool, device=self.device), is_duplicate])
            message = message[~is_duplicate]
            msg_source = msg_source[~is_duplicate]
            msg2out = msg2out[~is_duplicate]
            size = scatter_add(torch.ones_like(msg2out), msg2out, dim_size=len(node_out_set))

            if not torch.isinf(message).all():
                distance, rel_index = functional.variadic_topk(message, size, k=num_beam)
                abs_index = rel_index + (size.cumsum(0) - size).unsqueeze(-1)
                back_edge = msg_source[abs_index]
                distance = distance.view(len(node_out_set), num_beam)
                back_edge = back_edge.view(len(node_out_set), num_beam, 4)
                distance = scatter_add(distance, node_out_set, dim=0, dim_size=num_node)
                back_edge = scatter_add(back_edge, node_out_set, dim=0, dim_size=num_node)
            else:
                distance = torch.full((num_node, num_beam), float("-inf"), device=self.device)
                back_edge = torch.zeros(num_node, num_beam, 4, dtype=torch.long, device=self.device)

            distances.append(distance)
            back_edges.append(back_edge)
            input = distance

        return distances, back_edges

    def topk_average_length(self, distances, back_edges, t_index, k=10):
        paths = []
        average_lengths = []

        for i in range(len(distances)):
            distance, order = distances[i][t_index].flatten(0, -1).sort(descending=True)
            back_edge = back_edges[i][t_index].flatten(0, -2)[order]
            for d, (h, t, r, prev_rank) in zip(distance[:k].tolist(), back_edge[:k].tolist()):
                if d == float("-inf"):
                    break
                path = [(h, t, r)]
                for j in range(i - 1, -1, -1):
                    h, t, r, prev_rank = back_edges[j][h, prev_rank].tolist()
                    path.append((h, t, r))
                paths.append(path[::-1])
                average_lengths.append(d / len(path))

        if paths:
            average_lengths, paths = zip(*sorted(zip(average_lengths, paths), reverse=True)[:k])

        return paths, average_lengths
