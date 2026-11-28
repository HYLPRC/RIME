import torch
from torchdrug import core

def build_solver(cfg, dataset):
    train, valid, test = dataset.split()
    cfg.task.model.num_relation = int(dataset.num_relation)
    task = core.Configurable.load_config_dict(cfg.task)
    cfg.optimizer.params = task.parameters()
    optimizer = core.Configurable.load_config_dict(cfg.optimizer)
    return core.Engine(task, train, valid, test, optimizer, **cfg.engine)


def get_sparse_rows(sparse_tensor, row_indices):
    indices = sparse_tensor.indices()
    values = sparse_tensor.values()
    size = sparse_tensor.size()

    # Initialize a dense tensor for the rows
    dense_rows = torch.zeros((len(row_indices), size[1]), device=sparse_tensor.device)

    # Loop over each row index
    for i, row_index in enumerate(row_indices):
        # Mask to filter the desired row
        row_mask = indices[0] == row_index
        row_columns = indices[1][row_mask]
        row_values = values[row_mask]

        # Populate the corresponding row in the dense tensor
        dense_rows[i, row_columns] = row_values

    return dense_rows
