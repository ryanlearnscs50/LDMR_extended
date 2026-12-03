"""Native joint supervision: restrict classification to annotated columns."""
import torch


def canonical_loss_inputs(logits,targets,indices):
    width=logits.shape[-1]
    if (not isinstance(indices,(list,tuple)) or not indices
            or any(type(i) is not int or not 0<=i<width for i in indices)
            or len(set(indices))!=len(indices)):
        raise ValueError('joint loss requires unique canonical class columns')
    lookup=targets.new_full((width+1,),-1)
    columns=torch.tensor(indices,device=logits.device,dtype=torch.long)
    lookup[columns]=torch.arange(len(indices),device=targets.device)
    lookup[width]=len(indices)  # sigmoid loss background sentinel
    if (targets<0).any() or (targets>width).any() or (lookup[targets]<0).any():
        raise ValueError('joint targets are not annotated by this dataset')
    return logits[:,columns],lookup[targets]
