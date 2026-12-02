"""Clone-family measurements from actual selected expert IDs, never rerouting."""
import torch

def family_counts(choice, valid, parent_map):
    mapping=torch.as_tensor(parent_map,device=choice.device,dtype=torch.long)
    families=mapping[choice[valid]]
    counts=torch.bincount(families.flatten(),minlength=int(max(parent_map))+1)
    sorted_ids=families.sort(dim=-1).values
    siblings=(sorted_ids[:,1:]==sorted_ids[:,:-1]).any(-1).sum()
    return counts,siblings,valid.sum()
