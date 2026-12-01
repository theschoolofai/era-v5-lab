"""Family routing: distinct-parent sampling, validation and observed load counts."""
import torch

def validate_family_map(parent_map, experts, top_k):
    if (not isinstance(parent_map,list) or len(parent_map)!=experts
            or any(type(v) is not int or v<0 for v in parent_map)
            or len(set(parent_map))<top_k):
        raise ValueError('Family protection needs a valid parent ID per expert and at least top_k families')

def sample_distinct_families(weights,top_k,parent_map,*,generator=None):
    if weights.ndim!=2 or type(top_k) is not int or top_k<1:
        raise ValueError('Expected2D routing weights and positive integer top_k')
    validate_family_map(parent_map,weights.shape[1],top_k)
    if not bool(torch.isfinite(weights).all()) or bool((weights<0).any()):
        raise ValueError('Family sampling weights must be finite and nonnegative')
    mapping=torch.tensor(parent_map,device=weights.device,dtype=torch.long)
    _,groups=torch.unique(mapping,return_inverse=True)
    available=weights.new_zeros((weights.shape[0],len(set(parent_map))))
    available.scatter_add_(1,groups.expand(weights.shape[0],-1),weights)
    if bool(((available>0).sum(-1)<top_k).any()):
        raise ValueError('Too few positive-weight families for routing')
    remaining=weights.detach().clone();chosen=[]
    for _ in range(top_k):
        pick=torch.multinomial(remaining,1,replacement=False,generator=generator)
        chosen.append(pick)
        remaining.masked_fill_(mapping[None,:]==mapping[pick],0)
    return torch.cat(chosen,dim=-1)


def family_counts(choice, valid, parent_map):
    mapping=torch.as_tensor(parent_map,device=choice.device,dtype=torch.long)
    families=mapping[choice[valid]]
    counts=torch.bincount(families.flatten(),minlength=int(max(parent_map))+1)
    sorted_ids=families.sort(dim=-1).values
    siblings=(sorted_ids[:,1:]==sorted_ids[:,:-1]).any(-1).sum()
    return counts,siblings,valid.sum()
