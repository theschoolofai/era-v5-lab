"""Budget freezing preserves packed stream state and accounts for changed tokens/update."""
import copy,torch,pytest
from week2.growth_mixture_budget import plan_mixture_budget
class Stream:
    def __init__(self):self.position=0
    def state_dict(self):return {'position':self.position,'manifest':'fixed','skip':[]}
    def load_state_dict(self,state):self.position=state['position']
    def next(self,device):
        self.position+=1
        x=torch.arange(8).reshape(1,8);y=x.clone();y[0,-1]=9
        return x,y,torch.ones_like(x),torch.ones_like(x,dtype=torch.int32),x.int()
def test_freeze_packed_target_budget_and_restore_initial_position():
    s=Stream();budget,initial=plan_mixture_budget(s,30,10,eos_id=9)
    assert budget['steps']==4 and budget['loss_targets']==32 and budget['eos_targets']==4
    assert budget['protection_updates']==2 and budget['fill_fraction']==1
    assert s.position==0 and initial==s.state_dict()
    again,_=plan_mixture_budget(s,30,10,eos_id=9)
    for key in ['prefix_sha256','final_sampler_sha256','initial_sampler_sha256']:assert again[key]==budget[key]
def test_failed_budget_restores_state_and_requires_post_window_exposure():
    s=Stream()
    with pytest.raises(ValueError):plan_mixture_budget(s,30,10,eos_id=9,max_steps=1)
    assert s.position==0
    with pytest.raises(ValueError):plan_mixture_budget(s,8,7,eos_id=9)
    assert s.position==0


def test_missing_loader_wiring_has_an_explicit_dependency_error():
    import sys
    from unittest.mock import patch
    from week2.growth_mixture_budget import mixture_stream
    with patch.dict(sys.modules, {"week2.mixture_source": None}), pytest.raises(RuntimeError, match="PR #1006"):
        mixture_stream("unused.json", 2, 2048)


def test_packed_preparation_requires_leak_report(tmp_path):
    from week2.growth_mixture_budget import checked_mixture_stream
    with pytest.raises(ValueError, match="leak-check"):
        checked_mixture_stream("unused", 1, 8, None)
    with pytest.raises(ValueError, match="leak-check"):
        checked_mixture_stream("unused", 1, 8, tmp_path / "missing.json")

def test_packed_preparation_uses_public_coverage_checker(tmp_path, monkeypatch):
    import json
    import week2.growth_mixture_budget as budget
    import week2.mixture_source as source
    class Packed:
        def shards(self):return {"a": "sha"}
        def shard_manifest(self):return "manifest"
        def dictionary_sha256(self):return "dictionary"
    stream=Packed(); report=tmp_path / "leak.json"; report.write_text(json.dumps({"sample": True})); heldout=tmp_path/'heldout.jsonl';heldout.write_text('heldout')
    monkeypatch.setattr(budget, "mixture_stream", lambda *a: stream)
    calls=[]
    def check(*args, **kwargs):calls.append((args,kwargs));return []
    monkeypatch.setattr(source, "check_leak_summary", check)
    assert budget.checked_mixture_stream("unused", 1, 8, report, heldout) is stream
    import hashlib
    assert calls==[(({"sample": True}, {"a": "sha"}, "manifest"), {"heldout_sha256": hashlib.sha256(heldout.read_bytes()).hexdigest(), "dictionary_sha256": "dictionary"})]
    monkeypatch.setattr(source, "check_leak_summary", lambda *a, **kw: ["missing shard coverage"])
    with pytest.raises(ValueError, match="missing shard coverage"):
        budget.checked_mixture_stream("unused", 1, 8, report, heldout)


def test_growth_preparation_binds_report_to_scored_heldout(tmp_path, monkeypatch):
    import hashlib,json
    import week2.growth_mixture_budget as budget
    class Packed:
        def shards(self):return {'a':'sha'}
        def shard_manifest(self):return 'manifest'
        def dictionary_sha256(self):return 'dictionary'
    monkeypatch.setattr(budget,'mixture_stream',lambda *a:Packed())
    report=tmp_path/'leak.json';heldout=tmp_path/'heldout.jsonl';heldout.write_text('heldout')
    summary={'passed':True,'settings':{'dictionary_sha256':'dictionary'},'leaks':{'pairs':0},'sets':{'train':{'shard_list_sha256':'manifest'},'validation':{'shards':1}}}
    report.write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='held-out file'):budget.checked_mixture_stream('unused',1,8,report,heldout)
    summary['heldout_sets']=[{'sha256':hashlib.sha256(heldout.read_bytes()).hexdigest()}];report.write_text(json.dumps(summary))
    assert isinstance(budget.checked_mixture_stream('unused',1,8,report,heldout),Packed)
    heldout.write_text('changed')
    with pytest.raises(ValueError,match='held-out file'):budget.checked_mixture_stream('unused',1,8,report,heldout)


def test_growth_preparation_refuses_distributed_environment(monkeypatch):
    from week2.growth_mixture_budget import mixture_stream
    monkeypatch.setenv('RANK','0');monkeypatch.setenv('WORLD_SIZE','2')
    with pytest.raises(ValueError,match='single process'):mixture_stream('unused',2,8)
