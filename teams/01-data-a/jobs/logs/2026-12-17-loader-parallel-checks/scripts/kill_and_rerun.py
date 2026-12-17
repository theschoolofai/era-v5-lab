"""What a rerun checks again after the ranks were killed (SIGKILL) during the shard checks. Two real processes, 2 threads each,
12 synthetic shards, every check slowed to 0.4 s.

  python kill_and_rerun.py <checkout of #2280> <empty work folder>
"""
import sys, os, signal, time, subprocess
from pathlib import Path
src,w=sys.argv[1],Path(sys.argv[2])
sys.path[:0]=[src+"/teams/06-performance",src+"/teams/06-performance/correctness"]
import test_mixture_loader as t, test_mixture_verify_threads as v
c=t.Corpus(w/"shards")
def go(cache,tag,kill_after=None,ranks=2):
    log=w/f"log-{tag}"; log.touch(); g=w/f"go-{tag}"
    ps=[subprocess.Popen([sys.executable,"-W","ignore","-c",v.RANK.replace("sleep(0.1)","sleep(0.4)"),str(c.root),str(cache or ""),str(log),str(w/f"r-{tag}-{r}"),str(g),"2"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True) for r in range(ranks)]
    while not all((w/f"r-{tag}-{r}").exists() for r in range(ranks)): time.sleep(.01)
    g.touch()
    if kill_after:
        while len(log.read_text().split())<kill_after: time.sleep(.005)
        for p in ps: p.send_signal(signal.SIGKILL)
    out=[p.communicate()[0].strip() for p in ps]
    return len(log.read_text().split()),[p.returncode for p in ps],out
for name,cache in(("with the cache folder",w/"cache"),("without a cache",None)):
    tag="c" if cache else "n"
    a=go(cache,tag+"1",kill_after=7 if cache else 14); marks=len(list((cache/"verified").iterdir())) if cache else 0
    b=go(cache,tag+"2")
    print(f"{name}: run 1 killed after starting {a[0]} checks, {marks} of 12 marked done; run 2 checked {b[0]} shards, exit {b[1]}, result ok {len(set(b[2]))==1 and bool(b[2][0])}")
