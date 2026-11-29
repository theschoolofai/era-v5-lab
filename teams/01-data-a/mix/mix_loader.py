"""Apply a mix file (mix-v1, D4) at read time: global row i -> (pack, window, shard, offset), and a loader with G7's
loader contract (teams/07-infrastructure/ckpt/loader_contract.py). The shards are only read.

  from mix_loader import MixLoader
  loader = MixLoader("mix.json", ["<shard dir>"], rank, world, batch_rows=512)
  x = loader.next()     # torch int64 (batch_rows // world, seq_len + 1): inputs x[:, :-1], targets x[:, 1:]

  python -I teams/01-data-a/mix/mix_loader.py --mix mix.json --rows 0 8        which windows rows 0..7 are
  python -I teams/01-data-a/mix/mix_loader.py --mix mix.json --summary 100000 --batch-rows 512
                                                     planned against realized, over the first 100,000 rows

Every row is a pure function of its global number i and the mix file, of nothing a rank keeps, so any rank at any world
size computes the same rows (mix_design.md, "The sampler"):
  1. lane    The run's rows are shared out between the lanes in "due order": lane l's k-th row is due at
             (k + 1/2) / rows_l of the way through the run, and the rows are taken in the order they are due (on a
             clock of one tick per row; ties go in LANES order). Each lane gets exactly train.lane_rows[l] rows, spread
             evenly: any n consecutive rows (a batch) hold n x share of each lane to within about 2 rows.
             With train.exact_lane (default indic): first that lane against all the others together, in due order, so
             any n consecutive rows hold floor or ceil of n x its share (8% of a 512-row batch: 40 or 41 rows; tested
             for every batch of 16 to 1,000 rows); then the other lanes share the rest of the rows in due order.
  2. pack    The same, inside the lane: its rows are shared out between its packs (train.resolved) in due order.
  3. window  The pack's k-th row is in epoch e = k // windows_p and reads window perm_e(k % windows_p), perm_e a keyed
             permutation of 0 .. windows_p - 1 (seed, pack_id, e): every window once per epoch, in another order each
             epoch. So each window is read floor(epochs) or ceil(epochs) times over the whole mix.
  4. tokens  Window w is the seq_len + 1 tokens at w x seq_len in one train shard of the pack (its shards in mix order,
             windows counted across them; a shard's tail short of a window is not read).
Global batch g is rows g x batch_rows ... + batch_rows - 1 and rank r reads its slice of them. The state is one global
row offset, the skip list (row ranges never read) and "manifest" = the sha256 of the mix file, so a resume on another
mix (other shards, weights, seed or seq_len) is refused.

Checked when the loader starts (refused: make_mix.Refused): the mix file keeps its rules (make_mix.check_mix); every
shard it lists has a manifest in the folders with the same split, pack, lane, token_count and payload_sha256, and the
mix's tokenizer; every train .bin has G6's header (magic, version, token count) and size 1,024 + 4 x token_count; with
verify="full", also its sha256. Needs numpy; next() needs torch.
"""
import sys
sys.dont_write_bytecode = True

import argparse, hashlib, heapq, json
from bisect import bisect_right
from collections import Counter, namedtuple
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_mix  # noqa: E402  (puts shards/ on the path)
from make_mix import Refused  # noqa: E402
from pack_table import LANES  # noqa: E402
from verify_shards import HEADER_BYTES, MAGIC, VERSION, sha256  # noqa: E402

Row = namedtuple("Row", "lane pack_id epoch window shard_id offset")


# --- 1 and 2: due order -------------------------------------------------------------------------------------------------

def _due(c, total, k):
    """The clock tick (0 .. total - 1) at which row k of an item with c rows is due: floor((k + 1/2) x total / c)."""
    return ((2 * k + 1) * total) // (2 * c)


def _due_before(c, total, t):
    """How many of an item's c rows are due before tick t: the k with (k + 1/2) x total / c < t."""
    return max(0, min(c, -((total - 2 * t * c) // (2 * total)))) if c else 0


def due_order(counts, start, n):
    """Rows start .. start + n - 1 of the due order of items with these row counts, as (item, k): the k-th row of that
    item. One binary search for the tick of row start, then the rows in the order they fall due."""
    total = sum(counts)
    if not 0 <= start <= total:
        raise IndexError(f"row {start} of {total}")
    lo, hi = 0, total  # the last tick t with fewer than start + 1 rows due before it
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(_due_before(c, total, mid) for c in counts) <= start:
            lo = mid
        else:
            hi = mid - 1
    k = [_due_before(c, total, lo) for c in counts]
    skip = start - sum(k)  # rows due at tick lo that come before row start (earlier items)
    heap = [(_due(c, total, kq), q) for q, (c, kq) in enumerate(zip(counts, k)) if kq < c]
    heapq.heapify(heap)
    out = []
    while heap and len(out) < n:
        _, q = heapq.heappop(heap)
        if skip:
            skip -= 1
        else:
            out.append((q, k[q]))
        k[q] += 1
        if k[q] < counts[q]:
            heapq.heappush(heap, (_due(counts[q], total, k[q]), q))
    return out


# --- 3: a keyed permutation of 0 .. n - 1 ---------------------------------------------------------------------------------

def perm_key(seed, pack_id, epoch):
    return hashlib.blake2b(f"mix-v1/{seed}/{pack_id}/{epoch}".encode(), digest_size=32).digest()


def permute(i, n, key):
    """Where i goes in a keyed permutation of 0 .. n - 1: a 4-round Feistel network (blake2b rounds) on the smallest
    even number of bits that holds n, walked again while the result is n or more (cycle walking), so it is a bijection
    on 0 .. n - 1 and nothing is stored."""
    if not 0 <= i < n:
        raise IndexError(f"{i} of {n}")
    if n == 1:
        return 0
    half = ((n - 1).bit_length() + 1) // 2
    mask = (1 << half) - 1
    x = i
    while True:
        left, right = x >> half, x & mask
        for rnd in range(4):
            f = int.from_bytes(hashlib.blake2b(bytes([rnd]) + right.to_bytes(8, "little"), key=key,
                                               digest_size=8).digest(), "little")
            left, right = right, left ^ (f & mask)
        x = (left << half) | right
        if x < n:
            return x


# --- the plan: rows of a mix, no file read --------------------------------------------------------------------------------

class Plan:
    """Rows of a checked mix (a dict): rows(start, n) -> [Row]."""

    def __init__(self, mix):
        make_mix.check_mix(mix)
        self.seq_len, self.seed, self.rows_total = mix["seq_len"], mix["seed"], mix["train"]["rows"]
        train = [e for e in mix["shards"] if e["split"] == "train"]
        self.lanes = []  # [(lane, [pack, ...])], lanes in LANES order with at least one pack
        for lane in LANES:
            packs = [dict(p, shard_ids=[e["shard_id"] for e in train if e["pack_id"] == p["pack_id"]])
                     for p in mix["train"]["resolved"] if p["lane"] == lane]
            for p in packs:
                p["starts"] = np.cumsum([0] + [e["windows"] for e in train if e["pack_id"] == p["pack_id"]]).tolist()
            if packs:
                self.lanes.append((lane, packs))
        self.lane_counts = [sum(p["rows"] for p in packs) for _, packs in self.lanes]
        names = [lane for lane, _ in self.lanes]
        exact = mix["train"].get("exact_lane")
        self.exact = names.index(exact) if exact in names else None

    def lane_rows(self, start, n):
        """(lane index, k) of rows start .. start + n - 1: the k-th row of that lane. With an exact lane: first that
        lane against all the others together, then the others among themselves, each in due order."""
        if self.exact is None:
            return due_order(self.lane_counts, start, n)
        rest = [i for i in range(len(self.lanes)) if i != self.exact]
        top = due_order([self.lane_counts[self.exact], sum(self.lane_counts[i] for i in rest)], start, n)
        others = [j for q, j in top if q == 1]
        inside = iter(due_order([self.lane_counts[i] for i in rest], others[0], len(others)) if others else [])
        out = []
        for q, j in top:
            if q == 0:
                out.append((self.exact, j))
            else:
                i, k = next(inside)
                out.append((rest[i], k))
        return out

    def rows(self, start, n):
        if start < 0 or n < 0 or start + n > self.rows_total:
            raise IndexError(f"rows {start} .. {start + n - 1}: the mix has {self.rows_total} rows")
        by_lane = self.lane_rows(start, n)
        inside = {}
        for li in sorted({li for li, _ in by_lane}):
            mine = [j for l2, j in by_lane if l2 == li]  # consecutive: j0, j0 + 1, ...
            packs = self.lanes[li][1]
            inside[li] = iter(due_order([p["rows"] for p in packs], mine[0], len(mine)))
        out = []
        for li, _ in by_lane:
            pi, k = next(inside[li])
            lane, p = self.lanes[li][0], self.lanes[li][1][pi]
            epoch, r = divmod(k, p["windows"])
            w = permute(r, p["windows"], perm_key(self.seed, p["pack_id"], epoch))
            s = bisect_right(p["starts"], w) - 1
            out.append(Row(lane, p["pack_id"], epoch, w, p["shard_ids"][s], (w - p["starts"][s]) * self.seq_len))
        return out


# --- the loader ----------------------------------------------------------------------------------------------------------

class MixLoader:
    """G7's loader contract over a mix file and the folders that hold its shards."""

    def __init__(self, mix_path, folders, rank=0, world=1, batch_rows=512, verify="manifest"):
        assert 0 <= rank < world and batch_rows % world == 0, f"batch_rows {batch_rows} over world {world}"
        if verify not in ("manifest", "full"):
            raise ValueError("verify is 'manifest' or 'full'")
        data = Path(mix_path).read_bytes()
        self.manifest = hashlib.sha256(data).hexdigest()
        self.mix = json.loads(data)
        self.plan = Plan(self.mix)
        self.rank, self.world, self.batch_rows, self.per_rank = rank, world, batch_rows, batch_rows // world
        self.seq_len = self.mix["seq_len"]
        self.offset, self.skip, self._peek, self._maps = 0, [], None, {}
        self.payloads = self._check_shards(make_mix.read_shards(folders), verify)

    def _check_shards(self, on_disk, verify):
        """{shard_id: .bin path} of the train shards, once every listed shard is its manifest's."""
        payloads = {}
        for e in self.mix["shards"]:
            sid = e["shard_id"]
            if sid not in on_disk:
                raise Refused(f"{sid}: listed in the mix, no manifest in the folders")
            folder, m = on_disk[sid]
            got = (m["split"], m["pack_id"], m["capability_lane"], m["token_count"], m["payload_sha256"])
            if got != (e["split"], e["pack_id"], e["lane"], e["tokens"], e["payload_sha256"]):
                raise Refused(f"{sid}: its manifest is not the shard the mix lists (split, pack, lane, tokens, payload)")
            if m["tokenizer_sha256"] != self.mix["tokenizer_sha256"]:
                raise Refused(f"{sid}: tokenizer {m['tokenizer_sha256'][:16]}..., not the mix's")
            if e["split"] != "train":
                continue
            path, size = folder / Path(m["payload_uri"]).name, HEADER_BYTES + 4 * e["tokens"]
            if not path.is_file() or path.stat().st_size != size or m["payload_bytes"] != size:
                raise Refused(f"{sid}: {path} is missing or not 1,024 + 4 x token_count bytes")
            head = np.fromfile(path, dtype="<i4", count=3)
            if head.tolist() != [MAGIC, VERSION, e["tokens"]]:
                raise Refused(f"{sid}: .bin header {head.tolist()}, expected [{MAGIC}, {VERSION}, {e['tokens']}]")
            if verify == "full" and sha256(path) != e["payload_sha256"]:
                raise Refused(f"{sid}: the .bin's sha256 is not its manifest's payload_sha256")
            payloads[sid] = path
        return payloads

    def _tokens(self, sid):
        if sid not in self._maps:
            n = (self.payloads[sid].stat().st_size - HEADER_BYTES) // 4
            self._maps[sid] = np.memmap(self.payloads[sid], dtype="<u4", mode="r", offset=HEADER_BYTES, shape=(n,))
        return self._maps[sid]

    def rows(self, start, n):
        """The Rows of global rows start .. start + n - 1 (no tokens read)."""
        return self.plan.rows(start, n)

    def read(self, rows):
        """The windows of these rows, as a uint32 array (len(rows), seq_len + 1)."""
        return np.stack([self._tokens(r.shard_id)[r.offset:r.offset + self.seq_len + 1] for r in rows])

    def _batch(self, offset):
        if offset + self.batch_rows > self.plan.rows_total:
            raise StopIteration(f"the mix has {self.plan.rows_total} rows; no full batch at row {offset}")
        mine = self.rows(offset + self.rank * self.per_rank, self.per_rank)
        return self.read(mine).astype(np.int64)

    def _host(self):
        if self._peek is None or self._peek[0] != self.offset:
            self._peek = (self.offset, self._batch(self.offset))
        return self._peek[1]

    # the contract
    def state_dict(self):
        return {"offset": self.offset, "skip": [list(r) for r in self.skip], "manifest": self.manifest}

    def load_state_dict(self, d):
        if d.get("manifest") != self.manifest:
            raise ValueError(f"loader state of another mix ({str(d.get('manifest'))[:16]}...), "
                             f"not this one ({self.manifest[:16]}...)")
        self.offset, self.skip, self._peek = int(d["offset"]), [list(r) for r in d.get("skip", [])], None

    def next_batch_id(self):
        return {"position": self.offset, "sha256": hashlib.sha256(self._host().tobytes()).hexdigest()}

    def next(self):
        import torch
        x = self._host()
        self.offset += self.batch_rows
        return torch.from_numpy(x)

    def add_skip(self, n):
        """Skip the next n global batches (a rollback): their rows are recorded in the skip list and never read."""
        end = self.offset + n * self.batch_rows
        self.skip.append([self.offset, end])
        self.offset, self._peek = end, None

    def __iter__(self):
        return self

    def __next__(self):
        return self.next()

    def validation_shards(self):
        """The validation shard ids of the mix (read in full by evaluation, never by next())."""
        return [e["shard_id"] for e in self.mix["shards"] if e["split"] == "validation"]


def summary(mix, n, batch_rows):
    """Planned against realized over the first n rows (no tokens read): per lane its share and the largest distance of
    a batch's rows from batch_rows x share; per pack its rows and the most reads of one window."""
    plan, t = Plan(mix), mix["train"]
    n = min(n, plan.rows_total)
    rows = plan.rows(0, n)
    lanes, packs, reads, worst = Counter(), Counter(), Counter(), Counter()
    share = {lane: c / plan.rows_total for (lane, _), c in zip(plan.lanes, plan.lane_counts)}
    span = {lane: [batch_rows, 0] for lane in share}  # fewest and most rows of the lane in one batch
    for b in range(0, n - batch_rows + 1, batch_rows):
        got = Counter(r.lane for r in rows[b:b + batch_rows])
        for lane in share:
            worst[lane] = max(worst[lane], abs(got[lane] - batch_rows * share[lane]))
            span[lane] = [min(span[lane][0], got[lane]), max(span[lane][1], got[lane])]
    for r in rows:
        lanes[r.lane] += 1
        packs[r.pack_id] += 1
        reads[(r.pack_id, r.window)] += 1
    most = Counter()
    for (pid, _), c in reads.items():
        most[pid] = max(most[pid], c)
    return {"mix_id": mix["mix_id"], "rows": n, "of": plan.rows_total, "batch_rows": batch_rows,
            "exact_lane": t.get("exact_lane"),
            "lanes": {lane: {"planned": round(share[lane], 6), "realized": round(lanes[lane] / n, 6),
                             "most_off_in_a_batch": round(worst[lane], 3), "rows_in_a_batch": span[lane]}
                      for lane in share},
            "packs": {p["pack_id"]: {"planned_rows": p["rows"], "rows": packs[p["pack_id"]], "windows": p["windows"],
                                     "most_reads_of_a_window": most[p["pack_id"]], "epochs_planned": p["epochs"]}
                      for p in t["resolved"]}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", type=Path, required=True, help="the mix file")
    ap.add_argument("--rows", type=int, nargs=2, metavar=("START", "N"), help="print rows START .. START + N - 1")
    ap.add_argument("--summary", type=int, metavar="N", help="planned against realized over the first N rows")
    ap.add_argument("--batch-rows", type=int, default=512, help="global batch, in rows, for --summary (default 512)")
    a = ap.parse_args(argv)
    try:
        mix = json.loads(a.mix.read_text(encoding="utf-8"))
        if a.rows:
            for i, r in enumerate(Plan(mix).rows(*a.rows), a.rows[0]):
                print(json.dumps({"row": i, **r._asdict()}))
        if a.summary:
            print(json.dumps(summary(mix, a.summary, a.batch_rows), indent=1))
    except (Refused, ValueError, IndexError) as e:
        print(f"mix_loader: refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
