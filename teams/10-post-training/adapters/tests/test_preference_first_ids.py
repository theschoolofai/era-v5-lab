"""#2055: a repeated id of a preference pair trains as its first id. `to_first_ids` writes every id of a record (prompt, actions, suffix) as its first
id with the table Team 5 reads from duplicate_rows.tsv; a pair that is the same afterwards is left out; a stop id that is itself repeated stops the run.
The probe behind it: with Team 5's head (a repeated id has no logit), a repeated id in a chosen action gives log-probability -inf and an infinite loss."""
import copy
import pathlib
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import preference_record as pr  # noqa: E402

STOP, NL, EOT = 130816, 131075, 130822
V = 131_500
PROV = {"source": "helpsteer3", "revision": "r0", "config": "default", "split": "train", "language": "en", "transformation": "adapter-v1"}
FIRST = np.arange(V, dtype=np.int64)
FIRST[[131_200, 131_201, 131_300, 131_301]] = [40, 41, 42, 43]       # repeated rows (all at 131,072 and above, as in the final dictionary)


def rec(prompt=(11, 12, 131_200), chosen=(7, 131_201, 8), rejected=(9, 131_300), cs=(NL, 131_301), rs=(EOT,), pair="p0"):
    return pr.build_pair(pair, list(prompt), list(chosen) + [STOP] + list(cs), list(rejected) + [STOP] + list(rs), stop_id=STOP, provenance=PROV)


def test_every_id_of_the_record_is_written_as_its_first_id_and_nothing_else_changes():
    r = rec()
    before = copy.deepcopy(r)
    got = pr.to_first_ids(r, FIRST)
    assert got["prompt"] == [11, 12, 40]
    assert got["chosen_actions"] == [7, 41, 8, STOP] and got["chosen_suffix"] == [NL, 43]
    assert got["rejected_actions"] == [9, 42, STOP] and got["rejected_suffix"] == [EOT]
    for key in ("schema", "pair_id", "stop_id", "chosen_mask", "rejected_mask", "provenance"):
        assert got[key] == r[key], key
    assert r == before, "the argument was changed"
    pr.validate(got)
    assert got["chosen_mask"] == [1] * 4 + [0] * 2 and got["rejected_mask"] == [1] * 3 + [0]


def test_no_scored_id_of_the_mapped_record_is_a_repeated_id():
    got = pr.to_first_ids(rec(), FIRST)
    repeated = FIRST != np.arange(V)
    for which in ("chosen", "rejected"):
        assert not repeated[pr.scored_ids(got, which)].any()
    assert repeated[pr.scored_ids(rec(), "chosen")].any()       # and the record did have one


def test_it_is_idempotent_and_a_table_without_repeats_changes_nothing():
    once = pr.to_first_ids(rec(), FIRST)
    assert pr.to_first_ids(once, FIRST) == once
    assert pr.to_first_ids(rec(), None) == rec()
    assert pr.to_first_ids(rec(), np.arange(V)) == rec()
    assert pr.to_first_ids(rec(), None) is not rec()


def test_the_new_record_shares_no_list_with_the_old_one():
    r = rec()
    got = pr.to_first_ids(r, None)
    for key in ("prompt", "chosen_actions", "chosen_suffix", "chosen_mask", "rejected_actions", "rejected_suffix", "rejected_mask", "provenance"):
        assert got[key] == r[key] and got[key] is not r[key], key
    got2 = pr.to_first_ids(r, FIRST)
    assert got2["chosen_mask"] is not r["chosen_mask"] and got2["provenance"] is not r["provenance"]


def test_ids_come_out_as_plain_ints_and_the_record_still_writes_and_reads(tmp_path):
    got = pr.to_first_ids(rec(), FIRST)
    assert all(type(i) is int for key in ("prompt", "chosen_actions", "chosen_suffix", "rejected_actions", "rejected_suffix") for i in got[key])
    sha = pr.write_records(tmp_path / "p.jsonl", [got])
    assert pr.read_records(tmp_path / "p.jsonl", expect_sha256=sha) == [got]


@pytest.mark.parametrize("where,bad", [("prompt", V), ("prompt", -1), ("chosen_actions", V + 5), ("rejected_suffix", V)])
def test_an_id_outside_the_table_stops_the_run_and_names_the_pair(where, bad):
    r = rec()
    r[where] = [bad] + r[where][1:]
    with pytest.raises(pr.PreferenceRecordError, match=r"pair 'p0'.*outside the table of 131500 ids"):
        pr.to_first_ids(r, FIRST)


def test_a_stop_id_that_is_itself_repeated_stops_the_run():
    table = FIRST.copy()
    table[STOP] = 5
    with pytest.raises(pr.PreferenceRecordError, match=r"stop id 130816 repeats the bytes of id 5"):
        pr.to_first_ids(rec(), table)
    with pytest.raises(pr.PreferenceRecordError, match=r"stop id 130816 is outside the table of 100 ids"):
        pr.to_first_ids(rec(prompt=(11, 12), chosen=(7, 8), rejected=(9,), cs=(), rs=()), np.arange(100))


@pytest.mark.parametrize("where", ["chosen_actions", "chosen_suffix"])
def test_an_id_that_repeats_the_stop_ids_bytes_would_become_a_second_stop_id_and_stops_the_run(where):
    table = FIRST.copy()
    table[131_400] = STOP                                     # a row with the stop id's bytes: the stop id is its first id
    r = rec()
    r[where] = r[where][:1] + [131_400] + r[where][1:] if where == "chosen_suffix" else [7, 131_400, STOP]
    r["chosen_mask"] = [1] * len(r["chosen_actions"]) + [0] * len(r["chosen_suffix"])
    pr.validate(r)                                            # a valid record until the mapping
    with pytest.raises(pr.PreferenceRecordError, match=r"pair 'p0': once repeated ids are written as their first ids, chosen: ") as info:
        pr.to_first_ids(r, table)
    assert not isinstance(info.value, pr.PairsCollapse)


def test_a_pair_that_is_the_same_after_the_mapping_is_a_collapse_and_not_a_hard_error():
    r = rec(chosen=(7, 131_201), rejected=(7, 41))                      # the actions differ only in two ids with the same bytes
    with pytest.raises(pr.PairsCollapse, match=r"pair 'p0'.*the same once repeated ids"):
        pr.to_first_ids(r, FIRST)
    assert issubclass(pr.PairsCollapse, pr.PreferenceRecordError)


def test_many_keeps_order_lists_the_collapsed_pairs_and_counts_every_record():
    records = [rec(pair="a"), rec(chosen=(7, 131_201), rejected=(7, 41), pair="b"), rec(prompt=(11,), pair="c")]
    kept, left_out = pr.to_first_ids_many(records, FIRST)
    assert [k["pair_id"] for k in kept] == ["a", "c"]
    assert [x["pair_id"] for x in left_out] == ["b"] and "the same once repeated ids" in left_out[0]["reason"]
    assert len(kept) + len(left_out) == len(records)
    assert kept[1]["prompt"] == [11]


def test_many_stops_on_a_refusal_that_is_not_a_collapse():
    bad = rec(pair="x")
    bad["prompt"] = [V]
    with pytest.raises(pr.PreferenceRecordError, match="outside the table"):
        pr.to_first_ids_many([rec(), bad], FIRST)
    assert pr.to_first_ids_many([], FIRST) == ([], [])


def test_a_record_that_is_not_valid_is_refused_before_anything_is_mapped():
    r = rec()
    r["chosen_mask"] = [1, 1]
    with pytest.raises(pr.PreferenceRecordError, match="mask"):
        pr.to_first_ids(r, FIRST)
    with pytest.raises(pr.PreferenceRecordError, match="JSON object"):
        pr.to_first_ids("not a record", FIRST)


def test_random_records_map_to_the_hand_written_rule():
    rng = random.Random(7)
    for n in range(300):
        pool = [rng.randrange(V) for _ in range(30)] + [131_200, 131_201, 131_300, 131_301]
        ch = [rng.choice(pool) for _ in range(rng.randrange(1, 5))]
        rj = [rng.choice(pool) for _ in range(rng.randrange(1, 5))]
        pool_ok = [i for i in pool if i != STOP]
        ch, rj = [i for i in ch if i != STOP] or [7], [i for i in rj if i != STOP] or [9]
        prompt = [i for i in rng.sample(pool_ok, 3)]
        try:
            r = pr.build_pair(f"p{n}", prompt, ch + [STOP], rj + [STOP], stop_id=STOP, provenance=PROV)
        except pr.PreferenceRecordError:
            continue
        try:
            got = pr.to_first_ids(r, FIRST)
        except pr.PairsCollapse:
            assert [int(FIRST[i]) for i in r["chosen_actions"]] == [int(FIRST[i]) for i in r["rejected_actions"]]
            continue
        for key in ("prompt", "chosen_actions", "chosen_suffix", "rejected_actions", "rejected_suffix"):
            assert got[key] == [int(FIRST[i]) for i in r[key]], key
