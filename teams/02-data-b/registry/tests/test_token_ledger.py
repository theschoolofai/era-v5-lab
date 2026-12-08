import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import json
import token_ledger as tl
H = pathlib.Path(__file__).resolve().parents[1]


def shard(folder, sid, pack, lang, tokens, docs, split="train"):
    (folder / f"{sid}.json").write_text(json.dumps({"shard_id": sid, "pack_id": pack, "language": lang, "split": split,
                                                    "token_count": tokens, "doc_count": docs}), encoding="utf-8")


def test_ledger_counts_and_repeat_exposure(tmp_path, capsys):
    store = tmp_path / "s"
    (store / "sub").mkdir(parents=True)
    shard(store, "a-1", "en-fineweb-edu", "en", 1000, 10)
    shard(store / "sub", "a-2", "en-fineweb-edu", "en", 500, 5)
    shard(store, "b-1", "math-finemath", "en", 250, 2)
    shard(store, "c-1", "ind-xx", "hi", 100, 1)
    (store / "other.json").write_text('{"x": 1}', encoding="utf-8")        # not a shard manifest
    (store / "a-1-copy.json").write_text((store / "a-1.json").read_text(), encoding="utf-8")   # same shard_id: once
    cons = tmp_path / "c.csv"
    cons.write_text("pack,tokens\nen-fineweb-edu,3000\n", encoding="utf-8")
    out = tmp_path / "l.json"
    assert tl.main(["--store", str(store), "--ledger", str(H / "TEN_T_LEDGER.md"), "--registry", str(H / "source_registry_v1.csv"),
                    "--consumed-csv", str(cons), "--json-out", str(out)]) == 0
    led = json.loads(out.read_text())
    assert led["total_tokens"] == 1850 and led["total_documents"] == 18
    assert led["languages"] == {"en": 1750, "hi": 100}
    rows = {r["pack"]: r for r in led["packs"]}
    assert rows["en-fineweb-edu"]["tokens"] == 1500 and rows["en-fineweb-edu"]["repeat_exposure"] == 2.0
    assert rows["en-fineweb-edu"]["stage"] == "stage unknown" or rows["en-fineweb-edu"]["stage_ceiling"]
    assert rows["ind-xx"]["stage"] == "stage unknown"
    assert abs(led["fraction_of_10T"] - 1850 / 10e12) < 1e-18
    assert "Fraction of the 10T used" in capsys.readouterr().out


def test_stage_ceilings_read_from_the_ledger():
    c = tl.stage_ceilings(H / "TEN_T_LEDGER.md")
    assert c["D1"] == 8.3e12 and c["D2"] == 1.5e12 and c["Total"] == 10e12
