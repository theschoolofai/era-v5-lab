#!/usr/bin/env python3
"""make_pack_stages.py - one stages file per pack, from pack_converters_v1.json and the template stages_top1m.json.

The pack table (pack_converters_v1.json) says for each pack which converter reads its raw files and with which columns, and
where those columns were read from (a real file of the pack: its path, size and the columns found). A stages file is the
template with its first stage (part) replaced by that converter's command; the clean and shards stages are the template's
(fill the <...> values with start_workers.sh as for any pack). A pack with a "blocked" text has no stages file: the text says
which column is not confirmed.

  python3 -I teams/02-data-b/pipeline/make_pack_stages.py            write stages_packs/stages_top1m_<pack>.json
  python3 -I teams/02-data-b/pipeline/make_pack_stages.py --check    fail if a file differs from what the table gives
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / "pack_converters_v1.json"
TEMPLATE = HERE / "stages_top1m_v14.json"
OUT = HERE / "stages_packs"
PY = "{python}"
CONVERTERS = ("hub_to_part_v1", "text_to_part_v1", "general_to_part_v1")


def part_command(pack, row):
    """The command of the part stage for one pack row."""
    kind, a = row["converter"], row["args"]
    base = [PY, "-I", f"teams/02-data-b/pipeline/{kind}.py", "--part", "{part}", "--hub-id", a["hub_id"]]
    if kind == "hub_to_part_v1":
        extra = []
    elif kind == "text_to_part_v1":
        extra = ["--lang", a["lang"]]
    elif kind == "general_to_part_v1":
        extra = ["--split", a["split"], "--text-column", a["text_column"], "--id-column", a["id_column"], "--lang-label", a["lang_label"]]
        if a.get("url_column"):
            extra += ["--url-column", a["url_column"]]
        for flag, key in (("--filter", "filters"), ("--meta-drop", "meta_drop"), ("--heldout-name", "heldout_names")):
            for v in a.get(key, []):
                extra += [flag, v]
        if a.get("max_text_bytes"):
            extra += ["--max-text-bytes", str(a["max_text_bytes"])]
    else:
        raise ValueError(f"{pack}: converter {kind!r} is not one of {CONVERTERS}")
    return base + extra + ["--in", "{in}", "--out", "{out}"]


def stages_for(pack, row, template):
    spec = json.loads(json.dumps(template))  # a copy
    first = spec["stages"][0]
    assert first["name"] == "part", "the template's first stage is not the part stage"
    first["cmd"] = part_command(pack, row)
    spec["_note"] = (f"{pack}: stages_top1m.json with the part stage of {row['converter']} (pack_converters_v1.json, made by "
                     f"make_pack_stages.py; do not edit by hand). " + template.get("_note", ""))
    return spec


def render(spec):
    return json.dumps(spec, indent=2, ensure_ascii=False) + "\n"


def expected():
    table = json.loads(TABLE.read_text(encoding="utf-8"))["packs"]
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    return {f"stages_top1m_{pack}.json": render(stages_for(pack, row, template)) for pack, row in sorted(table.items()) if not row.get("blocked")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    want = expected()
    if a.check:
        have = {p.name: p.read_text(encoding="utf-8") for p in OUT.glob("stages_top1m_*.json")}
        bad = sorted(set(want) ^ set(have)) + sorted(n for n in want if n in have and want[n] != have[n])
        for n in bad:
            print(f"differs: {n}", file=sys.stderr)
        return 1 if bad else 0
    OUT.mkdir(exist_ok=True)
    for p in OUT.glob("stages_top1m_*.json"):
        if p.name not in want:
            p.unlink()
    for name, text in want.items():
        (OUT / name).write_text(text, encoding="utf-8")
    print(f"{len(want)} stages files in {OUT.name}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
