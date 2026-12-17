"""Preference converter: raw chosen/rejected rows -> preference-pair-v1 records, on the final dictionary (splice encoder).

The preference counterpart of convert.py. One source row gives at most one pair record (adapters/preference_record.py, PT-008):

  prompt ids      the transcript up to and including "<|im_start|>assistant\\n" (render.py, post_adapters.generation_prompt), shared by both
                  branches and never scored
  branch ids      each answer body plus "<|im_end|>" (the action, mask 1) and the tail "\\n<|endoftext|>" (the suffix, mask 0)
  encoding        the prompt and each branch are encoded SEPARATELY by the ChatSplicer (post_adapters.encode_pair, PREF-02): the same cut a
                  rollout has (prompt ids, then sampled ids). Joint encoding would give other ids in most rows; the count of rows where the
                  two differ is written to the manifest.

Rules the converter enforces, each counted in the manifest, never silent:
  licence       the set must be in the Stage 2 table of licences/licence_table.md with decision "allowed" or "TSAI reserves" (an "excluded"
                set refuses to run), as convert.py does for Stage 1.
  pinned source a Hub dataset needs a 40-hex revision (--revisions-json), never main.
  ties          a tie, or two identical answers, is not a pair (skipped, counted).
  markers       a chat marker spelling inside a payload is refused by render.py (skipped, counted).
  length        prompt + longer branch above --max-len: the pair is refused whole, never cut.
  empty         an empty answer, or a row with no prompt, is skipped.
  held out      as the SFT native route (convert.py): a heldout family registry is required (--heldout-families or --heldout-registry), or
                --no-heldout-registry declares that none applies; a pair whose first user turn is a registered family is skipped, and the
                manifest's heldout_registry records the registry (or the opt-out).

  python3 convert_pref.py --set rl-ultrafeedback-clean --input rows.jsonl --out out/pairs.jsonl --max-len 4096 \\
      --dictionary-dir DICT --encoder supertok_enc (--heldout-families FILE | --no-heldout-registry) [--limit N] [--revisions-json pins.json] [--effort 4k]

Hub rows: --hf-file N [--file-spec a|b] (default: the set's own files) reads at the pinned revision: parquet and jsonl by ranged reads, jsonl.gz streamed. The datasets-server is refused, as in convert.py.
The set table SET_ADAPTERS is where a new set is added: a config row names the adapter and the columns; code is needed only for a new row shape.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Iterator

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "chat-format"))
sys.path.insert(0, str(TEAM / "adapters"))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


convert = _load("g10_convert_for_pref", HERE / "convert.py")   # REVISIONS, Skip, hub readers: the same pins and readers as the SFT converter
render = convert.render
Skip = convert.Skip
import post_adapters as pa            # noqa: E402  (generation_prompt, encode_pair, helpsteer3_pair, problem_family)
import preference_record as pr        # noqa: E402  (build_pair, validate, write_records)

LICENCE_TABLE = TEAM / "licences" / "licence_table.md"


# ------------------------------------------------------------------------------------------- adapters
# An adapter turns one raw row into {"prompt": [messages], "chosen": str, "rejected": str, "source_id": ...} or raises Skip(reason).
# The prompt is a list of {"role", "content"} ending in a user (or tool) message; the branches are the assistant answer texts.

def _msgs(value, where: str) -> list[dict]:
    if not isinstance(value, list) or not value or not all(isinstance(m, dict) and "role" in m for m in value):
        raise Skip(f"{where} is not a message list")
    return [{"role": m["role"], "content": m.get("content") if m.get("content") is not None else m.get("text", "")} for m in value]


def adapt_pairs_messages(row: dict, cols: dict) -> dict:
    """chosen and rejected are full message lists that share every message but the last assistant answer (UltraFeedback binarized, Skywork)."""
    ch, rj = _msgs(row[cols["chosen"]], "chosen"), _msgs(row[cols["rejected"]], "rejected")
    if ch[-1]["role"] != "assistant" or rj[-1]["role"] != "assistant":
        raise Skip("a branch does not end with an assistant message")
    if ch[:-1] != rj[:-1]:
        raise Skip("the two branches do not share one prompt")
    prompt = ch[:-1]
    if not prompt and cols.get("prompt") and row.get(cols["prompt"]):
        prompt = [{"role": "user", "content": row[cols["prompt"]]}]
    return {"prompt": prompt, "chosen": ch[-1]["content"], "rejected": rj[-1]["content"], "source_id": row.get(cols.get("id", "")) if cols.get("id") else None}


def adapt_pairs_text(row: dict, cols: dict) -> dict:
    """prompt, chosen and rejected are plain strings, with an optional system string (Orca DPO pairs and similar)."""
    prompt = []
    if cols.get("system") and row.get(cols["system"]):
        prompt.append({"role": "system", "content": row[cols["system"]]})
    prompt.append({"role": "user", "content": row[cols["prompt"]]})
    for k in ("chosen", "rejected"):
        if not isinstance(row[cols[k]], str):
            raise Skip(f"{k} is not a string")
    return {"prompt": prompt, "chosen": row[cols["chosen"]], "rejected": row[cols["rejected"]], "source_id": row.get(cols.get("id", "")) if cols.get("id") else None}


HS3_COLS = {"context": "context", "r1": "response1", "r2": "response2", "pref": "overall_preference", "language": "language", "domain": "domain"}


def adapt_scored_pair(row: dict, cols: dict) -> dict:
    """Two responses and a signed preference (HelpSteer3 overall_preference, HelpSteer2 preference_strength): negative selects response 1,
    positive response 2, zero is a tie (post_adapters.helpsteer3_pair; sign checked on the pinned files 15 Dec: HelpSteer3 1263 of 1264,
    HelpSteer2 1021 of 1030 rows that name a better response). The context is a message list or one string."""
    c = {**HS3_COLS, **cols}
    pair = pa.helpsteer3_pair({"overall_preference": row[c["pref"]], "response1": row[c["r1"]], "response2": row[c["r2"]], "context": row[c["context"]]})
    if pair is None:
        raise Skip("tie or identical responses")
    ctx = pair["prompt"]
    prompt = _msgs(ctx, "context") if isinstance(ctx, list) else [{"role": "user", "content": ctx}]
    out = {"prompt": prompt, "chosen": pair["chosen"], "rejected": pair["rejected"], "source_id": None}
    lang_col, dom_col = c.get("language"), c.get("domain")
    if lang_col and row.get(lang_col):
        # HelpSteer3 keeps a programming language in `language` for domain code: that is not a natural language (DATA-06)
        out["language"] = f"und; programming:{row[lang_col]}" if dom_col and row.get(dom_col) == "code" else str(row[lang_col])
    return out


def adapt_helpsteer3(row: dict, cols: dict) -> dict:
    return adapt_scored_pair(row, cols)


_TURN = re.compile(r"\n\n(Human|Assistant): ?")


def hh_turns(text: str) -> list[dict]:
    """Anthropic HH transcript '\\n\\nHuman: ...\\n\\nAssistant: ...' -> messages. A trailing empty Assistant turn is kept (an open generation prompt)."""
    parts = _TURN.split(text)
    if parts[0].strip() or len(parts) < 3:
        raise Skip("not a Human/Assistant transcript")
    return [{"role": "user" if who == "Human" else "assistant", "content": body.strip()} for who, body in zip(parts[1::2], parts[2::2])]


def adapt_hh_transcript(row: dict, cols: dict) -> dict:
    """Anthropic hh-rlhf: chosen and rejected are full transcripts that share every turn but the last assistant reply."""
    ch, rj = hh_turns(row[cols.get("chosen", "chosen")]), hh_turns(row[cols.get("rejected", "rejected")])
    if ch[-1]["role"] != "assistant" or rj[-1]["role"] != "assistant":
        raise Skip("a branch does not end with an assistant message")
    if ch[:-1] != rj[:-1] or not ch[:-1]:
        raise Skip("the two branches do not share one prompt")
    return {"prompt": ch[:-1], "chosen": ch[-1]["content"], "rejected": rj[-1]["content"], "source_id": None}


def adapt_nectar(row: dict, cols: dict) -> dict:
    """Berkeley Nectar: prompt is an HH-style transcript ending in an empty Assistant turn; answers hold {answer, model, rank}, rank 1 best.
    The pair rule is best (lowest rank) against worst (highest rank); a row with one answer, or with the same rank at both ends, is skipped.
    (A decision, not a fact of the data: other rules, such as best against a random lower rank, change the pairs.)"""
    turns = hh_turns(row[cols.get("prompt", "prompt")])
    if turns[-1]["role"] == "assistant" and not turns[-1]["content"]:
        turns = turns[:-1]
    if not turns or turns[-1]["role"] != "user":
        raise Skip("the prompt does not end with a user message")
    raw = row[cols.get("answers", "answers")]
    if not isinstance(raw, list):
        raise Skip("answers is not a list")
    answers = [a for a in raw if isinstance(a, dict) and isinstance(a.get("answer"), str) and a.get("rank") is not None]
    if len(answers) < 2:
        raise Skip("fewer than two ranked answers")
    best, worst = min(answers, key=lambda a: a["rank"]), max(answers, key=lambda a: a["rank"])
    if best["rank"] == worst["rank"]:
        raise Skip("tie or identical responses")
    return {"prompt": turns, "chosen": best["answer"].strip(), "rejected": worst["answer"].strip(), "source_id": None}


ADAPTER_FNS: dict[str, Callable] = {"pairs_messages": adapt_pairs_messages, "pairs_text": adapt_pairs_text, "scored_pair": adapt_scored_pair, "helpsteer3": adapt_helpsteer3,
                                    "hh_transcript": adapt_hh_transcript, "nectar": adapt_nectar}

# set id -> (adapter, Hub dataset id, language, columns). A new preference set is one row here when its rows already have the shape of an adapter.
# Reserved keys in the columns dict: "select": {"col": ..., "eq": ...} keeps only rows whose column equals the value (a split inside the file);
# "files": the files of the pinned revision to read (--file-spec takes one, or `a|b`). Column names checked on the pinned files, 15 Dec 2026
# (see KE2_PREF_CONFIG_ROWS_15Dec.md for revisions, row counts and first rows). Set ids follow licences/licence_table.md where a row exists.
SET_ADAPTERS: dict[str, tuple[str, str, str, dict]] = {
    "rl-ultrafeedback-clean": ("pairs_messages", "argilla/ultrafeedback-binarized-preferences-cleaned", "English",
                               {"chosen": "chosen", "rejected": "rejected", "prompt": "prompt", "files": ["data/train-00000-of-00001.parquet"]}),
    "rl-skywork-reward-80k": ("pairs_messages", "Skywork/Skywork-Reward-Preference-80K-v0.2", "English",
                              {"chosen": "chosen", "rejected": "rejected", "files": ["data/train-00000-of-00001.parquet"]}),
    "rl-nvidia-helpsteer3": ("scored_pair", "nvidia/HelpSteer3", "English", {**HS3_COLS, "files": ["preference/train.jsonl.gz"]}),
    "rl-nvidia-helpsteer2": ("scored_pair", "nvidia/HelpSteer2", "English",
                             {"context": "prompt", "r1": "response_1", "r2": "response_2", "pref": "preference_strength", "language": None, "domain": None,
                              "select": {"col": "split", "eq": "train"}, "files": ["preference/preference.jsonl.gz"]}),
    "rl-intel-orca-dpo": ("pairs_text", "Intel/orca_dpo_pairs", "English",
                          {"system": "system", "prompt": "question", "chosen": "chosen", "rejected": "rejected", "files": ["orca_rlhf.jsonl"]}),
    "rl-distilabel-math-dpo": ("pairs_text", "argilla/distilabel-math-preference-dpo", "English",
                               {"prompt": "instruction", "chosen": "chosen_response", "rejected": "rejected_response", "files": ["data/train-00000-of-00001-f59ecdcaca8c1de3.parquet"]}),
    "rl-safety-hh-rlhf": ("hh_transcript", "Anthropic/hh-rlhf", "English",
                          {"chosen": "chosen", "rejected": "rejected", "files": ["helpful-base/train.jsonl.gz", "helpful-online/train.jsonl.gz", "helpful-rejection-sampled/train.jsonl.gz", "harmless-base/train.jsonl.gz"]}),
    "rl-nectar-rm": ("nectar", "berkeley-nest/Nectar", "English", {"prompt": "prompt", "answers": "answers", "files": ["data/rlaif.parquet"]}),
}


# ------------------------------------------------------------------------------------------- licence gate
def pref_licence_row(set_id: str, table: Path = LICENCE_TABLE) -> dict:
    """One set's row from the Stage 2 (preference and RL) summary table of licence_table.md."""
    text = table.read_text(encoding="utf-8")
    if "### Stage 2" not in text:
        raise SystemExit(f"no Stage 2 section in {table}")
    stage2 = text.split("### Stage 2", 1)[1].split("\n### ", 1)[0]
    for line in stage2.splitlines():
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) == 6 and cells[0] == set_id:
            source = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cells[1]).split(" (")[0]
            return {"set": set_id, "source": source, "language": cells[2], "generator_model": cells[3], "licence": cells[4], "decision": cells[5]}
    raise SystemExit(f"{set_id} is not in the Stage 2 table of {table}; add its licence row first")


def check_allowed(row: dict) -> None:
    if not row["decision"].startswith(("TSAI reserves", "allowed")):
        raise SystemExit(f"{row['set']} has decision {row['decision']!r}; only TSAI reserves or allowed sets convert")


# ------------------------------------------------------------------------------------------- the conversion
def one_pair(adapted: dict, codec, effort: str, max_len: int) -> tuple[dict, dict]:
    """One adapted row -> (pair-without-id, stats). Raises Skip(reason)."""
    prompt_msgs, a, b = adapted["prompt"], adapted["chosen"], adapted["rejected"]
    if not isinstance(a, str) or not isinstance(b, str) or not a.strip() or not b.strip():
        raise Skip("an answer is empty")
    if a == b:
        raise Skip("tie or identical responses")
    if not prompt_msgs:
        raise Skip("the row has no prompt")
    if prompt_msgs[-1]["role"] not in ("user", "tool"):
        raise Skip("the prompt does not end with a user or tool message")
    try:
        prompt_text = pa.generation_prompt(render.render, prompt_msgs, effort)
        full = {w: render.render(prompt_msgs + [{"role": "assistant", "content": x}], effort) for w, x in (("chosen", a), ("rejected", b))}
    except render.RenderError as exc:
        raise Skip(re.sub(r"^message \d+ ", "", str(exc))) from None
    texts, ids, differs = {}, {}, 0
    p_ids = None
    for w, text in full.items():
        if not text.startswith(prompt_text):
            raise Skip("the rendered branch does not start with the prompt")
        branch = text[len(prompt_text):]
        p, bi, _joint, same = pa.encode_pair(codec.splicer, prompt_text, branch)
        if p_ids is None:
            p_ids = [int(x) for x in p]
        ids[w] = [int(x) for x in bi]
        differs += 0 if same else 1
    n = len(p_ids) + max(len(ids["chosen"]), len(ids["rejected"]))
    if n > max_len:
        raise Skip(f"over --max-len {max_len}")
    return {"prompt_ids": p_ids, "chosen_branch": ids["chosen"], "rejected_branch": ids["rejected"]}, {"joint_differs": differs, "n_tokens": n}


def convert_pairs(set_id: str, rows: Iterable[dict], codec, *, effort: str, max_len: int, revision: str, config: str = "default", split: str = "train",
                  limit: int | None = None, first_index: int = 0, licence: dict | None = None, heldout_families=None,
                  no_heldout_registry: bool = False, heldout_registry_sha256: str | None = None) -> tuple[list[dict], dict]:
    """The held-out gate is the SFT native route's (convert.convert): a heldout family registry is required, or no_heldout_registry=True
    declares that none applies; a pair whose first user turn matches a registered key (pf: or sha256: form) is skipped and counted,
    and the manifest records the registry either way."""
    adapter, hub, language, cols = SET_ADAPTERS[set_id]
    heldout = frozenset(heldout_families or ())
    for fam in heldout:
        if not isinstance(fam, str) or not convert.FAMILY_RE.fullmatch(fam):
            raise ValueError(f"held-out family {fam!r} is not a problem family (pf:<20 lowercase hex> or sha256:<64 lowercase hex>)")
    if not heldout and not no_heldout_registry:
        raise ValueError("convert_pairs needs a heldout family registry (heldout_families, CLI --heldout-families or --heldout-registry); "
                         "no_heldout_registry=True (CLI --no-heldout-registry) declares that none applies")
    heldout_excluded = 0
    adapt = ADAPTER_FNS[adapter]
    stop_id = codec.markers["<|im_end|>"]
    out: list[dict] = []
    skipped: Counter = Counter()
    scanned = joint_differs = 0
    tokens = {"prompt": 0, "chosen": 0, "rejected": 0}
    families: set[str] = set()
    for i, row in enumerate(rows, first_index):
        if limit is not None and len(out) >= limit:
            break
        scanned += 1
        sel = cols.get("select")
        if sel and row.get(sel["col"]) != sel["eq"]:
            skipped[f"not {sel['col']}={sel['eq']}"] += 1
            continue
        try:
            adapted = adapt(row, cols)
            pair, st = one_pair(adapted, codec, effort, max_len)
            first_user = next((m["content"] for m in adapted["prompt"] if m["role"] == "user"), "")
            rec = pr.build_pair(f"{set_id}/{i}", pair["prompt_ids"], pair["chosen_branch"], pair["rejected_branch"], stop_id=stop_id,
                                provenance={"source": hub, "revision": revision, "config": config, "split": split, "language": adapted.get("language") or language,
                                            "transformation": f"convert_pref:{adapter}:effort={effort}"})
            fam = pa.problem_family(first_user if isinstance(first_user, str) else json.dumps(first_user, ensure_ascii=False, sort_keys=True))
            if heldout and any(pa.exclude_families([{"family": k}], heldout)[1] for k in convert.problem_family_keys_of(adapted["prompt"])):   # the SFT route's check
                heldout_excluded += 1
                raise Skip(convert.HELDOUT_FAMILY_REASON)
            rec["problem_family"] = fam
            if adapted.get("source_id") is not None:
                rec["source_id"] = str(adapted["source_id"])
            pr.validate(rec)
        except Skip as exc:
            skipped[str(exc)] += 1
            continue
        except pr.PreferenceRecordError as exc:
            skipped["record refused: " + str(exc)[:80]] += 1
            continue
        except (KeyError, TypeError, IndexError, AttributeError) as exc:
            skipped[f"row shape: {type(exc).__name__} {str(exc)[:60]}"] += 1
            continue
        out.append(rec)
        families.add(fam)
        joint_differs += st["joint_differs"]
        tokens["prompt"] += len(rec["prompt"]); tokens["chosen"] += len(rec["chosen_actions"]); tokens["rejected"] += len(rec["rejected_actions"])
    manifest = {"schema": pr.SCHEMA, "set": set_id, "source": hub, "revision": revision, "config": config, "split": split, "effort": effort, "max_len": max_len,
                "rows_scanned": scanned, "pairs": len(out), "unique_families": len(families), "skipped": dict(sorted(skipped.items())),
                "tokens": tokens, "branch_boundary_differs_from_joint_encoding": joint_differs, "route": "native", "codec": codec.provenance}
    manifest["heldout_registry"] = ({"keys": len(heldout), "sha256": hashlib.sha256("\n".join(sorted(heldout)).encode("utf-8")).hexdigest(),
                                     "excluded": heldout_excluded, **({"registry_sha256": heldout_registry_sha256} if heldout_registry_sha256 else {})}
                                    if heldout else {"keys": 0, "sha256": None, "excluded": 0, "opt_out": True})
    if licence:
        manifest["licence"] = {k: licence[k] for k in ("licence", "decision", "generator_model")}
    return out, manifest


# ------------------------------------------------------------------------------------------- reading rows
def read_rows_any(path: Path) -> Iterator[dict]:
    """A local .parquet, .jsonl or .jsonl.gz (convert.read_rows has no .gz)."""
    if str(path).endswith(".gz"):
        import gzip
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        yield from convert.read_rows(path)


def hub_rows(hub: str, spec: str, offset: int, n: int) -> Iterator[dict]:
    """Rows of the files in `spec` (`a|b` for several) at the pinned revision (convert.REVISIONS), counted across the files in order.
    A .jsonl.gz is streamed and decompressed here; .parquet and .jsonl go through convert's ranged reader."""
    import gzip
    import urllib.parse
    import urllib.request
    seen = left = 0
    for each in spec.split("|"):
        if each.endswith(".gz"):
            url = f"https://huggingface.co/datasets/{hub}/resolve/{convert.hub_revision(hub)}/{urllib.parse.quote(each)}"
            with urllib.request.urlopen(url, timeout=300) as r, gzip.GzipFile(fileobj=r) as g:
                for line in g:
                    convert.BYTES_READ += len(line)
                    convert._guard_bytes()
                    if not line.strip():
                        continue
                    if seen >= offset:
                        yield json.loads(line)
                        left += 1
                        if left >= n:
                            return
                    seen += 1
        else:
            for row in convert.hf_file_rows(hub, each, 0, 10 ** 9):
                if seen >= offset:
                    yield row
                    left += 1
                    if left >= n:
                        return
                seen += 1


# ------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=sorted(SET_ADAPTERS))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="local .parquet or .jsonl with the set's own columns")
    src.add_argument("--hf-file", type=int, metavar="N", help="read N rows from --file-spec in the Hub repo at the pinned revision")
    ap.add_argument("--file-spec", help="with --hf-file: the file in the repo")
    ap.add_argument("--hf-offset", type=int, default=0)
    ap.add_argument("--dictionary-dir", type=Path, required=True)
    ap.add_argument("--encoder", type=Path, required=True)
    ap.add_argument("--expect-dictionary-sha")
    ap.add_argument("--max-len", type=int, required=True, help="a pair whose prompt + longer branch has more ids is refused whole")
    ap.add_argument("--effort", default="4k", choices=sorted(render.EFFORT_BUDGETS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--config", default="default")
    ap.add_argument("--split", default="train")
    ap.add_argument("--revision", help="40-hex commit of a local --input copy (recorded in provenance); for Hub reads use --revisions-json")
    ap.add_argument("--revisions-json", type=Path)
    ap.add_argument("--licence-table", type=Path, default=LICENCE_TABLE)
    ap.add_argument("--heldout-families", type=Path, help="one problem family key per line (pf:... or sha256:...); matching pairs are skipped")
    ap.add_argument("--heldout-registry", type=Path, help="a reviewed held-out family registry (heldout_registry.py); needs --heldout-registry-sha256")
    ap.add_argument("--heldout-registry-sha256", help="the sha256 of --heldout-registry that a reviewer pinned; a different file is refused")
    ap.add_argument("--no-heldout-registry", action="store_true", help="declare that no heldout registry applies (recorded in the manifest)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.revisions_json:
        convert.REVISIONS.update({repo: v["sha"] for repo, v in json.loads(a.revisions_json.read_text(encoding="utf-8"))["datasets"].items() if v.get("sha")})
    adapter, hub, language, cols = SET_ADAPTERS[a.set]
    heldout = [line.strip() for line in a.heldout_families.read_text(encoding="utf-8").splitlines() if line.strip()] if a.heldout_families else None
    bad = [fam for fam in heldout or () if not convert.FAMILY_RE.fullmatch(fam)]
    if bad:                     # the same rule as convert_pairs, checked here so the CLI stops with a message, not a traceback
        raise SystemExit(f"{a.heldout_families}: {len(bad)} line(s) are not a problem family key (pf:<20 lowercase hex> or "
                         f"sha256:<64 lowercase hex>), first {bad[0]!r}")
    if a.heldout_registry_sha256 and not a.heldout_registry:
        raise SystemExit("--heldout-registry-sha256 needs --heldout-registry")
    if a.heldout_registry:
        registry = _load("g10_heldout_registry_pref", HERE / "heldout_registry.py")
        try:
            heldout = sorted(set(heldout or ()) | registry.load(a.heldout_registry, a.heldout_registry_sha256))
        except registry.RegistryError as exc:
            raise SystemExit(f"--heldout-registry: {exc}" + ("" if a.heldout_registry_sha256 else " (give --heldout-registry-sha256)")) from None
    if not heldout and not a.no_heldout_registry:
        raise SystemExit("a heldout registry is required (--heldout-families FILE or --heldout-registry), or --no-heldout-registry to declare that none applies")
    lic = pref_licence_row(a.set, a.licence_table)
    check_allowed(lic)
    revision = a.revision or convert.hub_revision(hub)
    if not convert.SHA_RE.fullmatch(revision):
        raise SystemExit(f"revision {revision!r} is not a 40-hex commit")
    native = convert._native()
    try:
        codec = native.NativeCodec.from_dirs(str(a.dictionary_dir), str(a.encoder), expect_sha=a.expect_dictionary_sha)
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"native route refused: {type(exc).__name__}: {exc}") from None
    if a.input:
        rows = read_rows_any(a.input)
    else:
        if not a.file_spec:
            a.file_spec = "|".join(cols.get("files") or [])
        if not a.file_spec:
            raise SystemExit("--hf-file needs --file-spec (this set has no default files)")
        rows = hub_rows(hub, a.file_spec, a.hf_offset, a.hf_file)
    recs, manifest = convert_pairs(a.set, rows, codec, effort=a.effort, max_len=a.max_len, revision=revision, config=a.config, split=a.split,
                                   limit=a.limit, first_index=a.hf_offset if a.hf_file else 0, licence=lic, heldout_families=heldout,
                                   no_heldout_registry=a.no_heldout_registry, heldout_registry_sha256=a.heldout_registry_sha256)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    manifest["file_sha256"] = pr.write_records(a.out, recs)
    manifest["file"] = a.out.name
    Path(str(a.out) + ".manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("set", "rows_scanned", "pairs", "skipped", "tokens", "file_sha256")}, ensure_ascii=False))
    if not recs:
        raise SystemExit("no pair was written")


if __name__ == "__main__":
    main()
