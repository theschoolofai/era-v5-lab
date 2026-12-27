#!/usr/bin/env python3
"""The main run's checkpoint pins against the stage config the loader reads (follow-up to #1995 and #1866).

    pins_match.py STAGE_CONFIG          # reads TOKENIZER_SHA and DICTIONARY_SHA from the environment

The run has the tokenizer and dictionary pins in two places:
  - TOKENIZER_SHA and DICTIONARY_SHA, set in cluster.env and passed by launch.sh (#1995). ckpt.py records them in every
    checkpoint's environment manifest and, on restore, compares them only with the previous checkpoint's;
  - shards.tokenizer_sha256 and shards.dictionary_sha256 in Team 6's stage config (train_week2.py --mixture-config). The
    loader refuses shards whose header or manifest names another tokenizer or dictionary.
Nothing else compares the two, so a swapped or wrong pair in cluster.env would train on the right shards and label every
checkpoint wrong. This script compares them. Exit 0 and no output when both pairs are equal; otherwise exit 1 and one
line saying what differs, which mainrun.sbatch passes to hold(). It reads the YAML file only: the values are literal
strings in the config (Team 6's config.py expands environment variables in paths, not in these two keys).
"""
import os
import re
import sys

SHA256 = re.compile(r"[0-9a-f]{64}")
PAIRS = (("TOKENIZER_SHA", "tokenizer_sha256"), ("DICTIONARY_SHA", "dictionary_sha256"))


def short(value):
    return f"{value[:12]}..." if isinstance(value, str) and len(value) > 12 else repr(value)


def check(config_path, env):
    """Problems as one string, or "" when the stage config's shards pins equal the exported ones."""
    try:
        import yaml
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except Exception as exc:  # unreadable, missing or not YAML: the trainer would fail later; hold now, saying why
        return f"cannot read the stage config {config_path} to compare the pins: {type(exc).__name__}: {exc}"
    shards = cfg.get("shards") if isinstance(cfg, dict) else None
    if not isinstance(shards, dict):
        return f"the stage config {config_path} has no shards: block to compare TOKENIZER_SHA / DICTIONARY_SHA with"
    problems = []
    for env_name, key in PAIRS:
        exported, configured = env.get(env_name, ""), shards.get(key)
        if not (isinstance(configured, str) and SHA256.fullmatch(configured)):
            problems.append(f"shards.{key} is {short(configured)}, not a full sha256")
        elif exported != configured:
            problems.append(f"{env_name} {short(exported)} is not shards.{key} {short(configured)}")
    if not problems:
        return ""
    swapped = (env.get("TOKENIZER_SHA") == shards.get("dictionary_sha256")
               and env.get("DICTIONARY_SHA") == shards.get("tokenizer_sha256"))
    return ("the exported pins differ from the stage config " + str(config_path) + ": " + "; ".join(problems)
            + ("; the two look swapped" if swapped else "")
            + ". Set TOKENIZER_SHA (the p1536 tokenizer file) and DICTIONARY_SHA (the dictionary's dictionary_sha256)"
              " in cluster.env to the stage config's shards: values")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: pins_match.py STAGE_CONFIG", file=sys.stderr)
        return 2
    problem = check(argv[0], os.environ)
    if problem:
        print(problem)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
