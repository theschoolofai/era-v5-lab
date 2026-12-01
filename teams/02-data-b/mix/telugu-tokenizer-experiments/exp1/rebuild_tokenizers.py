"""Rebuild the measured tokenizer assets from the lab's pinned p1536 release."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rebuild(frozen_path, output):
    patches = json.loads(Path(__file__).with_name("tokenizer-patches.json").read_bytes())
    frozen = frozen_path.read_bytes()
    if digest(frozen) != patches["frozen_sha256"]:
        raise ValueError("Input does not match the frozen p1536 release checksum")

    assets = {"frozen.json": frozen}
    for name, patch in patches["variants"].items():
        tokenizer = json.loads(frozen)
        model = tokenizer["model"]
        for token in patch["remove_tokens"]:
            del model["vocab"][token]
        model["vocab"].update(patch["add_tokens"])
        removed = {tuple(pair) for pair in patch["remove_merges"]}
        model["merges"] = [
            pair for pair in model["merges"] if tuple(pair) not in removed
        ] + patch["add_merges"]
        data = json.dumps(tokenizer, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if digest(data) != patch["sha256"]:
            raise ValueError(f"Rebuilt {name} does not match the measured tokenizer checksum")
        assets[name] = data

    output.mkdir(parents=True, exist_ok=True)
    for name, data in assets.items():
        (output / name).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path, help="Released p1536 tokenizer.json")
    parser.add_argument("output", type=Path, help="Folder for the verified tokenizer assets")
    args = parser.parse_args()
    rebuild(args.frozen, args.output)
