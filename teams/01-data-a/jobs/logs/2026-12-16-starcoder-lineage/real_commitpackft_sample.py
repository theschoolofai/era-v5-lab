"""Run shard_writer.source_lineage on the meta of every document of a cadj-commits part (real bigcode/commitpackft rows, as a converter
wrote them) and count what the sidecar keeps. Prints counts only, no repository names.

    python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-starcoder-lineage/real_commitpackft_sample.py PART.parquet

Run from the repository root; it reads the shard_writer.py of the checkout it runs in. The part needs the meta and source columns.
"""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path.cwd() / "teams/01-data-a/shards"))
import shard_writer as sw  # noqa: E402


def main():
    path = Path(sys.argv[1])
    t = pq.read_table(path, columns=["meta", "source"])
    metas, sources = t["meta"].to_pylist(), t["source"].to_pylist()
    lineage = [sw.source_lineage(m, s, path.name, i) for i, (m, s) in enumerate(zip(metas, sources))]
    attrs, ids = [json.loads(x["source_attrs"] or "{}") for x in lineage], [x["source_id"] for x in lineage]
    repos = [json.loads(m).get("repos") for m in metas]
    one = sum(isinstance(r, str) and len(set(r.split(",")) - {""}) == 1 for r in repos)
    print(f"file sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; {len(metas)} documents; source {sorted(set(sources))}")
    print(f"meta keys: {sorted({k for m in metas for k in json.loads(m)})}")
    print(f"repos naming one repository (once or repeated): {one}; naming several: {sum(isinstance(r, str) for r in repos) - one}; "
          f"longest repos value: {max((len(r) for r in repos if isinstance(r, str)), default=0)} characters")
    print(f"sidecar source_attrs with repos, old_file, new_file, license and lang: "
          f"{sum(all(k in a for k in ('repos', 'old_file', 'new_file', 'license', 'lang')) for a in attrs)}; "
          f"with commit: {sum('commit' in a for a in attrs)}; with source_parent: {sum('source_parent' in a for a in attrs)}; "
          f"with no source_attrs: {sum(not a for a in attrs)}; with source_id: {sum(o is not None for o in ids)}")


if __name__ == "__main__":
    main()
