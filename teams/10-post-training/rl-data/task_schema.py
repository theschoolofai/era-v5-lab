"""ONE task contract for RL data (review ce28edf1): the builders, the pass-rate filter, the release validator and the grading report all import this file. Standard library only.

A task is a JSON object with a stable non-empty string `id`, a registered `kind`, the fields that kind SHOWS to the model (prompt fields) and the fields only the verifier sees (hidden fields).
An unknown kind is refused before anything is scheduled. The difficulty decision is derived from (scored, solved, k) here and nowhere else.
"""
DECISIONS = ("keep", "too_hard", "too_easy", "unresolved")
SCHEMA_VERSION = "era-rl-task/1"


class SchemaError(ValueError):
    """A task record or run setting is malformed. Never turned into a reward."""


# kind -> (route, prompt fields, prompt optional fields, hidden fields). Field spec "name:s" = non-empty string, "name:l" = non-empty list.
KIND_SPECS = {
    "math": ("math", ("problem:s",), (), ("answer:s",)),
    "stdio": ("stdio", ("statement:s",), (), ("tests:l",)),
    "pyfunc_asserts": ("function", ("statement:s",), ("starter_code:s",), ("tests:l",)),
    "pyfunc_check": ("function", ("statement:s", "starter_code:s"), (), ("entry_point:s", "test:s")),
}


def _ok(task, spec):
    f, t = spec.split(":")
    v = task.get(f)
    return (isinstance(v, str) and bool(v.strip())) if t == "s" else (isinstance(v, list) and len(v) > 0)


def spec_of(task):
    kind = task.get("kind") if isinstance(task, dict) else None
    if kind not in KIND_SPECS:
        raise SchemaError(f"task {task.get('id') if isinstance(task, dict) else None!r}: unknown or missing kind {kind!r}")
    return KIND_SPECS[kind]


def validate_record(task):
    """Raise SchemaError unless `task` is a complete record of a registered kind. Returns the route name (math, stdio, function)."""
    if not isinstance(task, dict) or not isinstance(task.get("id"), str) or not task["id"].strip():
        raise SchemaError("task without a string id")
    route, shown, _opt, hidden = spec_of(task)
    for spec in shown + hidden:
        if not _ok(task, spec):
            raise SchemaError(f"task {task['id']!r}: missing or empty field {spec.split(':')[0]!r} for kind {task['kind']!r}")
    return route


def prompt_fields(task):
    """The names of the fields a model may see for this task. Everything else (tests, answers, harness) is verifier-only."""
    _r, shown, opt, _h = spec_of(task)
    return tuple(s.split(":")[0] for s in shown + opt)


def hidden_fields(task):
    return tuple(s.split(":")[0] for s in spec_of(task)[3])


def decide_counts(scored, solved, k, min_k=2):
    """The difficulty decision of a COMPLETE row: scored == k samples, `solved` of them correct. keep = mixed, too_hard = none solved, too_easy = all solved."""
    for name, v in (("scored", scored), ("solved", solved), ("k", k)):
        if isinstance(v, bool) or not isinstance(v, int):
            raise SchemaError(f"{name} must be an integer, got {v!r}")
    if k < min_k:
        raise SchemaError(f"the mixed-reward filter needs k >= {min_k} (at k = 1 no task can be kept; k = 1 is a diagnostic run, never a release)")
    if scored != k or not 0 <= solved <= scored:
        raise SchemaError(f"scored {scored} solved {solved} is not a complete result for k {k}")
    return "too_hard" if solved == 0 else ("too_easy" if solved == scored else "keep")


def content_sha256(task):
    """The identity of a task's CONTENT: its kind, the fields the model sees and the fields only the verifier sees, canonicalised. Not its id, source or licence: two ids with one content are one task."""
    import hashlib
    import json
    _route, shown, opt, hidden = spec_of(task)
    fields = sorted({s.split(":")[0] for s in shown + opt + hidden})
    body = {"kind": task["kind"], **{f: task.get(f) for f in fields}}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def content_root(contents):
    """The root over the whole set: sha256 of the sorted lines `<content hash> <id>` (contents: {content hash: id})."""
    import hashlib
    return hashlib.sha256("\n".join(f"{h} {i}" for h, i in sorted(contents.items())).encode()).hexdigest()
