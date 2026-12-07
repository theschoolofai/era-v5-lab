"""Guards and records for the RL loop: group size, termination reasons.

 - refuse_partial_groups (acceptance check RL-12): a group-relative method needs every logical group complete. A group with
   fewer or more members than the requested k (a lost sample, a rank split, a bad retry) is refused instead of getting
   advantages from the members that happen to be there.
 - finish_rollout (RL-10): why a rollout ended, and how many leading sampled ids are actions (enter the loss mask). Nothing
   is appended: an EOS that was not sampled is never counted as an action.
   reasons: stop (a stop id was sampled), handoff (a handoff marker was sampled), stop_string, length, timeout, env_terminal.
"""
from __future__ import annotations


class PartialGroupError(ValueError):
    pass


def refuse_partial_groups(groups: dict, k: int) -> None:
    """groups: {prompt_id: [rewards or rows]}. Raises PartialGroupError naming every prompt whose group size is not k."""
    bad = {p: len(g) for p, g in groups.items() if len(g) != k}
    if bad:
        raise PartialGroupError(f"groups with a size other than k={k}: {bad}")


def finish_rollout(comp, *, stop_ids=(), handoff_ids=(), stop_strings=(), decode=None, max_new=None,
                   timeout_after=None, env_terminal_after=None) -> dict:
    """comp: the sampled ids. Returns {"reason", "n_action"}: the first n_action ids are the actions.
    timeout_after / env_terminal_after: how many ids had been sampled when the deadline passed / the environment ended."""
    comp = list(comp)
    caps = [(len(comp), "length")]
    if max_new is not None:
        caps.append((max_new, "length"))
    if timeout_after is not None:
        caps.append((timeout_after, "timeout"))
    if env_terminal_after is not None:
        caps.append((env_terminal_after, "env_terminal"))
    n_cap, cap_reason = min(caps, key=lambda c: c[0])
    for c in caps:  # a named bound beats "length" when they coincide
        if c[0] == n_cap and c[1] != "length":
            cap_reason = c[1]
    head = comp[:n_cap]
    for i, t in enumerate(head):
        if t in stop_ids:
            return {"reason": "stop", "n_action": i + 1}
        if t in handoff_ids:
            return {"reason": "handoff", "n_action": i + 1}
        if stop_strings and decode is not None and any(s in decode(head[:i + 1]) for s in stop_strings):
            return {"reason": "stop_string", "n_action": i + 1}
    return {"reason": cap_reason, "n_action": n_cap}
