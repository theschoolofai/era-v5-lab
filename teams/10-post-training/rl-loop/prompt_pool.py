"""The prompt pool behind train.prompt_sampler: which training prompts a step samples, and when a prompt leaves.

Off by default. With the block absent train.py screens once and trains on a fixed cohort, as before. With it:

  start gate   scan `scan_n` prompts of the whole pool (default 512, at most the pool) at `scan_k` samples; the run starts
               only if the share of mixed groups is at least `min_mixed_share` (default 0.05) and, when `max_truncated` is
               set, the share of samples cut off at max_new is at most that. Otherwise the run stops with NO_GO_COLD_START
               (or NO_GO_TRUNCATED) and scan.json: the base has too little signal for RL, a cold start is needed first.
  each step    draw ceil(mixed_groups_per_step x f) prompts, sample k each, score, and train on the first
               `mixed_groups_per_step` mixed groups in draw order; extra mixed groups are dropped, not carried over.
               f starts at `oversample` (2.0) and, with `adaptive`, follows the mixed share of the last few steps
               (f = 1 / share), between 1 and `max_oversample` (4.0). With `max_refill_rounds` R > 0, up to R more rounds
               are drawn while fewer than the target mixed groups were found (not with sampler quant + route_replay).
  retire       pass rate >= `retire_pass` (0.9) over the last `window` (3) visits, once it has at least `retire_min_visits`
               (2) of them: retired_easy, never drawn again. One 8/8 visit is not enough: a prompt with a true pass rate
               of 0.7 gives 8/8 about 6% of the time.
  park         no pass in `park_after` (2) or more visits: parked_hard, unless most of its failed samples were cut off at
               max_new (a truncated fail is a budget problem, not a hard prompt): then it stays active.
  re-check     every `recheck_every` (50) steps, up to `recheck_n` (16) parked prompts are sampled `k_hard` (32) times; any
               pass makes the prompt active again. These samples are scored and logged, never trained on.
  cap          a prompt drawn `max_visits_per_prompt` (4) times for training is not drawn again. Only training draws
               count: the start-gate scan and the re-checks do not, so a hard prompt is not used up before it trains. The run ends when its steps are done, no prompt can be drawn, `max_empty_steps` (3)
               steps in a row had no mixed group, or the stop rule fires.
  stop rule    opt-in `stop_rule: {patience: 3, min_delta: 0.0}`, checked after each held-out evaluation: stop when the
               held-out pass@1 has not risen above its best by more than min_delta for `patience` evaluations, or when
               the held-out pass@1 is lower than `patience` evaluations ago while the train reward rose (the 15 Nov E1
               memorisation signature).

Frontier options (each off unless its sub-block is set; true = defaults):
  selection    `learnability` ranks drawable prompts by posterior expected learnability 1 - (a)_G/(a+b)_G -
               (b)_G/(a+b)_G under a Beta(a, b) posterior of the plain prompt's pass rate (ThinkPrior, arXiv 2609.09075,
               Eq. 3 and 7). Default `least_visited` is the order above.
  priors       {file, kappa: 4, eps0: 0.001}: JSONL of {id, pass_rate, k, source} from an anchor model seeds
               a = kappa phi + eps0, b = kappa (1 - phi) + eps0 (ThinkPrior Eq. 6) before the first visit.
  pre_filter   {target_zero_var: 0.25, easy_share: 1/3, p_init: 0.5, p_min: 0.05, step: 0.01}: GRESO (arXiv
               2506.02177) skips a candidate before rollout with probability 1 - p_e^z, z = its consecutive zero-variance
               visits, p_e per class (all-pass easy, all-fail hard) adapted once per step toward the class's share of
               target_zero_var (Alg. 1). Skipped prompts fill a draw only when too few others are left.
  budget       {n_low: 2, n_up: 32}: Knapsack RL (arXiv 2509.25849) splits each draw's len x k rollouts by value
               (1 - p^N - (1 - p)^N) p (1 - p)^2 with p the last window's pass rate; unvisited prompts keep k, p = 1 gets
               n_low, spare budget goes to p = 0 prompts first. The paper's n_up is 128; 32 keeps CPU and memory small.
  hints        {file, template, fractions: [0.5, 0.25], anneal_at: 0.5, share: 0.25, max_hint_draws: 4}: QuestA
               (arXiv 2507.13266) / POPE (arXiv 2601.18779). Up to `share` of each draw goes to parked prompts that have
               a human-written hint (file: JSONL {id, hint, provenance: {author_type: human, source}}); the prompt is
               the team-written template with {statement} and {hint} (the first fraction of the hint, cut at a line
               end). The model's own completion is trained and scored as usual; hint text is prompt context only.
               A hinted pass rate >= anneal_at moves the prompt to the next fraction, then back to plain drawing.
               Hinted visits never change the plain prompt's statistics. Held-out prompts are never hinted.

Draws are a function of (seed, step, round) and the pool state only: a key from sha256, not a random stream, so no run
generator is consumed and a resumed run draws what the uninterrupted run drew. Within a draw the least-visited prompts
come first, so the run walks the whole pool before it repeats a prompt. state_dict() holds integers and strings only
(exact round trip, stable hash for native_gpu/compare_states.py).
"""
from __future__ import annotations

import hashlib
import json
import math

STATUSES = ("fresh", "active", "retired_easy", "parked_hard")
DRAWABLE = ("fresh", "active")
HISTORY_STEPS = 5          # steps of (drawn, mixed) counts behind the adaptive oversample factor
STATE_VERSION = 3          # 2: training draws counted apart from visits; 3: Beta posterior, tie runs, hints

DEFAULTS = {
    "mixed_groups_per_step": 16, "oversample": 2.0, "max_oversample": 4.0, "adaptive": True,
    "scan_n": 512, "scan_k": None, "min_mixed_share": 0.05, "max_truncated": None,
    "retire_pass": 0.9, "retire_min_visits": 2, "window": 3, "park_after": 2, "truncated_majority": 0.5,
    "recheck_every": 50, "recheck_n": 16, "k_hard": 32,
    "max_visits_per_prompt": 4, "max_refill_rounds": 0, "max_empty_steps": 3,
    "cohort_n": 64, "stop_rule": None,
    "selection": "least_visited", "priors": None, "pre_filter": None, "budget": None, "hints": None,
}
STOP_DEFAULTS = {"patience": 3, "min_delta": 0.0}
# frontier sub-blocks, all off unless set (true = these defaults); sources in the module docstring
PRIORS_DEFAULTS = {"file": None, "kappa": 4.0, "eps0": 1e-3}                       # ThinkPrior Eq. 6
PRE_FILTER_DEFAULTS = {"target_zero_var": 0.25, "easy_share": 1 / 3, "p_init": 0.5, "p_min": 0.05, "step": 0.01}  # GRESO App. E
BUDGET_DEFAULTS = {"n_low": 2, "n_up": 32}                                          # Knapsack RL Eq. 5 (paper: 2 and 128)
HINTS_DEFAULTS = {"file": None, "template": None, "fractions": [0.5, 0.25], "anneal_at": 0.5, "share": 0.25,
                  "max_hint_draws": 4}                                              # QuestA two-stage 50% -> 25%
SELECTIONS = ("least_visited", "learnability")


class PromptPoolConfigError(ValueError):
    pass


def _int(name, v, lo):
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise PromptPoolConfigError(f"train.prompt_sampler.{name} must be an integer >= {lo}, not {v!r}")
    return v


def _num(name, v, lo, hi=None, lo_open=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise PromptPoolConfigError(f"train.prompt_sampler.{name} must be a finite number, not {v!r}")
    if (v <= lo if lo_open else v < lo) or (hi is not None and v > hi):
        raise PromptPoolConfigError(f"train.prompt_sampler.{name} must be in {'(' if lo_open else '['}{lo}, {hi if hi is not None else 'inf'}], not {v!r}")
    return float(v)


def resolve_config(block, k: int) -> dict:
    """The block with every default filled in (this is what the state identity records), or PromptPoolConfigError."""
    if block is True:
        block = {}
    if not isinstance(block, dict):
        raise PromptPoolConfigError("train.prompt_sampler must be a mapping (or true for the defaults)")
    unknown = sorted(set(block) - set(DEFAULTS))
    if unknown:
        raise PromptPoolConfigError(f"unknown train.prompt_sampler keys {unknown}")
    c = {**DEFAULTS, **block}
    for name in ("mixed_groups_per_step", "scan_n", "window", "park_after", "recheck_every", "recheck_n", "max_visits_per_prompt",
                 "max_empty_steps"):
        _int(name, c[name], 1)
    _int("retire_min_visits", c["retire_min_visits"], 1)
    if c["retire_min_visits"] > c["window"]:
        raise PromptPoolConfigError("train.prompt_sampler.retire_min_visits must not be above window (no prompt could retire)")
    for name in ("k_hard",):
        _int(name, c[name], 2)
    _int("max_refill_rounds", c["max_refill_rounds"], 0)
    _int("cohort_n", c["cohort_n"], 0)
    c["scan_k"] = _int("scan_k", c["scan_k"], 2) if c["scan_k"] is not None else int(k)
    c["oversample"] = _num("oversample", c["oversample"], 1.0)
    c["max_oversample"] = _num("max_oversample", c["max_oversample"], 1.0)
    if c["oversample"] > c["max_oversample"]:
        raise PromptPoolConfigError("train.prompt_sampler.oversample must not be above max_oversample")
    if not isinstance(c["adaptive"], bool):
        raise PromptPoolConfigError("train.prompt_sampler.adaptive must be true or false")
    c["min_mixed_share"] = _num("min_mixed_share", c["min_mixed_share"], 0.0, 1.0)
    if c["max_truncated"] is not None:
        c["max_truncated"] = _num("max_truncated", c["max_truncated"], 0.0, 1.0, lo_open=True)
    c["retire_pass"] = _num("retire_pass", c["retire_pass"], 0.0, 1.0, lo_open=True)
    c["truncated_majority"] = _num("truncated_majority", c["truncated_majority"], 0.0, 1.0)
    if c["stop_rule"] is not None:
        s = {} if c["stop_rule"] is True else c["stop_rule"]
        if not isinstance(s, dict) or set(s) - set(STOP_DEFAULTS):
            raise PromptPoolConfigError(f"train.prompt_sampler.stop_rule must be a mapping with keys {sorted(STOP_DEFAULTS)}")
        s = {**STOP_DEFAULTS, **s}
        _int("stop_rule.patience", s["patience"], 1)
        s["min_delta"] = _num("stop_rule.min_delta", s["min_delta"], 0.0)
        c["stop_rule"] = s
    if c["selection"] not in SELECTIONS:
        raise PromptPoolConfigError(f"train.prompt_sampler.selection must be one of {SELECTIONS}, not {c['selection']!r}")
    c["priors"] = _sub("priors", c["priors"], PRIORS_DEFAULTS)
    if c["priors"] is not None:
        if not isinstance(c["priors"]["file"], str) or not c["priors"]["file"]:
            raise PromptPoolConfigError("train.prompt_sampler.priors.file must name a JSONL file of anchor pass rates")
        c["priors"]["kappa"] = _num("priors.kappa", c["priors"]["kappa"], 0.0, lo_open=True)
        c["priors"]["eps0"] = _num("priors.eps0", c["priors"]["eps0"], 0.0, lo_open=True)
    c["pre_filter"] = _sub("pre_filter", c["pre_filter"], PRE_FILTER_DEFAULTS)
    if c["pre_filter"] is not None:
        f = c["pre_filter"]
        for name in ("target_zero_var", "easy_share", "p_init", "p_min", "step"):
            f[name] = _num(f"pre_filter.{name}", f[name], 0.0, 1.0, lo_open=True)
        if f["p_min"] > f["p_init"]:
            raise PromptPoolConfigError("train.prompt_sampler.pre_filter.p_min must not be above p_init")
    c["budget"] = _sub("budget", c["budget"], BUDGET_DEFAULTS)
    if c["budget"] is not None:
        _int("budget.n_low", c["budget"]["n_low"], 2)
        _int("budget.n_up", c["budget"]["n_up"], 2)
        if not c["budget"]["n_low"] <= int(k) < c["budget"]["n_up"]:
            raise PromptPoolConfigError(f"train.prompt_sampler.budget needs n_low <= k ({k}) < n_up: with n_up = k a draw's "
                                        "len x k rollouts can only be split k each, so the budget would change nothing")
    c["hints"] = _sub("hints", c["hints"], HINTS_DEFAULTS)
    if c["hints"] is not None:
        h = c["hints"]
        for name in ("file", "template"):
            if not isinstance(h[name], str) or not h[name]:
                raise PromptPoolConfigError(f"train.prompt_sampler.hints.{name} must name a file: hint text and the hint "
                                            "template must be written by people (3 Nov rule), so there is no default")
        fr = h["fractions"]
        if (not isinstance(fr, list) or not fr or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in fr)
                or any(not 0.0 < x <= 1.0 for x in fr) or any(a <= b for a, b in zip(fr, fr[1:]))):
            raise PromptPoolConfigError("train.prompt_sampler.hints.fractions must be a strictly falling list in (0, 1]")
        h["fractions"] = [float(x) for x in fr]
        h["anneal_at"] = _num("hints.anneal_at", h["anneal_at"], 0.0, 1.0, lo_open=True)
        h["share"] = _num("hints.share", h["share"], 0.0, 1.0, lo_open=True)
        _int("hints.max_hint_draws", h["max_hint_draws"], 1)
    return c


def _sub(name: str, v, defaults: dict):
    """A frontier sub-block: None/false = off, true = defaults, a mapping = defaults overridden (unknown keys refused)."""
    if v is None or v is False:
        return None
    if v is True:
        v = {}
    if not isinstance(v, dict):
        raise PromptPoolConfigError(f"train.prompt_sampler.{name} must be a mapping or true")
    unknown = sorted(set(v) - set(defaults))
    if unknown:
        raise PromptPoolConfigError(f"unknown train.prompt_sampler.{name} keys {unknown}")
    return {**defaults, **v}


def check_combination(cfg: dict, *, sampler_kind: str, route_replay: bool, screen, rescreen_every=None) -> None:
    """Refusals that depend on the rest of the train block, before any model is built."""
    if screen:
        raise PromptPoolConfigError("train.screen and train.prompt_sampler are two ways to choose training prompts: set one")
    if rescreen_every:  # #2194's online re-screen replaces task.train, whose indices the pool holds
        raise PromptPoolConfigError("train.rescreen_every and train.prompt_sampler both choose training prompts during the "
                                    "run (the re-screen replaces task.train, which the pool indexes): set one")
    if cfg.get("budget") is not None and sampler_kind == "quant" and route_replay:
        raise PromptPoolConfigError(
            "train.prompt_sampler.budget is not supported with sampler quant and route_replay: groups of different sizes "
            "are sampled in one call per size, and the copy's routes are recorded for ONE sample call per step")
    if cfg["max_refill_rounds"] > 0 and sampler_kind == "quant" and route_replay:
        raise PromptPoolConfigError(
            "train.prompt_sampler.max_refill_rounds > 0 is not supported with sampler quant and route_replay: the copy's "
            "routes are recorded for ONE sample call per step (train.py record_copy). Use max_refill_rounds 0 until "
            "route replay merges the route records of several rounds")


def _key(seed: int, purpose: str, step: int, round_: int, idx: int) -> bytes:
    return hashlib.sha256(f"{seed}:{purpose}:{step}:{round_}:{idx}".encode()).digest()[:8]


def _uniform(seed: int, purpose: str, step: int, round_: int, idx: int) -> float:
    """A uniform number in [0, 1) that depends on its arguments only (no random stream is consumed)."""
    return int.from_bytes(_key(seed, purpose, step, round_, idx), "big") / 2.0 ** 64


def derived_seed(seed: int, purpose: str, step: int) -> int:
    """A generator seed for an extra sampling call (scan, re-check) that depends on (seed, purpose, step) only."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{purpose}:{step}".encode()).digest()[:7], "big")


class PromptPool:
    """Per-prompt state over every trainable prompt of the task, by its index in task.train (ids name them in logs)."""

    def __init__(self, ids: list[str], cfg: dict, seed: int):
        if len(set(ids)) != len(ids):
            raise ValueError("prompt pool ids must be unique")
        self.ids, self.cfg, self.seed = [str(i) for i in ids], dict(cfg), int(seed)
        n = len(self.ids)
        self.visits, self.samples, self.passes = [0] * n, [0] * n, [0] * n
        self.truncated, self.trained, self.last_step = [0] * n, [0] * n, [-1] * n
        self.draws = [0] * n                          # training draws only: what max_visits_per_prompt caps
        self.status = ["fresh"] * n
        self.recent: list[list[list[int]]] = [[] for _ in range(n)]
        self.history: list[list[int]] = []          # [drawn, mixed] of recent steps (and the scan)
        self.first_visit_all_pass: list[int] = []
        self.empty_steps = 0
        # Beta(alpha, beta) posterior of the plain prompt's pass rate (ThinkPrior Eq. 6-7); Beta(1, 1) without priors
        self.alpha, self.beta = [1.0] * n, [1.0] * n
        # GRESO: consecutive zero-variance visits (z) and their class, and the per-class exploration probabilities
        self.zrun, self.zkind = [0] * n, [""] * n
        pf = self.cfg.get("pre_filter")
        self.p_explore = {"easy": pf["p_init"], "hard": pf["p_init"]} if pf else {}
        self.prefilter_skipped = 0
        # hints (QuestA): level into hints.fractions, hinted training draws, hinted samples and passes
        self.hint_level, self.hint_draws = [0] * n, [0] * n
        self.hint_samples, self.hint_passes = [0] * n, [0] * n
        self.has_hint = [False] * n

    # -- identity and state -------------------------------------------------------------------------------------
    def identity_sha256(self) -> str:
        """Membership, order and configuration of the pool: what a resumed run must share. Not the per-prompt counters."""
        return hashlib.sha256(json.dumps({"ids": self.ids, "cfg": self.cfg, "seed": self.seed}, sort_keys=True).encode()).hexdigest()

    def state_dict(self) -> dict:
        return {"version": STATE_VERSION, "identity_sha256": self.identity_sha256(), "visits": list(self.visits),
                "draws": list(self.draws),
                "samples": list(self.samples), "passes": list(self.passes), "truncated": list(self.truncated),
                "trained": list(self.trained), "last_step": list(self.last_step), "status": list(self.status),
                "recent": [[list(v) for v in r] for r in self.recent], "history": [list(h) for h in self.history],
                "first_visit_all_pass": list(self.first_visit_all_pass), "empty_steps": self.empty_steps,
                "alpha": list(self.alpha), "beta": list(self.beta), "zrun": list(self.zrun), "zkind": list(self.zkind),
                "p_explore": dict(self.p_explore), "prefilter_skipped": self.prefilter_skipped,
                "hint_level": list(self.hint_level), "hint_draws": list(self.hint_draws),
                "hint_samples": list(self.hint_samples), "hint_passes": list(self.hint_passes),
                "has_hint": list(self.has_hint)}

    def load_state_dict(self, st: dict) -> None:
        if st.get("version") != STATE_VERSION or st.get("identity_sha256") != self.identity_sha256():
            raise ValueError("the saved prompt pool belongs to another pool (ids, order, configuration or seed differ)")
        n = len(self.ids)
        for key in ("alpha", "beta", "zrun", "zkind", "hint_level", "hint_draws", "hint_samples", "hint_passes", "has_hint",
                    "visits", "draws", "samples", "passes", "truncated", "trained", "last_step", "status", "recent"):
            if len(st[key]) != n:
                raise ValueError(f"saved prompt pool {key} has {len(st[key])} entries, the pool has {n}")
        self.visits, self.samples, self.passes = list(st["visits"]), list(st["samples"]), list(st["passes"])
        self.truncated, self.trained, self.last_step = list(st["truncated"]), list(st["trained"]), list(st["last_step"])
        self.draws = list(st["draws"])
        self.status = list(st["status"])
        self.recent = [[list(v) for v in r] for r in st["recent"]]
        self.history = [list(h) for h in st["history"]]
        self.first_visit_all_pass = list(st["first_visit_all_pass"])
        self.empty_steps = int(st["empty_steps"])
        self.alpha, self.beta = [float(x) for x in st["alpha"]], [float(x) for x in st["beta"]]
        self.zrun, self.zkind = list(st["zrun"]), list(st["zkind"])
        self.p_explore = {k_: float(v) for k_, v in st["p_explore"].items()}
        self.prefilter_skipped = int(st["prefilter_skipped"])
        self.hint_level, self.hint_draws = list(st["hint_level"]), list(st["hint_draws"])
        self.hint_samples, self.hint_passes = list(st["hint_samples"]), list(st["hint_passes"])
        self.has_hint = list(st["has_hint"])

    def state_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.state_dict(), sort_keys=True).encode()).hexdigest()

    # -- drawing ------------------------------------------------------------------------------------------------
    def eligible(self) -> list[int]:
        cap = self.cfg["max_visits_per_prompt"]
        return [i for i, s in enumerate(self.status) if s in DRAWABLE and self.draws[i] < cap]

    def _order(self, cand: list[int], purpose: str, step: int, round_: int, by) -> list[int]:
        return sorted(cand, key=lambda i: (by(i), _key(self.seed, purpose, step, round_, i)))

    def _rank(self, i: int):
        """Draw order key: fewest training draws first (least_visited), or the highest posterior expected
        learnability first (ThinkPrior Eq. 3, `selection: learnability`)."""
        if self.cfg["selection"] == "learnability":
            return -self.learnability(i)
        return self.visits[i]

    def draw(self, step: int, round_: int, n: int, exclude=()) -> list[int]:
        """Up to n drawable prompts in rank order, ties in a seeded order of (step, round). With pre_filter, each
        candidate is skipped with GRESO's probability 1 - p_e^z before it is sampled; skipped prompts fill the draw
        only when too few others are left."""
        skip = set(exclude)
        cand = self._order([i for i in self.eligible() if i not in skip], "draw", step, round_, self._rank)
        if self.cfg.get("pre_filter") is None:
            return cand[:max(0, n)]
        kept, skipped = [], []
        for i in cand:
            if len(kept) >= n:
                break
            (skipped if _uniform(self.seed, "prefilter", step, round_, i) < self.skip_probability(i) else kept).append(i)
        self.prefilter_skipped += len(skipped)
        return (kept + skipped)[:max(0, n)]

    def draw_scan(self, n: int) -> list[int]:
        return self._order(self.eligible(), "scan", 0, 0, self._rank)[:max(0, n)]

    # -- ThinkPrior: Beta posterior and expected learnability -------------------------------------------------------
    def set_priors(self, rates: dict[int, float]) -> None:
        """alpha = kappa * phi + eps0, beta = kappa * (1 - phi) + eps0 for prompts with an anchor pass rate phi
        (ThinkPrior Eq. 6); other prompts keep Beta(1, 1). Only before the first visit."""
        pr = self.cfg["priors"]
        if any(self.visits):
            raise ValueError("priors seed the pool before any visit")
        for i, phi in rates.items():
            self.alpha[i] = pr["kappa"] * phi + pr["eps0"]
            self.beta[i] = pr["kappa"] * (1.0 - phi) + pr["eps0"]

    def learnability(self, i: int, g: int | None = None) -> float:
        """Posterior expected P(a group of g samples is mixed): 1 - (a)_g/(a+b)_g - (b)_g/(a+b)_g (ThinkPrior Eq. 3),
        with rising factorials through lgamma."""
        g = int(g or self.cfg["scan_k"])
        a, b = self.alpha[i], self.beta[i]
        lab = math.lgamma(a + b + g) - math.lgamma(a + b)
        return 1.0 - math.exp(math.lgamma(a + g) - math.lgamma(a) - lab) - math.exp(math.lgamma(b + g) - math.lgamma(b) - lab)

    def mean_pass(self, i: int) -> float:
        return self.alpha[i] / (self.alpha[i] + self.beta[i])

    # -- GRESO: pre-rollout skip probability ------------------------------------------------------------------------
    def skip_probability(self, i: int) -> float:
        """p_f = 1 - p_e^z (GRESO Eq. 3): z consecutive zero-variance visits, p_e of the prompt's class."""
        if not self.zrun[i] or not self.p_explore:
            return 0.0
        return 1.0 - self.p_explore[self.zkind[i]] ** self.zrun[i]

    def note_zero_variance(self, n_total: int, n_easy: int, n_hard: int) -> None:
        """GRESO Alg. 1 lines 14-18, once per step: a class whose zero-variance share is at or above its target
        lowers its exploration probability by `step` (more skipping), else raises it; floor p_min, ceiling 1."""
        f = self.cfg.get("pre_filter")
        if f is None or n_total <= 0:
            return
        targets = {"easy": f["target_zero_var"] * f["easy_share"], "hard": f["target_zero_var"] * (1 - f["easy_share"])}
        for cls, n_ in (("easy", n_easy), ("hard", n_hard)):
            d = -f["step"] if n_ / n_total >= targets[cls] else f["step"]
            self.p_explore[cls] = round(min(1.0, max(f["p_min"], self.p_explore[cls] + d)), 12)

    # -- Knapsack RL: per-prompt rollout budget ---------------------------------------------------------------------
    def allocate(self, idx: list[int], k: int) -> list[int]:
        """Rollouts per prompt for one draw, total len(idx) * k (Knapsack RL Eq. 5). Value V(N, p) = (1 - p^N -
        (1 - p)^N) p (1 - p)^2; V is concave in N, so adding one rollout at a time to the largest marginal gain is
        optimal. p is the last window's pass rate (the paper's previous-epoch estimate). Unvisited prompts keep k
        (the paper's homogeneous first epoch). p = 1 gets n_low; budget no mixed prompt can use goes to p = 0
        prompts round robin (the paper's fallback for extremely hard tasks), then to the rest, up to n_up."""
        b = self.cfg["budget"]
        lo, up = b["n_low"], b["n_up"]
        n = [0] * len(idx)
        p_hat = []
        for j, i in enumerate(idx):
            rs = sum(v[0] for v in self.recent[i])
            p_hat.append(None if not rs else sum(v[1] for v in self.recent[i]) / rs)
            n[j] = k if p_hat[j] is None else lo
        left = len(idx) * k - sum(n)

        def value(m, p):
            return (1.0 - p ** m - (1.0 - p) ** m) * p * (1.0 - p) ** 2

        while left > 0:
            best, gain = None, 0.0
            for j, p in enumerate(p_hat):
                if p is None or n[j] >= up or p in (0.0, 1.0):
                    continue
                g_ = value(n[j] + 1, p) - value(n[j], p)
                if g_ > gain + 1e-15:
                    best, gain = j, g_
            if best is None:
                break
            n[best] += 1
            left -= 1
        for pool_ in ([j for j, p in enumerate(p_hat) if p == 0.0], list(range(len(idx)))):
            while left > 0 and any(n[j] < up for j in pool_):
                for j in pool_:
                    if left > 0 and n[j] < up:
                        n[j] += 1
                        left -= 1
        return n

    # -- hints (QuestA / POPE) ------------------------------------------------------------------------------------
    def hint_eligible(self) -> list[int]:
        """Parked (no-pass) prompts with a human-written hint left: a level below len(fractions) and draws under the cap."""
        h = self.cfg["hints"]
        return [i for i, s in enumerate(self.status) if s == "parked_hard" and self.has_hint[i]
                and self.hint_level[i] < len(h["fractions"]) and self.hint_draws[i] < h["max_hint_draws"]]

    def draw_hints(self, step: int, round_: int, n: int) -> list[int]:
        return self._order(self.hint_eligible(), "hint", step, round_, lambda i: self.hint_draws[i])[:max(0, n)]

    def hint_fraction(self, i: int) -> float:
        return self.cfg["hints"]["fractions"][self.hint_level[i]]

    def record_hint(self, i: int, step: int, samples: int, passes: int) -> list[str]:
        """One hinted training draw. It does not touch the plain prompt's statistics (a hinted pass is not a plain
        pass). At a pass rate >= anneal_at the hint shrinks to the next fraction; past the last fraction the prompt is
        active again and is drawn plain (QuestA's 50% -> 25% stages, per prompt)."""
        h, ev = self.cfg["hints"], []
        if not 0 <= passes <= samples:
            raise ValueError(f"impossible hinted visit: {samples} samples, {passes} passes")
        self.hint_draws[i] += 1
        self.hint_samples[i] += samples
        self.hint_passes[i] += passes
        self.last_step[i] = step
        if samples and passes / samples >= h["anneal_at"]:
            self.hint_level[i] += 1
            ev.append("hint_annealed")
            if self.hint_level[i] >= len(h["fractions"]):
                self.status[i] = "active"
                self.recent[i] = []          # the plain prompt is judged again from its next plain visits
                ev.append("hint_graduated")
        return ev

    def recheck_due(self, step: int) -> bool:
        return step % self.cfg["recheck_every"] == 0

    def draw_recheck(self, step: int) -> list[int]:
        """Parked prompts under the cap, the longest-unseen first."""
        cap = self.cfg["max_visits_per_prompt"]
        cand = [i for i, s in enumerate(self.status) if s == "parked_hard" and self.draws[i] < cap]
        return self._order(cand, "recheck", step, 0, lambda i: self.last_step[i])[:self.cfg["recheck_n"]]

    def oversample_factor(self) -> float:
        c = self.cfg
        if not c["adaptive"]:
            return c["oversample"]
        drawn = sum(h[0] for h in self.history)
        mixed = sum(h[1] for h in self.history)
        share = (mixed + 1) / (drawn + c["oversample"])   # prior: one mixed group in `oversample` draws
        return min(c["max_oversample"], max(1.0, 1.0 / share))

    def n_to_draw(self, target: int | None = None) -> int:
        target = self.cfg["mixed_groups_per_step"] if target is None else target
        return max(1, math.ceil(round(target * self.oversample_factor(), 6)))

    # -- recording ----------------------------------------------------------------------------------------------
    def record(self, i: int, step: int, samples: int, passes: int, truncated_fails: int, kind: str = "train") -> list[str]:
        """One scored visit of prompt i; kind is train (a training draw), scan or recheck. Only train counts toward the
        cap. Returns the events it caused (first_visit_all_pass, retired_easy, parked_hard, reactivated)."""
        c, ev = self.cfg, []
        if kind not in ("train", "scan", "recheck"):
            raise ValueError(f"unknown visit kind {kind!r}")
        if not 0 <= passes <= samples or not 0 <= truncated_fails <= samples - passes:
            raise ValueError(f"impossible visit: {samples} samples, {passes} passes, {truncated_fails} truncated fails")
        self.visits[i] += 1
        if kind == "train":
            self.draws[i] += 1
        self.samples[i] += samples
        self.passes[i] += passes
        self.truncated[i] += truncated_fails
        self.last_step[i] = step
        self.recent[i] = (self.recent[i] + [[samples, passes, truncated_fails]])[-c["window"]:]
        self.alpha[i] += passes                    # ThinkPrior Eq. 7: plain samples of the plain prompt only
        self.beta[i] += samples - passes
        if kind != "recheck":                      # GRESO traces the training-size rollouts
            if samples and passes in (0, samples):
                cls = "easy" if passes == samples else "hard"
                self.zrun[i] = self.zrun[i] + 1 if self.zkind[i] == cls else 1
                self.zkind[i] = cls
            else:
                self.zrun[i], self.zkind[i] = 0, ""
        if self.visits[i] == 1 and samples and passes == samples:
            self.first_visit_all_pass.append(i)
            ev.append("first_visit_all_pass")
        if self.status[i] == "parked_hard":   # a re-check: any pass brings it back
            if passes > 0:
                self.status[i] = "active"
                ev.append("reactivated")
            return ev
        if self.status[i] == "retired_easy":
            return ev
        self.status[i] = "active"
        rs = sum(v[0] for v in self.recent[i])
        rp = sum(v[1] for v in self.recent[i])
        if len(self.recent[i]) >= c["retire_min_visits"] and rs and rp / rs >= c["retire_pass"]:
            self.status[i] = "retired_easy"
            ev.append("retired_easy")
        elif self.passes[i] == 0 and self.visits[i] >= c["park_after"]:
            fails = self.samples[i]
            if not (fails and self.truncated[i] / fails > c["truncated_majority"]):
                self.status[i] = "parked_hard"
                ev.append("parked_hard")
        return ev

    def mark_trained(self, i: int) -> None:
        self.trained[i] += 1

    def note_draws(self, drawn: int, mixed: int) -> None:
        self.history = (self.history + [[int(drawn), int(mixed)]])[-HISTORY_STEPS:]

    def note_step(self, kept: int) -> None:
        self.empty_steps = 0 if kept else self.empty_steps + 1

    def counts(self) -> dict:
        cap = self.cfg["max_visits_per_prompt"]
        out = {s: self.status.count(s) for s in STATUSES}
        out["capped"] = sum(1 for d in self.draws if d >= cap)
        out["eligible"] = len(self.eligible())
        out["visited"] = sum(1 for v in self.visits if v)
        if self.cfg.get("hints") is not None:
            out["hint_eligible"] = len(self.hint_eligible())
        return out

    def summary(self) -> dict:
        return {"prompts": len(self.ids), **self.counts(), "visits": sum(self.visits), "training_draws": sum(self.draws), "samples": sum(self.samples),
                "passes": sum(self.passes), "truncated_fails": sum(self.truncated), "trained_groups": sum(self.trained),
                "max_trained_per_prompt": max(self.trained, default=0),
                "first_visit_all_pass": [self.ids[i] for i in self.first_visit_all_pass],
                **({"prefilter_skipped": self.prefilter_skipped, "p_explore": dict(self.p_explore)} if self.p_explore else {}),
                **({"hint_draws": sum(self.hint_draws), "hint_samples": sum(self.hint_samples), "hint_passes": sum(self.hint_passes),
                    "hint_graduated": sum(1 for i, lv in enumerate(self.hint_level)
                                          if self.has_hint[i] and lv >= len(self.cfg["hints"]["fractions"]))}
                   if self.cfg.get("hints") is not None else {})}


def stop_rule_check(heldout_curve, train_reward: dict, rule: dict | None) -> str | None:
    """The stop rule over the held-out evaluations so far (step 0 first) and the train reward per step. None: go on."""
    if not rule:
        return None
    evals = sorted(dict((int(s), float(v)) for s, v in heldout_curve).items())
    p, d = int(rule["patience"]), float(rule["min_delta"])
    if len(evals) < p + 1:
        return None
    best, since = evals[0][1], 0
    for _, v in evals[1:]:
        if v > best + d:
            best, since = v, 0
        else:
            since += 1
    if since >= p:
        return f"plateau: held-out pass@1 has not risen above {best:.4g} + {d:g} for {p} evaluations (step {evals[-1][0]})"

    def mean_between(a, b):
        xs = [train_reward[s] for s in train_reward if a < s <= b]
        return sum(xs) / len(xs) if xs else None
    (s0, h0), (s1, _), (s2, _), (s3, h3) = evals[-p - 1], evals[-p], evals[-2], evals[-1]
    first, last = mean_between(s0, s1), mean_between(s2, s3)
    if first is not None and last is not None and h3 < h0 and last > first:
        return (f"memorisation: held-out pass@1 fell from {h0:.4g} (step {s0}) to {h3:.4g} (step {s3}) while the train "
                f"reward rose from {first:.4g} to {last:.4g}")
    return None


# -- files: anchor priors (ThinkPrior) and human-written hints (QuestA / POPE) -----------------------------------------
def _jsonl(path) -> list[dict]:
    rows = []
    for n_, line in enumerate(open(path, encoding="utf-8"), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {n_}: not JSON ({exc})") from None
    return rows


def load_priors(path, ids: list[str]) -> dict[int, float]:
    """Anchor pass rates for pool prompts: rows {id, pass_rate, k, source}. Ids outside the pool are ignored (a priors
    file may cover the held-out split too, which is never drawn). A row needs a source (the anchor model and run)."""
    at = {x: j for j, x in enumerate(ids)}
    out = {}
    for r in _jsonl(path):
        if not isinstance(r.get("source"), str) or not r["source"]:
            raise ValueError(f"priors row {r.get('id')!r} has no source (which anchor model and run measured it)")
        p_ = r.get("pass_rate")
        if isinstance(p_, bool) or not isinstance(p_, (int, float)) or not 0.0 <= p_ <= 1.0:
            raise ValueError(f"priors row {r.get('id')!r}: pass_rate must be in [0, 1], not {p_!r}")
        if str(r.get("id")) in at:
            if at[str(r["id"])] in out:
                raise ValueError(f"priors file names {r['id']!r} twice")
            out[at[str(r["id"])]] = float(p_)
    return out


def cut_hint(text: str, fraction: float) -> str:
    """The first `fraction` of a hint, cut back to the last line end inside it (a whole step, as in QuestA's partial
    solution) when there is one, else at the character count."""
    n_ = max(1, math.ceil(len(text) * fraction))
    head = text[:n_]
    if n_ < len(text) and "\n" in head:
        head = head[:head.rindex("\n") + 1]
    return head


def hint_builder(hcfg: dict, task, pool: "PromptPool"):
    """Load the hints and the team-written template; mark which prompts have a usable hint; return
    hint_prompt(i) -> prompt ids for prompt i at its current fraction (cached). A hint row must say a person wrote
    it: provenance {author_type: human, source}. The template must hold {statement} and {hint}. A hinted prompt
    longer than the longest train prompt is not used at that fraction (the pool's context budget admitted only those)."""
    if not hasattr(task, "train_text") or not hasattr(task, "encode_variant"):
        raise ValueError("train.prompt_sampler.hints needs a text task (stdio, math, code_tasks): this task has no prompt text")
    template = open(hcfg["template"], encoding="utf-8").read()
    if "{statement}" not in template or "{hint}" not in template:
        raise ValueError("the hint template must contain {statement} and {hint}")
    at = {x: j for j, x in enumerate(pool.ids)}
    hints: dict[int, str] = {}
    for r in _jsonl(hcfg["file"]):
        prov = r.get("provenance") or {}
        if prov.get("author_type") != "human" or not prov.get("source"):
            raise ValueError(f"hint {r.get('id')!r}: provenance must be {{author_type: human, source: ...}}; model-written "
                             "hints may not become RL prompt text (3 Nov rule, #1305)")
        if not isinstance(r.get("hint"), str) or not r["hint"].strip():
            raise ValueError(f"hint {r.get('id')!r} is empty")
        if str(r.get("id")) in at:
            hints[at[str(r["id"])]] = r["hint"]
    limit = max((len(p) for p in task.train), default=0)
    cache: dict[tuple[int, int], list[int]] = {}

    def build(i: int, level: int) -> list[int] | None:
        if (i, level) not in cache:
            env_id, statement = task.train_text[i]
            text = template.replace("{statement}", statement).replace("{hint}", cut_hint(hints[i], hcfg["fractions"][level]))
            ids_ = task.encode_variant(env_id, text)
            cache[(i, level)] = ids_ if len(ids_) <= limit else None
        return cache[(i, level)]

    for i in hints:  # usable at the first fraction that fits; the levels above it are skipped
        lv = next((lv for lv in range(len(hcfg["fractions"])) if build(i, lv) is not None), None)
        if lv is not None:
            pool.has_hint[i] = True
            pool.hint_level[i] = max(pool.hint_level[i], lv)

    def hint_prompt(i: int) -> list[int]:
        ids_ = build(i, pool.hint_level[i])
        if ids_ is None:  # a later, shorter fraction always fits if an earlier one did
            raise RuntimeError(f"hinted prompt {pool.ids[i]!r} does not fit at level {pool.hint_level[i]}")
        return ids_

    return hint_prompt
