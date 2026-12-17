# Run report: Post-training (first draft)

**Date:** 14 Dec 2026
**Owner of this section:** Post-training
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Post-training

Post-training is the team that tunes the model after pre-training. This section describes the work that the team has
finished.

**Deletion Tuning.** This method adapts a model by removing some of its weights. The team ran the tests of its Deletion
Tuning code on a CPU and on a GPU, and all of them passed ([#1287](https://github.com/theschoolofai/era-v5-lab/pull/1287)).

**Chat format.** The Post-training and Tokenizer teams tested that a conversation stays the same after it is rendered,
encoded, decoded and parsed. They used example conversations and the frozen p1536 tokenizer ([#1345](https://github.com/theschoolofai/era-v5-lab/pull/1345), [#1365](https://github.com/theschoolofai/era-v5-lab/pull/1365)).

**Data plan.** The team planned separate sets for supervised fine-tuning, reinforcement learning prompts and small
benchmarks. In the plan, each set has its own manifest, and only the evaluator opens the benchmark set ([#1394](https://github.com/theschoolofai/era-v5-lab/pull/1394)).

**Studies on public models.** The team studied reinforcement learning on public models. It tested answers sampled from
a quantized copy of the model, and the training of mixture-of-experts models ([#1278](https://github.com/theschoolofai/era-v5-lab/pull/1278), [#1334](https://github.com/theschoolofai/era-v5-lab/pull/1334)). These studies make
no claim about the lab's model.

**Study on a lab checkpoint.** The team compared fine-tuning methods on the checkpoint of the lab's second dry run
([#1250](https://github.com/theschoolofai/era-v5-lab/pull/1250)).

[text: waiting for the main run. The tuning of the final model and its results go here]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Post-training writes the section, or sends the text to Release.
2. Release edits for style only, and sends the edit back.
3. The Post-training lead gives an OK in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

The text is Post-training's draft in [#1914](https://github.com/theschoolofai/era-v5-lab/pull/1914) at `a17f0037`,
with the corrections from the reviews there. Release added only the bold part names and the full links.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Deletion Tuning | Post-training | [#1287](https://github.com/theschoolofai/era-v5-lab/pull/1287) | Post-training: yes ([OK on `c06859cc`](https://github.com/theschoolofai/era-v5-lab/pull/1982#issuecomment-7727596857)) |
| Chat format | Post-training, with Tokenizer | [#1345](https://github.com/theschoolofai/era-v5-lab/pull/1345), [#1365](https://github.com/theschoolofai/era-v5-lab/pull/1365) | Post-training: yes ([OK on `c06859cc`](https://github.com/theschoolofai/era-v5-lab/pull/1982#issuecomment-7727596857)). Tokenizer: yes ([approval of `ee884bd8`](https://github.com/theschoolofai/era-v5-lab/pull/1982#pullrequestreview-6330955752), same text) |
| Data plan | Post-training | [#1394](https://github.com/theschoolofai/era-v5-lab/pull/1394) | Post-training: yes ([OK on `c06859cc`](https://github.com/theschoolofai/era-v5-lab/pull/1982#issuecomment-7727596857)) |
| Studies on public models | Post-training | [#1278](https://github.com/theschoolofai/era-v5-lab/pull/1278), [#1334](https://github.com/theschoolofai/era-v5-lab/pull/1334) | Post-training: yes ([OK on `c06859cc`](https://github.com/theschoolofai/era-v5-lab/pull/1982#issuecomment-7727596857)) |
| Study on a lab checkpoint | Post-training | [#1250](https://github.com/theschoolofai/era-v5-lab/pull/1250) | Post-training: yes ([OK on `c06859cc`](https://github.com/theschoolofai/era-v5-lab/pull/1982#issuecomment-7727596857)) |

- [x] The text names teams only, and no person
- [x] The text states no model design detail
- [x] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [x] A team member commented on this pull request
- [ ] TSAI approved this pull request
