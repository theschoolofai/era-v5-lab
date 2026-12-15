# Run report: Post-training (first draft)

**Date:** 14 Dec 2026
**Owner of this section:** Post-training
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Post-training

Post-training is the team that tunes the model after pre-training. This section describes the work that the team has finished.

Deletion Tuning. This method adapts a model by removing some of its weights. The team ran the tests of its Deletion Tuning code on a CPU and on a GPU, and all of them passed (#1287).

Chat format. The Post-training and Tokenizer teams tested that a conversation stays the same after it is rendered, encoded, decoded and parsed. They used example conversations and the frozen p1536 tokenizer (#1345, #1365).

Data plan. The team planned separate sets for supervised fine-tuning, reinforcement learning prompts and small benchmarks. In the plan, each set has its own manifest, and only the evaluator opens the benchmark set (#1394).

Studies on public models. The team studied reinforcement learning on public models. It tested answers sampled from a quantized copy of the model, and the training of mixture-of-experts models (#1278, #1334). These studies make no claim about the lab's model.

Study on a lab checkpoint. The team compared fine-tuning methods on the checkpoint of the lab's second dry run (#1250).

[text: waiting for the main run. The tuning of the final model and its results go here]
