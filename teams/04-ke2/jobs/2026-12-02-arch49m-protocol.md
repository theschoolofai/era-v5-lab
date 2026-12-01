# Design task 4 follow-up: the shared MTP block at TSAI's protocol (PROPOSED, NOT REQUESTED)

PROPOSED, NOT REQUESTED. The free-GPU screen (`teams/04-ke2/arch49m.md`) found one clear win, the shared MTP block
(-0.029 and -0.040 bits per byte against base at 30M tokens, seeds 1234 and 1235). TSAI's ruling on #1098: "If it wins
clearly in that screen, bring it back and TSAI decides on a longer run." This is that request, written for TSAI to
decide on; nothing runs until TSAI says so.

```text
Team:            04-ke2
Owner:           dattatreyamanjunath
Question:        Does the shared MTP block (one dense block reused at 2 depths, main KAS head shared, weight 0.3) still
                 lower heldout_v1 bits per byte against base at the brief's protocol length, and what does it cost in
                 tokens/s and memory on the lab GPU in bf16?
Script:          teams/04-ke2/src/arch49m/screen_arch.py / run_arch.py (Team 5's train_week2.py, unchanged)
Config:          teams/05-architecture/configs/arms/ke2_arch49m/base.yaml (#1098's u49m), arms base and mtp, fold head
Runs:            base and mtp, seeds 1234 and 1235: 4 runs, 100M tokens each (12,207 steps of 8 x 1,024)
Inputs:          the same public stand-in text (sha256 557d6a1f...) or TSAI's staged bundle, TSAI's choice; heldout_v1
Precision:       bf16 on the lab GPU (the screen was fp32 on T4s)
Measures:        val/bpb and the three groups every 10M tokens, tokens/s, peak memory, optimizer share
Cost estimate:   on a T4 in fp32 a 30M-token base run took about 2.6 h and mtp about 3.9 h; at 100M tokens that is about
                 8.7 h and 13 h per run on a T4. The lab GPU in bf16 should be several times faster; TSAI to size it.
Expected result: none assumed.
```

If TSAI prefers to test MTP at equal compute instead of equal tokens (MTP ran at 0.61x to 0.64x of base's tokens/s),
the alternative is base at 1.6x the tokens of mtp, same wall time.
