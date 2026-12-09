# Data A inputs for the Corpus composition section of the run report

**Date:** 9 Dec 2026
**For:** the owner of Corpus composition in Training Data: General Text and Code
**From:** Data A

This is an input note, not report text. It lists what Data A can evidence from the D6 mix experiments and from the first-stage caps.
Every number stays at its source file. Write `[number: waiting for TSAI]` in the report until TSAI approves it.
Corpus composition must use the executed queue, the committed manifests and the finish receipt. This note does not replace them.

## What the D6 experiments are

- Data A trained small proxy models on several mixes of the lanes, with more than one seed for each mix ([#1046](https://github.com/theschoolofai/era-v5-lab/pull/1046)).
- The Indic share was fixed in every mix. The experiments moved the other lanes.
- Each run was scored on Architecture's held-out set, with Evaluation's metric, and on Data A's own validation shards.
- A difference counted only if it was larger than the spread between seeds and its bootstrap interval excluded zero.
- The write-up is [the D6 write-up](../mix/d6_mix_v1.md). The code and the results are in `teams/01-data-a/mix/`.

## What they found

- The English share is the strongest lever, and a change in it moved several lanes at once.
- The code share has a well determined effect on code loss.
- More mathematics lowered the mathematics loss. More science, taken from English, did not lower the science loss, which followed the English loss. A check run that took it from code lowered it a little.
- No Indic lane passed the decision rule. A shift shared by all mixes explains the gap between seeds.
- A fitted mix was predicted to do best, and the check runs confirmed it only just, by the rule fixed before the runs.
- The fit fails its own test on some lanes of Data A's validation set. The report must say so.

## What they do not show

- The fitted mix is the mix that the proxy prefers. It is not the production mixture, and the production mixture was not changed.
- The experiments used shards from a sample of the early packs, with cross-language matching skipped. They did not use the streamed corpus.
- The proxy model and its token count are small. The results are evidence about that setting only.
- Any number from these findings is [number: waiting for TSAI] in the report. The values are in the summary, the best-mix section and the check-run section of the write-up.

## First-stage lane shares and caps

- TSAI set the lane shares of the first stage in the review of [#1406](https://github.com/theschoolofai/era-v5-lab/pull/1406). They are in [the first-stage caps note](../../02-data-b/supply/caps_1t_v1.md) and in `lane_shares_1t_v1.csv`.
- A source's cap is the smaller of its lane demand and a fixed number of reads of its supply. TSAI set the read limit.
- The caps decide the most that the first stage reads from each source. They do not decide what the run read. The executed record decides that.
- At the caps, the lanes with a shortfall are code-adjacent text, synthetic text and some Indic languages (Gujarati, Malayalam, Odia and Sanskrit). On the basis of #1433, which leaves out estimated rows, real code and synthetic code are also short. The sizes are [number: waiting for TSAI].
- Synthetic text has a zero cap and the lane is open. Restricted sources show their pack code only, and TSAI sets their caps.

## How #1406 and #1433 relate

- [#1433](https://github.com/theschoolofai/era-v5-lab/pull/1433) is Data A's supply-gap analysis. It reports gaps for a single read and for repeat reads, against quantified supply. The note is [the first-stage supply-gap note](../mix/first_1t_supply_gap.md).
- The caps note compares its caps with #1433 and says where they differ. The difference comes from sources that #1433 does not count as known supply.
- Use the same basis for every supply figure in the report, and say which basis it is.

## Open points for the section owner

- Supply figures are estimates before cleaning. They are not the tokens that the run wrote.
- Repeat reads follow from the caps. They are not duplicates found by matching. Deduplication, as the streamed run applies it, is in the Deduplication part of this section.
- Composition by lane and language needs the committed manifests, with denominators.
- Report stored data and data that the loader consumed as separate quantities.
- The caps note says that the global dedup drop list removes repeated documents. That is out of date after #1582, which switched MinHash off. Overlap between the web sources stays.
- The supply-gap note says that streamed dedup applies H1 and H2. That is also out of date after #1582.
