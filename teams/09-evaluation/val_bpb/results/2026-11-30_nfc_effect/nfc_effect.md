# Documents not in NFC, and what NFC would do to the bpb denominator

Stored bytes are metric_v1's denominator. NFC bytes are the same documents after unicodedata.normalize('NFC'). A pooled bpb with NFC bytes as the denominator would be stored/NFC times the reported one, so the relative change below is the size of the effect.

| pack | lane | docs | not NFC | stored bytes | NFC bytes | change | relative | top characters NFC changes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cadj-stackexchange | code-adjacent | 409 | 1 | 1,371,886 | 1,371,876 | -10 | -0.0007% | U+0327 COMBINING CEDILLA (joined with the character before) ×3; U+0303 COMBINING TILDE (joined with the character before) ×3; U+0301 COMBINING ACUTE ACCENT (joined with the character before) ×3 |
| code-python | code | 718 | 1 | 3,385,804 | 3,385,804 | +0 | +0.0000% | U+0340 COMBINING GRAVE TONE MARK ×8; U+033F COMBINING DOUBLE OVERLINE (joined with the character before) ×4; U+032C COMBINING CARON BELOW (joined with the character before) ×4 |
| ind-hi-indiccorp | indic | 1,094 | 143 | 787,772 | 788,687 | +915 | +0.1162% | U+095C DEVANAGARI LETTER DDDHA ×212; U+095D DEVANAGARI LETTER RHA ×51; U+095B DEVANAGARI LETTER ZA ×27 |
| ind-hi-sangraha-v | indic | 122 | 2 | 606,388 | 606,376 | -12 | -0.0020% | U+093C DEVANAGARI SIGN NUKTA (joined with the character before) ×4 |
| ind-mr-sangraha-v | indic | 127 | 53 | 740,318 | 739,736 | -582 | -0.0786% | U+093C DEVANAGARI SIGN NUKTA (joined with the character before) ×194 |
| math-finemath | math | 312 | 2 | 1,483,525 | 1,483,523 | -2 | -0.0001% | U+2126 OHM SIGN ×1; U+0304 COMBINING MACRON (joined with the character before) ×1 |
| sci-finepdfs | science | 63 | 1 | 851,970 | 851,967 | -3 | -0.0004% | U+2126 OHM SIGN ×3 |

| lane | docs | not NFC | stored bytes | NFC bytes | change | relative |
|---|---:|---:|---:|---:|---:|---:|
| code | 4,896 | 1 | 21,795,178 | 21,795,178 | +0 | +0.0000% |
| code-adjacent | 1,404 | 1 | 4,301,684 | 4,301,674 | -10 | -0.0002% |
| english | 4,269 | 0 | 13,966,348 | 13,966,348 | +0 | +0.0000% |
| indic | 3,346 | 198 | 14,885,155 | 14,885,476 | +321 | +0.0022% |
| math | 481 | 2 | 2,623,284 | 2,623,282 | -2 | -0.0001% |
| science | 63 | 1 | 851,970 | 851,967 | -3 | -0.0004% |
| ALL | 14,459 | 203 | 58,423,619 | 58,423,925 | +306 | +0.0005% |

Characters NFC changes, all packs: U+095C DEVANAGARI LETTER DDDHA ×212; U+093C DEVANAGARI SIGN NUKTA (joined with the character before) ×199; U+095D DEVANAGARI LETTER RHA ×51; U+095B DEVANAGARI LETTER ZA ×27; U+095E DEVANAGARI LETTER FA ×10; U+0340 COMBINING GRAVE TONE MARK ×8; U+0327 COMBINING CEDILLA (joined with the character before) ×7; U+033F COMBINING DOUBLE OVERLINE (joined with the character before) ×4; U+032C COMBINING CARON BELOW (joined with the character before) ×4; U+2126 OHM SIGN ×4
