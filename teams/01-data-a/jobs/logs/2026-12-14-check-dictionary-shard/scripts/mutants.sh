#!/bin/zsh
# Mutants of check_dictionary_shard.py that the dictionary tests must kill. The first ten survive the tests of 3693a56f:
# the manifest's tokenizer_sha256 and eos_token_id rows, the INDIC3_SHA256 value, four rows of rare cases set to PASS,
# and three of main()'s exit code and counts. The last puts back the 16-character print of a mismatch. Each mutant is
# made in a copy of the tree, never in this checkout. Run from the repo root:
#     mutants.sh <empty copy folder> [<commit>]
# With a commit, the copy's test_check_dictionary_shard.py is that commit's (e.g. 3693a56f, before these tests).
C=$1; mkdir -p $C
F=teams/01-data-a/audit/check_dictionary_shard.py
T=(teams/01-data-a/tests/audit/test_check_dictionary_shard.py teams/01-data-a/tests/audit/test_check_dictionary_shard_writer.py)
git archive HEAD teams/01-data-a teams/02-data-b/pipeline teams/03-tokenizer/release teams/06-performance/dataio | tar -x -C $C
for f in $F $T; do cp $f $C/$f; done  # the checkout's copies, committed or not
[[ -n $2 ]] && git show $2:${T[1]} > $C/${T[1]}
cd $C
run() { python3 -m pytest $T -q -p no:cacheprovider 2>&1 | tail -1 }
mutate() {  # name, text in check_dictionary_shard.py, its replacement
  cp $F $F.orig
  python3 -I - $F "$2" "$3" <<'EOF'
import sys
p, old, new = sys.argv[1:]
s = open(p).read()
assert s.count(old) == 1, old
open(p, "w").write(s.replace(old, new))
EOF
  out=$(run); mv $F.orig $F
  [[ $out == *failed* ]] && print -r -- "$1: killed ($out)" || print -r -- "$1: SURVIVED ($out)"
}
print -r -- "no mutant: $(run)"
mutate "the manifest's tokenizer_sha256 row always passes" 'm.get("tokenizer_sha256") == known["tokenizer_sha256"],' 'True,'
mutate "the manifest's eos_token_id row always passes" 'm.get("eos_token_id") == eos, eos,' 'True, eos,'
mutate "INDIC3_SHA256 with its last character changed" 'df45189584"  #' 'df45189585"  #'
mutate "a .bin with no header: its header row passes" 'PIN_ROW, False, seen, f"{bp.stat' 'PIN_ROW, True, seen, f"{bp.stat'
mutate "no tokens: the id row passes" 'ID_ROW, None, f"< {vocab}", "no tokens"' 'ID_ROW, True, f"< {vocab}", "no tokens"'
mutate "an index that does not line up: the EOS row passes" '"every document ends with EOS", None, "", misaligned' '"every document ends with EOS", True, "", misaligned'
mutate "an index that does not line up: the special-id row passes" 'SPECIAL_ROW, None, "", misaligned' 'SPECIAL_ROW, True, "", misaligned'
mutate "one shard: the exit code counts PASS rows" 'return 1 if counts[FAIL] else 0' 'return 1 if counts[PASS] else 0'
mutate "folder: the exit code counts PASS rows" 'return 1 if total[FAIL] else 0' 'return 1 if total[PASS] else 0'
mutate "folder: no shards_summary.json counted as PASS" 'total[NOT_CHECKED] += 1' 'total[PASS] += 1'
mutate "a mismatch printed as its first 16 characters" 'if expected == observed else' 'if True else'
