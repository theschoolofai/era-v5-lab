#!/bin/zsh
# The speed rule's static audit of the two new files (all their lines are new): each command is printed as it is run, then every
# loop and comprehension, for the README's account of what each runs over. Run from the repo root.
F=(teams/01-data-a/shards/heldout_shards.py teams/01-data-a/shards/tests/test_heldout_shards.py)
for f in $F; do print -r -- "$f: $(grep -cE '.' $f) non-blank lines"; done
echo
for pat in '\.item\(\)|\.cpu\(\)|\.tolist\(\)|\.numpy\(\)|nonzero|torch\.unique|masked_select|synchronize|empty_cache' \
           'for .* in range\(.*(expert|n_exp|num_exp|seq|T\b|tok|batch|B\b)' \
           'for .* in .*(experts|tokens)' \
           'import torch|from torch' \
           '\bfor .* in '; do
  print -r -- "\$ grep -nE '$pat' ${F[*]}"
  grep -nE "$pat" $F || echo "(no hits)"
  echo
done
