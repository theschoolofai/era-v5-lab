#!/bin/zsh
# The speed rule's static audit of the non-blank lines this change adds (main 47b0d28a to the working tree): each command is
# printed as it is run. Run from the repo root.
F=(teams/01-data-a/audit/check_shard.py teams/01-data-a/tests/audit/test_check_shard.py teams/01-data-a/tests/audit/test_check_dictionary_shard.py)
added=$(git diff -U0 47b0d28a -- $F | grep -E '^\+[^+]')
print -r -- "\$ git diff -U0 47b0d28a -- ${F[*]} | grep -cE '^\+[^+]'"
print -r -- "$added" | grep -cE '.'
echo
for pat in '\.item\(\)|\.cpu\(\)|\.tolist\(\)|\.numpy\(\)|nonzero|torch\.unique|masked_select|synchronize|empty_cache' \
           'for .* in range\(.*(expert|n_exp|num_exp|seq|T\b|tok|batch|B\b)' \
           'for .* in .*(experts|tokens)' \
           'import torch|from torch' \
           '^\+\s*for |\bfor .* in '; do
  print -r -- "\$ (the added lines) | grep -nE '$pat'"
  print -r -- "$added" | grep -nE "$pat" || echo "(no hits)"
  echo
done
