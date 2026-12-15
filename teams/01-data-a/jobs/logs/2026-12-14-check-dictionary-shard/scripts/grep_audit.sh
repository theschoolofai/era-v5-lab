#!/bin/zsh
# The speed rule's static audit of this change's files: each command is printed as it is run. Run from the repo root.
F=(teams/01-data-a/audit/check_dictionary_shard.py teams/01-data-a/tests/audit/test_check_dictionary_shard.py
   teams/01-data-a/tests/audit/test_check_dictionary_shard_writer.py)
for pat in '\.item\(\)|\.cpu\(\)|\.tolist\(\)|\.numpy\(\)|nonzero|torch\.unique|masked_select|synchronize|empty_cache' \
           'for .* in range\(.*(expert|n_exp|num_exp|seq|T\b|tok|batch|B\b)' \
           'for .* in .*(experts|tokens)' \
           'import torch|from torch'; do
  print -r -- "\$ grep -nE '$pat' ${F[*]}"
  grep -nE "$pat" $F || echo "(no hits)"
  echo
done
every='^\s*for |\bfor .* in '  # every loop and comprehension in the script itself
print -r -- "\$ grep -nE '$every' ${F[1]}"
grep -nE "$every" ${F[1]} || echo "(no hits)"
