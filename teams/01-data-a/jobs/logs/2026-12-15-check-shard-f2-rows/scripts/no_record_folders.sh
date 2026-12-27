#!/bin/zsh
# A shard folder without its cleaning_pipeline.json, made from a real one without changing it: for each part folder, a new
# folder of symbolic links to every file in it except cleaning_pipeline.json.
# Run: no_record_folders.sh <out folder> <name>=<part folder> ...; then audit <out folder>/<name> (compare_main.sh).
O=$1; shift; mkdir -p $O
for pair in "$@"; do
  name=${pair%%=*}; folder=${pair#*=}
  rm -rf $O/$name; mkdir -p $O/$name
  for f in $folder/*(N); do [[ ${f:t} == cleaning_pipeline.json ]] || ln -s ${f:A} $O/$name/${f:t}; done
  print -r -- "$name: $(ls $O/$name | wc -l | tr -d ' ') links, cleaning_pipeline.json $([[ -e $O/$name/cleaning_pipeline.json ]] && echo present || echo left out)"
done
