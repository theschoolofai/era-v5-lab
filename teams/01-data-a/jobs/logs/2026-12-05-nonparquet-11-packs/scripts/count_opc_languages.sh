#!/usr/bin/env bash
# Documents per programming language in code-opc-annealing's three subsets, for its CODE_LEXERS entry (TSAI, 5 Dec 2026:
# count the documents per language in the three subsets and use the lexer of the largest).
#
#   bash teams/01-data-a/jobs/logs/2026-12-05-nonparquet-11-packs/scripts/count_opc_languages.sh <out dir>
#
# Streams every file of the pack in teams/02-data-b/supply/source_list_v1_files*.csv, at its pinned revision, through awk;
# nothing is saved. One record is one line. A record's programming language is its "program_lang" where it has one
# (synthetic_qa, whose "lang" is the language of the text) and its "lang" otherwise (algorithmic_corpus,
# synthetic_code_snippet); both fields are counted. A file's count is kept only when the bytes read equal the source
# list's bytes (one more when the file has no final newline); otherwise the file is read again, up to 3 times.
set -euo pipefail
OUT=${1:?usage: count_opc_languages.sh <out dir>}
mkdir -p "$OUT/files"; OUT=$(realpath "$OUT")
cd "$(git rev-parse --show-toplevel)"
grep -hE '^[a-z-]+,code-opc-annealing,' teams/02-data-b/supply/source_list_v1_files*.csv | tr -d '\r' | awk -F, '{print $5, $6, $8}' \
    > "$OUT/list.txt"  # the file lists end their lines with CRLF
export OUT
count_one() {
    local path=$1 bytes=$2 url=$3 out
    out="$OUT/files/$(echo "$path" | tr / _).tsv"
    [ -s "$out" ] && return 0
    for try in 1 2 3; do
        if curl -sS -L --fail "$url" | LC_ALL=C awk -v path="$path" '
            function field(name,    v) {
                if (!match($0, "\"" name "\": *\"[^\"]*\"")) return "(none)"
                v = substr($0, RSTART, RLENGTH); sub("^\"" name "\": *\"", "", v); sub("\"$", "", v); return v }
            { n++; b += length($0) + 1; l = field("lang"); p = field("program_lang"); L[l]++; P[p]++; G[p != "(none)" ? p : l]++ }
            END { printf "%s\tfile\trecords\t%d\n%s\tfile\tbytes\t%d\n", path, n, path, b
                  for (k in L) printf "%s\tlang\t%s\t%d\n", path, k, L[k]
                  for (k in P) printf "%s\tprogram_lang\t%s\t%d\n", path, k, P[k]
                  for (k in G) printf "%s\tlanguage\t%s\t%d\n", path, k, G[k] }' > "$out.tmp"; then
            got=$(awk -F'\t' '$2 == "file" && $3 == "bytes" {print $4}' "$out.tmp")
            if [ "$got" = "$bytes" ] || [ "$got" = "$((bytes + 1))" ]; then mv "$out.tmp" "$out"; return 0; fi
            echo "$path: read $got bytes, the source list says $bytes (try $try)" >&2
        fi
    done
    rm -f "$out.tmp"; echo "$path: FAILED after 3 tries" >&2; return 1
}
export -f count_one
T0=$(date +%s)
xargs -P "${JOBS:-4}" -n 3 bash -c 'count_one "$0" "$1" "$2"' < "$OUT/list.txt"  # JOBS files at once (default 4)
echo "files counted: $(ls "$OUT"/files/*.tsv | wc -l | tr -d ' ') of $(wc -l < "$OUT/list.txt" | tr -d ' '); $(( $(date +%s) - T0 )) s wall"
# Per subset and in all: records, and documents per programming language, largest first
cat "$OUT"/files/*.tsv | awk -F'\t' '
    { split($1, a, "/"); s = a[1] }
    $2 == "file" && $3 == "records" { R[s] += $4; R["all"] += $4 }
    $2 == "language" { C[s SUBSEP $3] += $4; C["all" SUBSEP $3] += $4 }
    END { for (k in C) { split(k, x, SUBSEP); printf "%s\t%s\t%d\t%.2f%%\n", x[1], x[2], C[k], 100 * C[k] / R[x[1]] }
          for (s in R) printf "%s\t(records)\t%d\t100.00%%\n", s, R[s] }' | sort -t$'\t' -k1,1 -k3,3nr > "$OUT/summary.tsv"
column -t -s$'\t' "$OUT/summary.tsv"
