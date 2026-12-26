#!/bin/bash
# Final dictionary v5p-top1m-indic3-forced6-2026-12-06 from the production build output (KE2, 6 Dec 2026). Commands copied from the build scripts that were run; paths are variables.
# usage: build_final_indic3.sh WORKDIR       environment (all required):
#   PY                python with numpy, tokenizers, regex          SRC           folder of the base dictionary build (spec.json, units.tsv, merges.npz, units_full.tsv)
#   TOKENIZER_P1536   the frozen p1536 tokenizer.json              V5_SRC        folder that contains the v5 python package
#   PROD_PKG          unpacked production package v5p-top1m-forced6-2026-12-03 (its tables/uni.txt and spec.json are reused)
#   PIPELINE_DIR      folder with package_dictionary.sh, make_dictionary_manifest.py and the tokenize_stage module      ENCODER   the supertok_enc binary
set -euo pipefail
W=${1:?workdir}; for v in PY SRC TOKENIZER_P1536 V5_SRC PROD_PKG PIPELINE_DIR ENCODER; do [ -n "${!v:-}" ] || { echo "$v is required" >&2; exit 2; }; done
VER=v5p-top1m-indic3-forced6-2026-12-06; T=$W/tables; mkdir -p $T $W/pkg $W/pkg_b
# 1. tables: production rows and ids unchanged, extra Indic rows appended after the 12 forced rows (floor 20,000 per script, Devanagari +40,000, Bengali-Assamese +20,000)
FLOOR=20000 DEV=40000 BEN=20000 $PY builder/dump_tables_indic3.py $T
cp $PROD_PKG/tables/uni.txt $T/uni.txt      # Unicode class tables of the base dictionary (TO CONFIRM: the script that first wrote uni.txt is not in this folder)
# 2. spec.json
PROD_PKG=$PROD_PKG W=$W VER=$VER $PY - <<'PYE'
import json, os
s = json.load(open(os.environ["PROD_PKG"] + "/spec.json")); s["dictionary_version"] = os.environ["VER"]
s["row_layout"] = "ids 0..131071: the p1536 tokenizer rows (unchanged); ids 131072..1131071: the 1,000,000 learned units in training-count order; ids 1131072..1131083: the 12 forced rows; ids 1131084..1287966: 156,883 extra Indic rows in ascending unit order. Dictionary order, identity inverse, no length sorting."
s["variant_note"] = "final dictionary (6 Dec 2026): production top-1M rows and ids unchanged, extra Indic rows appended after the 12 forced rows (rule in docs/variant_rule.json: floor 20000 per script, Devanagari +40000, Bengali-Assamese +20000)"
json.dump(s, open(os.environ["W"] + "/spec.json", "w"), indent=1)
PYE
# 3. package twice and compare
for P in pkg pkg_b; do
  TABLES=$T TOKENIZER=$TOKENIZER_P1536 SPEC=$W/spec.json SOURCES=$SRC ENCODER=$ENCODER VERSION=$VER PY=$PY bash $PIPELINE_DIR/package_dictionary.sh $W/$P > $W/$P.log 2>&1
done
cmp $W/pkg/*.tar.gz $W/pkg_b/*.tar.gz && echo TWICE_SAME_ARCHIVE; cmp $W/pkg/*.dictionary_sha256 $W/pkg_b/*.dictionary_sha256 && echo TWICE_SAME_DICT_SHA
cat $W/pkg/*.dictionary_sha256
