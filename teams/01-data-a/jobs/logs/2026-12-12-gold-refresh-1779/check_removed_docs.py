"""Check, on the pack text, the lines that the removal reasons in gold_notes.csv cite for the 3 sci-finepdfs documents.

Line numbers count from 1 over the pack's `text`, split on newlines. Each document's text must hash to its doc_id (the
first 16 hex digits of its sha256), so the lines are those of the gold document. Prints IDs, line numbers and PASS or
FAIL only; exits 1 if any check fails.
"""
import argparse
import hashlib
import re
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

A, B, C = "4b958ac1f45443b5", "920855df51f37db8", "d0a0a41263e845f5"


def cells(row):
    return [x.strip().strip("()") for x in row.split("|")]


def claims(L):
    def ln(d, n):
        return L[d][n - 1]

    refs = {int(m.group(1)) for x in L[A] if (m := re.match(r"\s*\[(\d+)\]", x))}
    atom = re.compile(r"&(\\text\{\w+\}(_\w+)?|\w+)( \\\\)?")
    head = cells(ln(C, 320))
    fat = head.index("Fat")
    return [
        (A, "references [37] to [93] are missing: [36] is line 244, [94] is line 246",
         ln(A, 244).lstrip().startswith("[36]") and ln(A, 246).lstrip().startswith("[94]")
         and not refs & set(range(37, 94))),
        (A, "lines 120, 126 and 154 are figure captions ending in (image-url), with no figure",
         all("(image-url)" in ln(A, n) for n in (120, 126, 154))),
        (A, "the article history, lines 10 to 14, is repeated at lines 18 to 22",
         ln(A, 10).endswith("Article history:}") and L[A][9:14] == L[A][17:22]),
        (A, "LaTeX markup (\\textsuperscript, \\textbf) is left on 11 lines",
         sum(bool(re.search(r"\\textsuperscript|\\textbf", x)) for x in L[A]) == 11),
        (B, "line 59 runs 'the bubble.' into 'If the particle is too small'",
         "(injection of air), the bubble. If the particle is too small" in ln(B, 59)),
        (B, "line 63 runs 'fillers under' into 'small decrease in solids content'",
         "fillers under small decrease in solids content" in ln(B, 63)),
        (B, "line 67 stops mid-sentence at 'of the', and line 69 starts in lower case with 'papermaking conditions.'",
         ln(B, 67).rstrip().endswith("of the") and ln(B, 69).startswith("papermaking conditions.")),
        (C, "lines 19 and 21 are bare structure numbers and names (6.5, 6.6), with no structure",
         all(re.fullmatch(r"6\.[56] \S.{0,30}", ln(C, n)) for n in (19, 21))),
        (C, "lines 179 to 192 are a LaTeX align block of atom labels only, above the caption at line 194",
         [ln(C, n) for n in (179, 180, 191, 192)] == ["\\[", "\\begin{align*}", "\\end{align*}", "\\]"]
         and all(atom.fullmatch(ln(C, n)) for n in range(181, 191))
         and ln(C, 194).startswith("Thiazolidine derivative of pyridoxal")),
        (C, "line 230 cuts 'concentration' into 'concentra6.34'", "concentra6.34" in ln(C, 230)),
        (C, "the table at line 320 has a Fat column; line 322 '(15% fat)' gives Fat 0.11, line 325 '(1.4% fat)' gives Fat 0.01",
         head[1:5] == ["Product", "Calories", "Protein", "Fat"]
         and "(15% fat)" in ln(C, 322) and cells(ln(C, 322))[fat] == "0.11"
         and "(1.4% fat)" in ln(C, 325) and cells(ln(C, 325))[fat] == "0.01"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="sci-finepdfs.parquet")
    a = ap.parse_args()
    with open(a.pack, "rb") as f:
        print("pack sha256", hashlib.file_digest(f, "sha256").hexdigest()[:16])
    t = pq.read_table(a.pack, columns=["doc_id", "text"])
    t = t.filter(pc.is_in(t["doc_id"], value_set=pa.array([A, B, C])))
    text = dict(zip(t["doc_id"].to_pylist(), t["text"].to_pylist()))
    ok = True
    for d in (A, B, C):
        same = d in text and hashlib.sha256(text[d].encode("utf-8")).hexdigest()[:16] == d
        ok &= same
        print(f"{d}: text sha256 starts with doc_id: {'yes' if same else 'NO'}")
    if not ok:
        sys.exit(1)
    L = {d: text[d].split("\n") for d in (A, B, C)}
    res = claims(L)
    for d, what, passed in res:
        print(f"{'PASS' if passed else 'FAIL'} {d}: {what}")
    n = sum(p for _, _, p in res)
    print(f"checks: {n} of {len(res)} pass")
    sys.exit(0 if n == len(res) else 1)


if __name__ == "__main__":
    main()
