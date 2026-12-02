"""Build a fetch list (url TAB outfile) from a file of Hub dataset ids.

Usage: python3 -I make_list.py <ids.txt> <out.tsv> [kinds]
kinds: comma list of api,card,size,splits,info (default api,card,size,splits)
"""
import sys

URLS = {
    "api": ("https://huggingface.co/api/datasets/{d}", "api/{f}.json"),
    "card": ("https://huggingface.co/datasets/{d}/resolve/main/README.md", "card/{f}.md"),
    "size": ("https://datasets-server.huggingface.co/size?dataset={d}", "size/{f}.json"),
    "splits": ("https://datasets-server.huggingface.co/splits?dataset={d}", "splits/{f}.json"),
    "info": ("https://datasets-server.huggingface.co/info?dataset={d}", "info/{f}.json"),
}


def main():
    ids = [l.strip() for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
    kinds = (sys.argv[3] if len(sys.argv) > 3 else "api,card,size,splits").split(",")
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        for d in ids:
            f = d.replace("/", "__")
            for k in kinds:
                u, p = URLS[k]
                out.write(u.format(d=d) + "\t" + p.format(f=f) + "\n")


if __name__ == "__main__":
    main()
