"""For every DOI in paper.tex, fetch full author list, volume, issue, pages/article number, year and
abstract from Crossref and write bib_metadata.txt (needs internet).
Run:  python bib_metadata.py paper.tex"""
import re, sys, json, urllib.request
txt = open(sys.argv[1] if len(sys.argv) > 1 else "paper.tex", encoding="utf-8").read()
out = []
for m in re.finditer(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", txt, re.S):
    key, body = m.group(1), m.group(2)
    d = re.search(r"doi:\s*(10\.[^\s,]+?)(?:[.,]?\s|\.?$)", body + " ")
    if not d or "arXiv" in d.group(1): continue
    doi = d.group(1).rstrip(".")
    try:
        req = urllib.request.Request("https://api.crossref.org/works/" + doi, headers={"User-Agent": "bib-meta"})
        w = json.load(urllib.request.urlopen(req, timeout=30))["message"]
    except Exception as e:
        out.append(f"[{key}] {doi}: FAILED {e}\n"); continue
    au = "; ".join(f"{a.get('given','')} {a.get('family','')}".strip() for a in w.get("author", []))
    yr = (w.get("issued", {}).get("date-parts") or [[None]])[0][0]
    ab = re.sub(r"<[^>]+>", "", w.get("abstract", "(no abstract in Crossref)"))
    out.append(f"[{key}] {doi}\n  title : {w['title'][0]}\n  authors: {au}\n  journal: {(w.get('container-title') or [''])[0]}"
               f"\n  year={yr} volume={w.get('volume')} issue={w.get('issue')} pages/article={w.get('page') or w.get('article-number')}"
               f"\n  abstract: {ab[:1200]}\n")
open("bib_metadata.txt", "w", encoding="utf-8").write("\n".join(out)); print("\n".join(out))
