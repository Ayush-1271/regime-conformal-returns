"""Check every DOI in paper.tex against Crossref / DataCite (needs internet).
Run:  python check_dois.py paper.tex"""
import re, sys, json, urllib.request
txt = open(sys.argv[1] if len(sys.argv) > 1 else "paper.tex", encoding="utf-8").read()
for m in re.finditer(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", txt, re.S):
    key, body = m.group(1), m.group(2)
    d = re.search(r"doi:\s*(10\.[^\s,]+?)(?:[.,]?\s|\.?$)", body + " ")
    if not d:
        print(f"{key:18s} no DOI in entry"); continue
    doi = d.group(1).rstrip(".")
    for api, f in (("https://api.crossref.org/works/", lambda j: j["message"]["title"][0]),
                   ("https://api.datacite.org/dois/", lambda j: j["data"]["attributes"]["titles"][0]["title"])):
        try:
            req = urllib.request.Request(api + doi, headers={"User-Agent": "doi-check"})
            title = f(json.load(urllib.request.urlopen(req, timeout=20)))
            print(f"{key:18s} OK  {doi}  ->  {title[:70]}"); break
        except Exception:
            pass
    else:
        print(f"{key:18s} NOT FOUND  {doi}")
