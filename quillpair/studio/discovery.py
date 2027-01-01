"""Part B. Fetch public references independently of any local query pixels."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
from urllib.parse import quote, unquote, urlsplit
import numpy as np
import requests

AGENT = "QuillPair/3.1 (https://github.com/tanyajainn/Quillpair)"
WD = "https://query.wikidata.org/sparql"
COMMONS = "https://commons.wikimedia.org/w/api.php"
BATCH = 12
PAGES = 10


def fetch(url, params=None):
    # Retry one transient transport failure on collection metadata only.
    try:
        return _download(url,params)
    except ValueError as exc:
        if params is None or not isinstance(exc.__cause__, requests.RequestException):
            raise
        time.sleep(0.5)
        return _download(url,params)


def _download(url, params):
    if url not in (WD, COMMONS):
        parts = urlsplit(url)
        if (parts.scheme != "https" or parts.netloc not in ("thumb.wikimedia.org", "upload.wikimedia.org")
                or not parts.path.startswith("/wikipedia/commons/thumb/")
                or not parts.path.lower().endswith((".png",".jpg",".jpeg",".webp"))
                or len(url)>2500 or parts.fragment):
            raise ValueError("Unexpected thumbnail origin or format.")
    limit = 1_000_000 if params is None else 700_000
    start = time.monotonic()
    try:
        with requests.get(url, params=params, headers={"User-Agent":AGENT},
                          allow_redirects=False, timeout=(9 if params else 5, 20 if params else 9),
                          stream=True) as reply:
            if reply.status_code == 429:
                raise ValueError("Source rate limit reached. Wait before retrying.")
            if reply.status_code != 200:
                raise ValueError(f"Public source returned HTTP {reply.status_code}. Try later.")
            buf = bytearray()
            for chunk in reply.iter_content(16384):
                buf.extend(chunk)
                if len(buf)>limit or time.monotonic()-start>30:
                    raise ValueError("Source response exceeded limits.")
        return bytes(buf)
    except requests.RequestException as exc:
        raise ValueError("Could not reach Wikimedia. Check your connection and retry.") from exc


def query_for(mode, page, account=None):
    if type(page) is not int or not 0 <= page < PAGES:
        raise ValueError("Invalid page.")
    if mode in ("my_linkedin", "my_github"):
        linkedin = mode == "my_linkedin"
        valid = links(account, None) if linkedin else links(None, account)
        if page != 0 or not valid:
            raise ValueError("Use the account handle only, without a URL.")
        prop = "P6634" if linkedin else "P2037"
        return """SELECT DISTINCT ?person ?mark ?personLabel ?linkedin ?github WHERE {
 ?person wdt:%s %s ; wdt:P109 ?mark .
 OPTIONAL { ?person wdt:P6634 ?linkedin . }
 OPTIONAL { ?person wdt:P2037 ?github . }
 SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }
} ORDER BY ?person ?mark LIMIT 12""" % (prop, json.dumps(account))
    if mode not in ("profiles","all","linkedin"):
        raise ValueError("Invalid collection.")
    condition = "?person (wdt:P6634|wdt:P2037) ?account ." if mode == "profiles" else ""
    if mode == "linkedin":
        condition = "?person wdt:P6634 ?account ."
    return """SELECT DISTINCT ?person ?mark ?personLabel ?linkedin ?github WHERE {
 { SELECT DISTINCT ?person ?mark WHERE { ?person wdt:P109 ?mark .%s } ORDER BY ?person ?mark LIMIT %d OFFSET %d }
 OPTIONAL { ?person wdt:P6634 ?linkedin . }
 OPTIONAL { ?person wdt:P2037 ?github . }
 SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }
}""" % (" "+condition if condition else "", BATCH, BATCH*page)


def links(linkedin, github):
    out = {}
    if isinstance(linkedin,str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,99}",linkedin):
        out["LinkedIn"]="https://www.linkedin.com/in/"+linkedin+"/"
    if isinstance(github,str) and re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,37}[a-zA-Z0-9])?",github):
        out["GitHub"]="https://github.com/"+github
    return out


def parse_rows(rows):
    entries = {}
    for row in rows:
        def value(key):
            return row.get(key,{}).get("value","")
        qid = value("person").rsplit("/",1)[-1]
        filename = unquote(value("mark").split("/Special:FilePath/")[-1]).replace("_"," ")
        if (not re.fullmatch(r"Q[1-9][0-9]{0,11}",qid)
                or not 1<=len(filename)<=255 or re.search(r'[|#<>\x00-\x1f]',filename)):
            continue
        key = (qid,filename)
        ref = entries.setdefault(key, dict(qid=qid, title=value("personLabel")[:140] or qid,
            filename=filename, source="https://www.wikidata.org/wiki/"+qid,
            file="https://commons.wikimedia.org/wiki/File:"+quote(filename.replace(" ","_"),safe=""),
            profiles={}))
        for provider,url in links(value("linkedin"),value("github")).items():
            # Do not pick an arbitrary handle from conflicting statements.
            if provider in ref["profiles"] and ref["profiles"][provider]!=url:
                ref["profiles"][provider]=None
            else:
                ref["profiles"][provider]=url
    return list(entries.values())[:BATCH]


def load_public(mode, page, encoder, account=None):
    sparql = query_for(mode,page,account)
    try:
        response = json.loads(fetch(WD, dict(query=sparql,format="json")))
        refs = parse_rows(response["results"]["bindings"])
        if not refs:
            return [],0
        titles = "|".join(dict.fromkeys("File:"+r["filename"] for r in refs))
        media = json.loads(fetch(COMMONS,dict(action="query",format="json",prop="imageinfo",
                            iiprop="url",iiurlwidth=500,titles=titles)))
        pages = media["query"]["pages"].values()
        thumbs = {p["title"].replace("_"," "): p["imageinfo"][0].get("thumburl")
                  for p in pages if p.get("imageinfo")}
    except (KeyError,TypeError,AttributeError,IndexError,RecursionError,json.JSONDecodeError) as exc:
        raise ValueError("Unexpected public source response. Try another collection.") from exc

    def retrieve(ref):
        url = thumbs.get("File:"+ref["filename"])
        if not url:
            return None
        try:
            return base64.b64encode(fetch(url)).decode("ascii")
        except ValueError:
            return None

    ready = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for ref,raw in zip(refs,pool.map(retrieve,refs)):
            if raw is None:
                continue
            try:
                sample = encoder.extract(raw)
            except (ValueError,OSError):
                continue
            ref["profiles"] = {k:v for k,v in ref["profiles"].items() if v}
            ready.append(dict(**ref,**sample))
    if not ready:
        raise ValueError("No usable thumbnails returned. Verify Wikimedia access or try another collection.")
    return ready,len(refs)


def rank(refs, candidate):
    rows = {}
    for ref in refs:
        item = {k:ref[k] for k in ("qid","title","source","file","profiles","preview")}
        item["score"] = float(np.clip(np.dot(candidate["vector"],ref["vector"]),-1,1))
        item["exact"] = ref["fingerprint"] == candidate["fingerprint"]
        previous = rows.get(item["qid"])
        if previous is None or (item["exact"],item["score"])>(previous["exact"],previous["score"]):
            rows[item["qid"]] = item
    return sorted(rows.values(),key=lambda x:(x["exact"],x["score"]),reverse=True)[:BATCH*PAGES]
