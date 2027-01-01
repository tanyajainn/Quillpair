"""Join reviewed Wikipedia search results to public records by item ID only."""
import json
import re
import unicodedata
from difflib import SequenceMatcher
from urllib.parse import urlsplit
from .discovery import WD, fetch, links
from .research import lookup

QID = re.compile(r"Q[1-9][0-9]{0,11}")
SOCIAL = {"P6634":"LinkedIn", "P2037":"GitHub", "P856":"Website",
          "P2003":"Instagram", "P2397":"YouTube"}


def safe_link(prop, value):
    if not isinstance(value, str):
        return None
    if prop == "P6634":
        return links(value, None).get("LinkedIn")
    if prop == "P2037":
        return links(None, value).get("GitHub")
    if prop == "P2003" and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.]{0,29}", value):
        return "https://www.instagram.com/" + value + "/"
    if prop == "P2397" and re.fullmatch(r"UC[\w-]{22}",value,re.ASCII):
        return "https://www.youtube.com/channel/" + value
    if prop == "P856" and re.fullmatch(r"https://[A-Za-z0-9.-]{3,253}(?:/[A-Za-z0-9_./~-]*)?",value):
        host = urlsplit(value).netloc.lower()
        if (re.fullmatch(r"(?:[a-z0-9][a-z0-9-]{0,62}\.)+[a-z]{2,24}",host)
                and not host.endswith((".local",".localhost",".internal",".test",".invalid",".home",".lan"))):
            return value
    return None


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFKD",text.casefold()) if c.isalnum())


def search_cards(query, language="en"):
    pages = lookup(query,language)[:5]
    by_id = {}
    for p in pages:
        p.update(person=False, accounts={})
        qid = p.pop("item","")
        if isinstance(qid,str) and QID.fullmatch(qid):
            by_id[qid] = p
            p["source"] = "https://www.wikidata.org/wiki/"+qid
    status = "No associated Wikidata records."
    if by_id:
        query_ids = " ".join("wd:"+qid for qid in by_id)
        props = " ".join("wdt:"+k for k in SOCIAL)
        sparql = """SELECT DISTINCT ?person ?property ?value WHERE {
          VALUES ?person { %s }
          ?person wdt:P31 wd:Q5 .
          OPTIONAL { VALUES ?property { %s } ?person ?property ?value . }
        } LIMIT 150""" % (query_ids,props)
        try:
            raw = json.loads(fetch(WD,dict(query=sparql,format="json")))
            people = {}
            for row in raw["results"]["bindings"]:
                qid = row["person"]["value"].rsplit("/",1)[-1]
                if qid not in by_id:
                    continue
                fields = people.setdefault(qid,{})
                prop = row.get("property",{}).get("value","").rsplit("/",1)[-1]
                if prop in SOCIAL:
                    fields.setdefault(prop,set()).add(row["value"]["value"])
            for qid, fields in people.items():
                by_id[qid]["person"] = True
                for prop, values in fields.items():
                    if len(values) == 1:
                        url = safe_link(prop,next(iter(values)))
                        if url:
                            by_id[qid]["accounts"][SOCIAL[prop]] = url
            status = "Wikidata checked. Missing or conflicting links are omitted."
        except (ValueError,TypeError,KeyError,AttributeError,RecursionError):
            status = "Wikidata unavailable. Showing Wikipedia articles only."
    for p in pages:
        p["similarity"] = SequenceMatcher(None,fold(query),fold(p["title"])).ratio()
    pages.sort(key=lambda p:(p["similarity"]==1,p["person"] and p["similarity"]>=.8,p["similarity"]),reverse=True)
    suggestion = ""
    if pages and pages[0]["similarity"]>=.8 and query != pages[0]["title"]:
        suggestion = pages[0]["title"]
    return dict(results=pages,status=status,suggestion=suggestion)
