import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from quillpair.studio import discovery as web
from quillpair.studio.engine import Encoder
from quillpair.studio.server import create_app

MARKS = json.loads(Path("quillpair/studio/demo.json").read_text())["records"]


def wikidata(**kwargs):
    fields = dict(person="http://www.wikidata.org/entity/Q123",
                  mark="http://commons.wikimedia.org/wiki/Special:FilePath/Demo%20image.svg",
                  personLabel="Fictional reference",linkedin="sample-person",github="test-profile")
    fields.update(kwargs)
    return {key:dict(value=value) for key,value in fields.items()}


class Discovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.encoder = Encoder()
        self.client = create_app(Path(tmp.name), self.encoder, "key","localhost",allow_network=True).test_client()
        self.post("unlock",password="demo fictional only")
        self.id = self.post("scan",permission=True,image=MARKS[0]["png"]).json["id"]
        self.payload = dict(candidate=self.id,mode="profiles",index=0,approved=True)

    @patch("quillpair.studio.public_cards.lookup",return_value=[])
    def test_language(self,lookup):
        data=dict(candidate=self.id,query="جامعة دبي",approved=True,language="ar")
        self.assertEqual(self.post("public-cards",**data).status_code,200)
        lookup.assert_called_once_with("جامعة دبي","ar")

    @patch("quillpair.studio.research.requests.get")
    def test_unknown_language(self,get):
        data=dict(candidate=self.id,query="Demo",approved=True,language="en.invalid")
        self.assertEqual(self.post("public-cards",**data).status_code,400)
        get.assert_not_called()

    def test_photo_does_not_replace_candidate(self):
        sample = MARKS[0]["png"]
        self.assertEqual(self.post("photo",image=sample).status_code,400)
        response = self.post("photo",permission=True,image=sample)
        self.assertEqual(response.status_code,200,response.data[:120])
        self.assertEqual(set(response.json),{"preview","rows"})
        self.assertEqual(self.post("catalog",candidate=self.id,approved=True).status_code,200)

    def post(self,action,**d):
        return self.client.post("/api/"+action,json=d,headers={"Origin":"http://localhost","X-QuillPair":"key"})

    @patch("quillpair.studio.discovery.fetch")
    def test_targeted_lookup(self, fetch):
        fetch.return_value = b'{"results":{"bindings":[]}}'
        payload = dict(mode="my_linkedin",account="demo-user",share_handle=True)
        for changes in (dict(share_handle=False),dict(account='x" } UNION {'),dict(index=1),
                        dict(approved=False),dict(account=[]),dict(candidate="old")):
            self.assertEqual(self.call(**{**payload,**changes}).status_code,400)
        fetch.assert_not_called()
        result = self.call(**payload).json
        self.assertTrue(result["targeted"])
        self.assertFalse(result["more"])
        self.assertEqual(result["results"],[])
        query = fetch.call_args.args[1]["query"]
        self.assertIn('wdt:P6634 "demo-user"',query)
        self.assertNotIn(self.id,query)
        self.assertNotIn(MARKS[0]["png"],query)
        self.call(**{**payload,"account":"next-user","mode":"my_github"})
        self.assertIn('wdt:P2037 "next-user"',fetch.call_args.args[1]["query"])
        self.assertEqual(fetch.call_count,2)

    def call(self,**overrides):
        return self.post("discover",**{**self.payload,**overrides})

    @patch("quillpair.studio.server.load_public")
    def test_approval_and_input(self,load):
        for kwargs in [dict(approved=False),dict(index=-1),dict(index=True),dict(index=10),
                       dict(mode="https://example.org"),dict(candidate="old")]:
            self.assertEqual(self.call(**kwargs).status_code,400)
        self.post("lock")
        self.assertEqual(self.call().status_code,401)
        load.assert_not_called()

    @patch("quillpair.studio.discovery.fetch")
    def test_source_mapping_and_no_upload(self,fetch):
        uri = "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Demo_image.svg/500px-Demo_image.svg.png"
        meta = {"query":{"pages":{"123":{"title":"File:Demo image.svg","imageinfo":[{"thumburl":uri}]}}}}
        fetch.side_effect = [json.dumps({"results":{"bindings":[wikidata()]}}).encode(),
                             json.dumps(meta).encode(),base64.b64decode(MARKS[1]["png"])]
        before=self.post("state").json
        result=self.call().json
        found=result["results"][0]
        self.assertFalse(found["exact"])
        self.assertEqual(found["profiles"]["LinkedIn"],"https://www.linkedin.com/in/sample-person/")
        self.assertEqual(found["profiles"]["GitHub"],"https://github.com/test-profile")
        self.assertNotIn("vector",found)
        self.assertNotIn("fingerprint",found)
        self.assertTrue(self.call().json["cached"])
        self.assertEqual(fetch.call_count,3)
        self.assertEqual(fetch.call_args_list[0].args,(web.WD,dict(query=web.query_for("profiles",0),format="json")))
        self.assertEqual(fetch.call_args_list[2].args,(uri,))
        self.assertNotIn(MARKS[0]["png"],str(fetch.call_args_list))
        self.assertNotIn(self.id,str(fetch.call_args_list))
        self.assertEqual(before,self.post("state").json)

    @patch("quillpair.studio.server.load_public")
    def test_cache_lock_and_paging(self,load):
        record = web.parse_rows([wikidata()])[0]
        record.update(self.encoder.extract(MARKS[0]["png"]))
        load.return_value = ([record],12)
        self.assertTrue(self.call().json["results"][0]["exact"])
        self.assertEqual(self.call(index=1).json["compared"],1)
        self.post("lock")
        self.post("unlock",password="demo fictional only")
        cid=self.post("scan",permission=True,image=MARKS[0]["png"]).json["id"]
        self.assertFalse(self.call(candidate=cid).json["cached"])
        self.assertEqual(load.call_count,3)

    @patch("quillpair.studio.server.load_public")
    def test_discard_during_fetch(self,load):
        def finish(*args):
            self.post("discard")
            return [],0
        load.side_effect=finish
        self.assertEqual(self.call().status_code,409)

    @patch("quillpair.studio.discovery.requests.get")
    def test_hosts(self,get):
        for url in ["http://localhost/test.jpg","https://upload.wikimedia.org.evil.invalid/a.jpg",
                    "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a.svg",
                    "https://upload.wikimedia.org@localhost/wikipedia/commons/thumb/a/a.png"]:
            with self.assertRaises(ValueError):
                web.fetch(url)
        get.assert_not_called()
        reply=get.return_value.__enter__.return_value
        reply.status_code=302
        with self.assertRaises(ValueError):
            web.fetch(web.WD,dict(query="test"))
        self.assertFalse(get.call_args.kwargs["allow_redirects"])
        reply.status_code=200
        reply.iter_content.return_value=[bytes(700001)]
        with self.assertRaises(ValueError):
            web.fetch(web.WD,dict(query="test"))

    def test_ambiguous_handles(self):
        self.assertEqual(web.links("https://example.com","../user"),{})
        data=web.parse_rows([wikidata(),wikidata(linkedin="conflicting")])
        self.assertIsNone(data[0]["profiles"]["LinkedIn"])
        self.assertEqual(len(data),1)

    @patch("quillpair.studio.server.load_public")
    def test_empty(self,load):
        load.return_value=([],0)
        res=self.call().json
        self.assertFalse(res["more"])
        self.assertEqual(res["results"],[])

class RecordCoverage(unittest.TestCase):
    def test_linkedin_only(self):
        query = web.query_for("linkedin", 1)
        self.assertIn("?person wdt:P6634 ?account", query)
        self.assertIn("OFFSET 12", query)
        with self.assertRaises(ValueError):
            web.query_for("linkedin", 10)

    def test_all_public_records_and_duplicate(self):
        refs = [dict(qid=f"Q{i}",title="Example",source="",file="",profiles={},
                     preview="",vector=[1.0],fingerprint=str(i)) for i in range(1,13)]
        results = web.rank(refs+[refs[0]],refs[-1])
        self.assertEqual(len(results),12)
        self.assertEqual(results[0]["qid"],"Q12")
        self.assertNotIn("vector",results[0])
