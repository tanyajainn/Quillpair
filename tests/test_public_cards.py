import json
import unittest
from unittest.mock import patch
from quillpair.studio.public_cards import search_cards,safe_link


class PublicCards(unittest.TestCase):
    def test_links(self):
        for url in ('http://example.org','https://127.0.0.1','https://localhost','https://a.org@b.org','javascript:1'):
            self.assertIsNone(safe_link('P856',url))
        self.assertEqual(safe_link('P856','https://example.org/'),'https://example.org/')

    @patch('quillpair.studio.public_cards.lookup')
    @patch('quillpair.studio.public_cards.fetch')
    def test_disambiguation(self,fetch,lookup):
        lookup.return_value=[dict(title='Demo (album)',item='Q2'),dict(title='Démo',item='Q1')]
        items=[dict(person=dict(value='Q1'),property=dict(value=p),value=dict(value=v))
               for p,v in [('P2037','one'),('P2037','two'),('P6634','demo-user')]]
        fetch.return_value=json.dumps(dict(results=dict(bindings=items)))
        data=search_cards('Demo')
        self.assertEqual(data['suggestion'],'Démo')
        self.assertEqual(data['results'][0]['accounts'],{'LinkedIn':'https://www.linkedin.com/in/demo-user/'})
        self.assertFalse(data['results'][1]['person'])
        self.assertNotIn('Demo',str(fetch.call_args))

    @patch('quillpair.studio.public_cards.lookup')
    @patch('quillpair.studio.public_cards.fetch',side_effect=ValueError())
    def test_partial(self,fetch,lookup):
        lookup.return_value=[dict(title='Demo',item='Q1')]
        self.assertEqual(search_cards('Demo')['results'][0]['title'],'Demo')
