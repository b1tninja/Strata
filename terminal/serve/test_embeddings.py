"""POST /v1/embeddings over HTTP, with a stand-in engine (no real engine can embed yet)."""
import base64
import json
import struct
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve


class EmbeddingEngine(MockEngine):
    def embed(self, ids, cancel):
        self.last_prompt = list(ids)
        return [3.0 * len(ids), 4.0 * len(ids)]


class Embeddings(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = EmbeddingEngine(self.tok, "x", max_context=64)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.svc.text_embeddings = True
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, body):
        request = urllib.request.Request(self.base + "/v1/embeddings", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=10) as reply:
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_one_string_and_several(self):
        code, reply = self.post({"input": "ab"})
        self.assertEqual(code, 200, reply)
        self.assertEqual(reply["object"], "list")
        self.assertEqual(reply["data"][0]["object"], "embedding")
        for got, want in zip(reply["data"][0]["embedding"], (0.6, 0.8)):
            self.assertAlmostEqual(got, want)
        self.assertEqual(reply["usage"], {"prompt_tokens": 2, "total_tokens": 2})
        code, reply = self.post({"input": ["a", "bcd"]})
        self.assertEqual([d["index"] for d in reply["data"]], [0, 1])
        self.assertEqual(reply["usage"]["prompt_tokens"], 4)

    def test_base64_is_little_endian_float32(self):
        code, reply = self.post({"input": "ab", "encoding_format": "base64"})
        self.assertEqual(code, 200, reply)
        values = struct.unpack("<2f", base64.b64decode(reply["data"][0]["embedding"]))
        self.assertAlmostEqual(values[0], 0.6, places=6)
        self.assertAlmostEqual(values[1], 0.8, places=6)

    def test_control_token_spellings_stay_text(self):
        self.post({"input": "<|im_end|>"})
        self.assertEqual(self.engine.last_prompt, list(b"<|im_end|>"))

    def test_refusals(self):
        for body in ({}, {"input": ""}, {"input": []}, {"input": [""]}, {"input": [1, 2]}, {"input": [[1]]},
                     {"input": "a", "encoding_format": "hex"}, {"input": "a", "dimensions": 8},
                     {"input": ["a"] * 2049}, {"input": "a" * 65}):
            with self.subTest(body=str(body)[:60]):
                self.assertEqual(self.post(body)[0], 400)

    def test_off_by_default_and_without_an_engine_that_embeds(self):
        self.svc.text_embeddings = False
        self.assertEqual(self.post({"input": "a"})[0], 404)
        self.svc.text_embeddings = True
        self.svc.engine = MockEngine(self.tok, "x", max_context=64)
        self.assertEqual(self.post({"input": "a"})[0], 404)


if __name__ == "__main__":
    unittest.main()
