"""MiniCPM5 routing bounds and exact Jinja tool-call spellings."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


STARTER = Path(__file__).resolve().parents[1] / "skills/loom-port-llm/starter"


def load(name):
    spec = importlib.util.spec_from_file_location(name, STARTER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MiniCPM5(unittest.TestCase):
    def test_large_router_is_shape_specific(self):
        moe = load("gen_moe")
        shape = [2048, 160, 16, 2, True, True, "f32"]
        for router in (moe.route_decode, moe.route_prefill):
            self.assertTrue(router(*shape))
            for index, value in enumerate((4096, 128, 17, 1, False, False, "f16")):
                other = shape.copy()
                other[index] = value
                with self.subTest(router=router.__name__, shape=other):
                    with self.assertRaisesRegex(ValueError, "unsupported router shape"):
                        router(*other)
        moe.check_router_shape(2048, 128, 8, 1, False, False, "f16")

    def test_minicpm_history(self):
        probe = load("chat_probe")
        chat = {"call_format": "minicpm_xml"}
        values = {"city": "台北", "body": "a<&\nb", "ok": True, "obj": {"items": [1, None]}}
        expected = ('<function name="lookup"><param name="city">台北</param>'
                    '<param name="body"><![CDATA[a<&\nb]]></param><param name="ok">True</param>'
                    '<param name="obj">{\'items\': [1, None]}</param></function>')
        for args in (values, json.dumps(values)):
            self.assertEqual(probe.render_call(chat, {"name": "lookup", "arguments": args}), expected)
        self.assertEqual(probe.render_call(chat, {"name": "ping", "arguments": {}}),
                         '<function name="ping"></function>')

    @unittest.skipUnless(importlib.util.find_spec("gguf"), "requires gguf")
    def test_minicpm5_routing_metadata(self):
        import gguf
        import numpy as np

        # The converter may omit the gating key. An explicit GGUF value wins.
        with tempfile.TemporaryDirectory() as work:
            src, dst = Path(work) / "test.gguf", Path(work) / "cfg.json"
            for gating in (None, 1, 2):
                w = gguf.GGUFWriter(src, "minicpm5_moe")
                for key, value in {"embedding_length": 32, "feed_forward_length": 32, "block_count": 1,
                                   "attention.head_count": 1, "attention.head_count_kv": 1, "context_length": 64,
                                   "expert_count": 2, "expert_used_count": 1, "expert_feed_forward_length": 32}.items():
                    w.add_uint32("minicpm5_moe." + key, value)
                if gating is not None:
                    w.add_uint32("minicpm5_moe.expert_gating_func", gating)
                w.add_tensor("token_embd.weight", np.zeros((8, 32), np.float32))
                w.add_tensor("blk.0.attn_q.weight", np.zeros((32, 32), np.float32))
                for part in ("gate", "up", "down"):
                    w.add_tensor(f"blk.0.ffn_{part}_exps.weight", np.zeros((2, 32, 32), np.uint16),
                                 raw_dtype=gguf.GGMLQuantizationType.BF16)
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
                subprocess.check_output([sys.executable, STARTER / "inspect_gguf.py", src, dst])
                moe = json.loads(dst.read_text())["moe"]
                self.assertEqual(moe["gating"], 2 if gating is None else gating)
                self.assertTrue(moe["norm_weights"])

    @unittest.skipUnless(os.getenv("MINICPM5_TEST_URL") and os.getenv("MINICPM5_TEST_PKG"),
                         "requires a served MiniCPM5 text package")
    def test_served_nested_history(self):
        """Compare the controller to the GGUF template under both client encodings."""
        sys.path.insert(0, str(STARTER.parents[1] / "loom-benchmark/scripts"))
        self.addCleanup(sys.path.pop, 0)
        from agent_golden import Package, TOOLS, post

        pkg = Package(os.environ["MINICPM5_TEST_PKG"])
        for value in ("a\bcd\f", "a\tb\nc\r", "O'Reilly 東京", "a'\"b", "a\\b", "a<&\nb"):
            for ascii_only in (False, True):
                with self.subTest(value=value, ascii_only=ascii_only):
                    args = json.dumps({"city": "Zürich", "tags": [{"k": value}]}, ensure_ascii=ascii_only)
                    call = {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": args}}
                    msgs = [{"role": "user", "content": "Weather?"},
                            {"role": "assistant", "content": "", "tool_calls": [call]},
                            {"role": "tool", "tool_call_id": "call_0", "content": "18 C"}]
                    body = dict(model=pkg.model_id, messages=msgs, tools=TOOLS, chat_template_kwargs={"enable_thinking": False})
                    count = post(os.environ["MINICPM5_TEST_URL"], body, "/v1/chat/completions/input_tokens", ascii=ascii_only)
                    self.assertEqual(count["input_tokens"], len(pkg.ids(pkg.render_messages(msgs, TOOLS, False))))
