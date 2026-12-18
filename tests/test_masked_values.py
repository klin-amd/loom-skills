"""MiniCPM5 BF16 paged attention must exclude masked V lanes before the FMA."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
FIXTURE = ROOT / "fleet/ggml-org-Qwen3-4B-loom/llm_config.json"


class MaskedValues(unittest.TestCase):
    def test_scope(self):
        sys.path.insert(0, str(ROOT / "skills/loom-kb"))
        self.addCleanup(sys.path.pop, 0)
        import resolve

        cfg = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cfg.update(arch="minicpm5_moe", heads=32, kv_heads=2, hidden=2048,
                   tensors={"blk.1.ffn_down_exps.weight": {"type": "bf16"}})

        def enabled(draft=None, devices=("radeon-r9700",), slug="minicpm5-15b-a2.5b-bf16-r9700", **changes):
            result = resolve.resolve(dict(cfg, **changes), draft=draft, devices=devices, slug=slug)
            return result["env"].get("ATTN_MASK_VALUES")

        self.assertEqual(enabled(), "1")
        self.assertIsNone(enabled(arch="qwen3"))
        self.assertIsNone(enabled(devices=("strix-halo",)))
        self.assertIsNone(enabled(devices=("rdna3", "rdna4")))
        self.assertIsNone(enabled(slug=None))
        mixed = dict(cfg["tensors"], auxiliary={"type": "q4_k"})
        self.assertIsNone(enabled(slug="minicpm5-mixed", tensors=mixed))
        self.assertIsNone(enabled(tensors={"blk.1.ffn_down_exps.weight": {"type": "q4_k"}}))
        self.assertIsNone(enabled(draft="ngram"))
        self.assertIsNone(enabled(head_dim=64))
        self.assertIsNone(enabled(kv_heads=8))

    def test_generated_split(self):
        # Use a real hd128 fixture, selecting the variant directly to check both
        # the per-head and shared-KV bodies without loading checkpoint weights.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        config = Path(tmp.name) / "test.json"
        cfg = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cfg.update(kv_heads=2, hidden=2048, tensors={"token_embd.weight": {"type": "bf16"}})
        config.write_text(json.dumps(cfg), encoding="utf-8")
        code = """import gen_llm as g
text, listed, _ = g.attention_text(16, 'g')
print(text, listed)
"""

        def generate(paged, mask):
            env = dict(os.environ, LLM_CONFIG=str(config), ATTN_PAGED=paged,
                       ATTN_GQA="1", ATTN_MASK_VALUES=mask, ATTN_UNROLL="16",
                       ATTN_GQA_U="8", ATTN_MT="1", ATTN_BFLY="1")
            return subprocess.check_output([sys.executable, "-c", code], cwd=STARTER, env=env, text=True)

        text = generate("1", "1")
        self.assertIn("%aa0_0 = vector.fmaf %pv0_0, %v0,", text)
        self.assertIn("%aa0 = vector.fmaf %pv0, %v0,", text)
        for i in range(16):
            load = f"%vraw{i} = vector.extf %vh{i} : vector<4xf16> to vector<4xf32>"
            mask = f"%v{i} = scf.select %ok{i}, %vraw{i}, %zero4 : vector<4xf32>"
            self.assertGreaterEqual(text.count(load), 3 if i < 8 else 2)
            self.assertEqual(text.count(mask), text.count(load))
            self.assertNotIn(f"%v{i} = vector.extf %vh{i} ", text)
        self.assertNotIn("%vraw0", generate("1", "0"))
        self.assertNotIn("%vraw0", generate("0", "1"))
