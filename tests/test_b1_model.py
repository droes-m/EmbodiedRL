"""Unit tests for Gate B1 prompt formatting, Yes/No tokenizer contract, projector, KV-cache, and reload."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from embodied_rl.b1.dataset import load_b1_config
from embodied_rl.b1.model import (
    VIDEO_MARKER,
    GateB1QwenModel,
    format_action_question,
    format_observation_question,
    format_offset_phrase,
    resolve_yes_no_token_ids,
    split_prompt_around_video_marker,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "gate_b1.yaml"


class _MockWordTokenizer:
    """Minimal deterministic whitespace tokenizer for framework-free unit testing."""

    def __init__(self, *, split_yes: bool = False) -> None:
        self.vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "Yes": 2, "No": 3}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.chat_template = None
        self._split_yes = split_yes

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for tok in text.replace("\n", " \n ").split():
            if self._split_yes and tok == "Yes":
                ids.extend([98, 99])
                continue
            if tok not in self.vocab:
                self.vocab[tok] = len(self.vocab) + 10
            ids.append(self.vocab[tok])
        return ids


def test_b1_prompt_formatting_zero_offset_and_paraphrase_separation() -> None:
    """Verify neutral phrasing for 0 mm, directional signs, paraphrase disjointness, and max_seq_len guard."""
    cfg = load_b1_config(CONFIG_PATH)
    assert format_offset_phrase(0) == "0 mm (keep centered)"
    assert format_offset_phrase(48) == "48 mm upward"
    assert format_offset_phrase(-36) == "36 mm downward"

    q_tr = format_action_question(cfg, 48, "upper", paraphrase_test=False)
    q_te = format_action_question(cfg, 48, "upper", paraphrase_test=True)
    assert "48 mm upward" in q_tr and "upper green zone" in q_tr
    assert "48 mm upward" in q_te and "top green target" in q_te
    assert q_tr != q_te

    q_dir = format_observation_question(cfg, "direction")
    assert "upward" in q_dir

    tok = _MockWordTokenizer()
    pref, suff = split_prompt_around_video_marker(tok, q_tr, n_visual_tokens=144, max_seq_len=256)
    assert len(pref) >= 1 and len(suff) >= 5
    assert len(pref) + 144 + len(suff) <= 256

    # Exceeding max_seq_len MUST fail loudly
    with pytest.raises(ValueError, match="too long"):
        split_prompt_around_video_marker(tok, q_tr, n_visual_tokens=144, max_seq_len=150)


def test_b1_yes_no_token_resolution_contract() -> None:
    """Verify single-token Yes/No resolution succeeds when valid and raises when split or colliding."""
    tok_ok = _MockWordTokenizer(split_yes=False)
    yes_id, no_id = resolve_yes_no_token_ids(tok_ok, "Is the block moving upward in the image?")
    assert yes_id == 2 and no_id == 3 and yes_id != no_id

    tok_bad = _MockWordTokenizer(split_yes=True)
    with pytest.raises(ValueError, match="single clean continuation token"):
        resolve_yes_no_token_ids(tok_bad, "Is the block moving upward in the image?")


def test_b1_torch_projector_padding_order_kv_cache_and_reload(tmp_path) -> None:
    """PyTorch test (runs on Colab): verifies padding invariance, order invariance, KV-cache equivalence,
    frozen-LM gradient flow into VisualProjector, and checkpoint save/reload reproducibility.
    """
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = load_b1_config(CONFIG_PATH)
    tok = _MockWordTokenizer()
    tiny_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_cache=False,
    )
    torch.manual_seed(7)
    tiny_llm = Qwen2ForCausalLM(tiny_cfg)
    wrapper = GateB1QwenModel.from_config(
        cfg,
        d_vis=16,
        variant="b1.1",
        device="cpu",
        llm_override=tiny_llm,
        tokenizer_override=tok,
    )
    audit = wrapper.trainable_parameter_audit()
    assert audit["projector_trainable_params"] > 0
    assert audit["llm_trainable_params"] == 0

    vis1 = torch.randn(1, 4, 6, 6, 16)
    vis2 = torch.randn(1, 4, 6, 6, 16)
    q_short = format_observation_question(cfg, "direction")
    q_long = format_action_question(cfg, 48, "upper")

    wrapper.eval_mode()
    with torch.inference_mode():
        # 1) Padding invariance: batched (short, long) == individual unpadded scores
        s_batch = wrapper.score_binary(torch.cat([vis1, vis2], dim=0), [q_short, q_long])
        s_ind1 = wrapper.score_binary(vis1, [q_short])
        s_ind2 = wrapper.score_binary(vis2, [q_long])
        assert torch.allclose(s_batch[0], s_ind1[0], atol=1e-4)
        assert torch.allclose(s_batch[1], s_ind2[0], atol=1e-4)

        # 2) Candidate order invariance
        qs = [format_action_question(cfg, off, "upper") for off in (-48, 0, 48)]
        s_fwd = wrapper.score_binary(vis1.expand(3, -1, -1, -1, -1), qs)
        s_rev = wrapper.score_binary(vis1.expand(3, -1, -1, -1, -1), list(reversed(qs)))
        assert torch.allclose(s_fwd, torch.flip(s_rev, dims=[0]), atol=1e-4)

        # 3) KV-cache prefix equivalence vs full forward
        s_cached = wrapper.score_candidates_with_prefix_cache(vis1[0], qs, candidate_batch_size=2)
        assert torch.allclose(s_cached, s_fwd, atol=1e-4)

    # 4) Gradient flow into projector while frozen LM receives zero grad & zero weight drift
    wrapper.train_mode()
    lm_w_before = tiny_llm.model.layers[0].self_attn.q_proj.weight.detach().clone()
    opt = torch.optim.AdamW(wrapper.parameter_groups(lr_projector=1e-3))
    opt.zero_grad(set_to_none=True)
    scores = wrapper.score_binary(torch.cat([vis1, vis2], dim=0), [q_short, q_long])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, torch.tensor([1.0, 0.0]))
    loss.backward()
    proj_grad_norm = sum(float(p.grad.abs().sum().item()) for p in wrapper.projector.parameters() if p.grad is not None)
    assert proj_grad_norm > 0.0
    assert all(p.grad is None for p in wrapper.llm.parameters())
    opt.step()
    assert torch.equal(tiny_llm.model.layers[0].self_attn.q_proj.weight.detach(), lm_w_before)

    # 5) Checkpoint save + reload reproduces exact scores
    wrapper.eval_mode()
    with torch.inference_mode():
        before_reload = wrapper.score_binary(vis1, [q_long]).clone()
    ckpt = wrapper.save_checkpoint(tmp_path / "ckpt_b11")
    with torch.no_grad():
        for p in wrapper.projector.parameters():
            p.zero_()
    wrapper.load_checkpoint(ckpt)
    with torch.inference_mode():
        after_reload = wrapper.score_binary(vis1, [q_long])
    assert torch.allclose(before_reload, after_reload, atol=1e-6)
