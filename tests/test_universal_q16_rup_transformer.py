"""Tests for VL-I Tier 2 Fixed-Weight Universal Binary-Attention Q16.16 Transformer Verifier."""
from __future__ import annotations

import ast
import pathlib
import sys

import pytest

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from vli.universal_q16_rup_transformer import (
    Q16_ONE,
    UniversalBinaryAttentionQ16Verifier,
    bipolar_kronecker_attention_gate,
    parse_and_verify_prompt_rup,
)


def test_vli_universal_q16_strict_zero_float_ast() -> None:
    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "vli" / "universal_q16_rup_transformer.py"
    tree = ast.parse(src.read_text(encoding="utf-8"), filename=src.name)
    for node in ast.walk(tree):
        assert not (isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)))
        assert not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div))
        assert not (isinstance(node, ast.Name) and node.id == "float")


def test_vli_bipolar_kronecker_gate_exhaustive_4d() -> None:
    s = Q16_ONE
    vecs = [(a, b, c, d) for a in (-s, s) for b in (-s, s) for c in (-s, s) for d in (-s, s)]
    for q in vecs:
        for k in vecs:
            assert bipolar_kronecker_attention_gate(q, k) == (s if q == k else 0)


def test_vli_prompt_encoded_rup_drat_and_adversarial_rejections() -> None:
    php_prompt = """
    c Stage-0 Calibration PHP(3,2)
    p cnf 6 9
    1 2 0
    3 4 0
    5 6 0
    -1 -3 0
    -1 -5 0
    -3 -5 0
    -2 -4 0
    -2 -6 0
    -4 -6 0
    PROOF:
    a -1 0
    a -2 0
    a 0
    """
    res = parse_and_verify_prompt_rup(php_prompt, allow_rat=False)
    assert res.verified is True
    assert res.contains_float is False

    # Forged proof (empty clause without intermediate derivation) rejected
    forged_prompt = php_prompt.replace("a -1 0\n    a -2 0\n", "")
    res_forged = parse_and_verify_prompt_rup(forged_prompt, allow_rat=False)
    assert res_forged.verified is False

    # Anti-spoof bounds check
    v = UniversalBinaryAttentionQ16Verifier(max_vars=4)
    with pytest.raises(ValueError):
        v.encode_clause_kv_token([0])
    with pytest.raises(ValueError):
        v.encode_query_state_token([5])

    # Empty CNF tautological candidate returns True
    assert v.verify_rup_step([], [2, -2]) is True
    assert v.verify_rup_step([], [2]) is False

    # Multi-clause single-line DIMACS CNF + multi-step proof line MUST parse all clauses
    compact = "p cnf 2 4\n1 2 0 -1 2 0 1 -2 0 -1 -2 0\nPROOF:\na 2 0 a 0\n"
    res_c = parse_and_verify_prompt_rup(compact, allow_rat=False)
    assert res_c.clause_count == 4
    assert res_c.proof_steps == 2
    assert res_c.verified is True

    # Invalid deletion literal MUST fail closed
    with pytest.raises(ValueError):
        v.verify_drat([[1]], [("d", [0])])
