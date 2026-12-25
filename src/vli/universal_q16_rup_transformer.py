"""Tier 2 Stretch (`VL-I`): Fixed-Weight Universal Binary-Attention Q16.16 Transformer RUP/DRAT Verifier.

Zero floats, zero softmax, zero Big-M, weights strictly in `{-65536, 0, +65536}`.
Directly mirrors:
  - `VLMath.Core.UniversalQ16TransformerSoundness` (Lean 4.36.0)
  - `VLMath.Core.Q16NeuralRUPSoundness.universal_binary_attn_kronecker_exact` (Lean 4.36.0)
  - `tempsynth.q16_neural_rup.HardenedUniversalQ16Transformer` (0-LSB bit-identical)
  - `rtl/universal_q16_rup_core.v` (0-FP, 0-`$mul` Verilog RTL)

Verifies arbitrary prompt-encoded CNF + RUP/DRAT refutations using one single
fixed-weight ternary cross-attention transformer whose KV-cache holds active clauses.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

Q16_ONE: int = 65536


def _lit_to_idx(lit: int, max_vars: int) -> int:
    if type(lit) is not int or lit == 0:
        raise ValueError(f"Invalid DIMACS literal: {lit!r}")
    v = abs(lit) - 1
    if v >= max_vars:
        raise ValueError(f"Literal {lit} exceeds max_vars={max_vars}")
    return (v << 1) if lit > 0 else ((v << 1) + 1)


def _relu(z: int) -> int:
    return z if z > 0 else 0


def _heaviside(z: int) -> int:
    return _relu(z + Q16_ONE) - _relu(z)


def _clamp_unit(z: int) -> int:
    return _relu(z) - _relu(z - Q16_ONE)


def bipolar_kronecker_attention_gate(query: Sequence[int], key: Sequence[int]) -> int:
    """Exact Q16.16 binary-attention Kronecker gate matching `universal_binary_attn_kronecker_exact`.

    For `query, key in {-65536, +65536}^d` (`d >= 1`):
        `ReLU(dot_Q16(query, key) - (d - 1) * 65536) = 65536` iff `query == key` else `0`.
    """
    if len(query) != len(key) or not query:
        raise ValueError("query and key must be non-empty equal-length bipolar Q16 vectors")
    dot = 0
    for q, k in zip(query, key):
        if q not in (-Q16_ONE, Q16_ONE) or k not in (-Q16_ONE, Q16_ONE):
            raise ValueError("Bipolar Kronecker gate requires entries strictly in {-65536, +65536}")
        dot += Q16_ONE if q == k else -Q16_ONE
    return _relu(dot - (len(query) - 1) * Q16_ONE)


@dataclass(frozen=True)
class PromptRUPVerificationResult:
    """Result receipt for a prompt-encoded CNF + RUP/DRAT verification pass."""

    verified: bool
    max_vars: int
    d_model: int
    clause_count: int
    proof_steps: int
    stop_step_index: int
    allow_rat: bool
    contains_float: bool = False


class UniversalBinaryAttentionQ16Verifier:
    """Fixed-weight universal ternary Q16.16 binary-attention transformer verifier for `VL-I`.

    Every weight matrix entry is strictly in `{-65536, 0, +65536}`. Clause lengths
    `k_j * 65536 = sum_l c_{j,l}` are computed internally (anti-spoof).
    """

    def __init__(self, max_vars: int) -> None:
        if type(max_vars) is not int or max_vars < 1:
            raise ValueError(f"max_vars must be positive strict int, got {max_vars!r}")
        self.max_vars = max_vars
        self.lit_dim = max_vars << 1
        self.d_model = self.lit_dim + 2

    def encode_clause_kv_token(self, clause: Sequence[int]) -> tuple[int, ...]:
        tok = [0] * self.d_model
        for lit in clause:
            tok[_lit_to_idx(lit, self.max_vars)] = Q16_ONE
        tok[self.lit_dim + 1] = Q16_ONE
        return tuple(tok)

    def encode_query_state_token(self, candidate: Sequence[int]) -> tuple[int, ...]:
        tok = [0] * self.d_model
        for lit in candidate:
            tok[_lit_to_idx(lit, self.max_vars) ^ 1] = Q16_ONE
        tok[self.lit_dim] = Q16_ONE
        return tuple(tok)

    def forward_block(
        self,
        state_tok: Sequence[int],
        kv_cache: Sequence[Sequence[int]],
    ) -> tuple[int, ...]:
        L = self.lit_dim
        a = list(state_tok[:L])
        is_state = state_tok[L]
        conf_in = state_tok[L + 1]

        u = [0] * L
        c_direct = 0
        for c_tok in kv_cache:
            is_clause = c_tok[L + 1]
            f_q16 = 0
            k_q16 = 0
            for i in range(L):
                c_neg = c_tok[i ^ 1]
                if c_neg != 0 and a[i] != 0:
                    f_q16 += (a[i] * c_neg) >> 16
                c_pos = c_tok[i]
                if c_pos != 0:
                    k_q16 += c_pos
            k_scaled = (is_state * k_q16) >> 16
            bias_a = (is_state * is_clause) >> 16
            attn_a = _heaviside((f_q16 - k_scaled) + bias_a)
            attn_b = _heaviside(f_q16 - k_scaled)
            if attn_a != 0:
                for i in range(L):
                    c_pos = c_tok[i]
                    if c_pos != 0:
                        u[i] += (attn_a * c_pos) >> 16
            if attn_b != 0 and is_clause != 0:
                c_direct += (attn_b * is_clause) >> 16

        a_next = [
            Q16_ONE - _relu(Q16_ONE - (a[i] + _relu(_clamp_unit(u[i]) - a[i ^ 1])))
            for i in range(L)
        ]
        c_var = sum(
            _relu((a_next[v << 1] + a_next[(v << 1) + 1]) - Q16_ONE) for v in range(self.max_vars)
        )
        conf_next = _clamp_unit(conf_in + c_direct + c_var)
        return tuple(a_next + [is_state, conf_next])

    def verify_rup_step(self, kv_cache: Sequence[Sequence[int]], candidate: Sequence[int]) -> bool:
        st = self.encode_query_state_token(candidate)
        for _ in range(self.max_vars + 2):
            if st[self.lit_dim + 1] >= Q16_ONE:
                return True
            nxt = self.forward_block(st, kv_cache)
            if nxt == st:
                break
            st = nxt
        return st[self.lit_dim + 1] >= Q16_ONE

    def verify_rat_step(
        self,
        kv_cache: Sequence[Sequence[int]],
        active_clauses: Sequence[frozenset[int]],
        candidate: Sequence[int],
    ) -> bool:
        if self.verify_rup_step(kv_cache, candidate):
            return True
        if not candidate:
            return False
        pivot = candidate[0]
        for lit in candidate:
            _lit_to_idx(lit, self.max_vars)
        neg_pivot = -pivot
        cand_dedup = list(dict.fromkeys(candidate))
        for clause_set in active_clauses:
            if neg_pivot in clause_set:
                resolvent = cand_dedup + [x for x in clause_set if x != neg_pivot]
                if not self.verify_rup_step(kv_cache, resolvent):
                    return False
        return True

    def verify_drat(
        self,
        cnf: Sequence[Sequence[int]],
        steps: Sequence[tuple[str, Sequence[int]]],
        *,
        allow_rat: bool = True,
    ) -> tuple[bool, int]:
        active: list[tuple[frozenset[int], tuple[int, ...]]] = [
            (frozenset(c), self.encode_clause_kv_token(c)) for c in cnf
        ]
        for idx, (op, cl) in enumerate(steps):
            if op == "d":
                for lit in cl:
                    _lit_to_idx(lit, self.max_vars)
                key = frozenset(cl)
                for i, (k, _) in enumerate(active):
                    if k == key:
                        active.pop(i)
                        break
            elif op == "a":
                kv = [tok for _, tok in active]
                ok = (
                    self.verify_rat_step(kv, [k for k, _ in active], cl)
                    if allow_rat
                    else self.verify_rup_step(kv, cl)
                )
                if not ok:
                    return False, idx
                if not cl:
                    return True, idx
                active.append((frozenset(cl), self.encode_clause_kv_token(cl)))
            else:
                raise ValueError(f"Unknown DRAT operation: {op!r}")
        return False, len(steps)


def parse_and_verify_prompt_rup(
    prompt: str,
    *,
    allow_rat: bool = True,
) -> PromptRUPVerificationResult:
    """Parse an arbitrary prompt-encoded CNF + RUP/DRAT proof and verify via fixed-weight Q16 Transformer."""
    section = "cnf"
    n_vars_hdr = 0
    max_var = 0
    cnf: list[list[int]] = []
    steps: list[tuple[str, list[int]]] = []

    for raw in prompt.splitlines():
        line = raw.strip()
        if not line or line.startswith("c ") or line == "c" or line.startswith("#"):
            continue
        up = line.upper()
        if up in ("CNF:", "FORMULA:"):
            section = "cnf"
            continue
        if up in ("PROOF:", "RUP:", "DRAT:", "DRUP:"):
            section = "proof"
            continue
        if line.startswith("p "):
            parts = line.split()
            if len(parts) >= 3 and parts[1].lower() == "cnf":
                n_vars_hdr = int(parts[2])
            continue
        toks = line.split()
        if section == "proof":
            idx_tok = 0
            while idx_tok < len(toks):
                if toks[idx_tok] in ("a", "d"):
                    op = toks[idx_tok]
                    idx_tok += 1
                else:
                    op = "a"
                lits: list[int] = []
                saw_zero = False
                while idx_tok < len(toks):
                    val = int(toks[idx_tok])
                    idx_tok += 1
                    if val == 0:
                        saw_zero = True
                        break
                    max_var = max(max_var, abs(val))
                    lits.append(val)
                steps.append((op, lits))
                if not saw_zero:
                    break
        else:
            lits = []
            for tok in toks:
                val = int(tok)
                if val == 0:
                    cnf.append(lits)
                    lits = []
                else:
                    max_var = max(max_var, abs(val))
                    lits.append(val)
            if lits:
                cnf.append(lits)

    n_vars = max(n_vars_hdr, max_var, 1)
    verifier = UniversalBinaryAttentionQ16Verifier(max_vars=n_vars)
    ok, stop_idx = verifier.verify_drat(cnf, steps, allow_rat=allow_rat)
    return PromptRUPVerificationResult(
        verified=ok,
        max_vars=n_vars,
        d_model=verifier.d_model,
        clause_count=len(cnf),
        proof_steps=len(steps),
        stop_step_index=stop_idx,
        allow_rat=allow_rat,
    )
