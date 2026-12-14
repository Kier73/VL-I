"""VL-I Capability Provider for TIME-010 (rational companion) and CLT-008 (retained trajectory).

Implements the canonical zero-float boundary and Kernel Intention/Realization
ABI (`admit`, `observe`, `advance`, `commit_fenced`) targeting:
- The Virtual Layer (`vl.canonical`, `vl.key-state-capsule.v1`, `VLRouter` / MCP)
- VL-K (`admit`, `observe`, `advance`, `commit_fenced` epoch-fenced authority)

Every emitted record is strictly zero-float (`contains_float(record) == False`)
and bound by a domain-separated SHA-256 digest:
    nu = SHA256(domain || 0x00 || canon(body_without_digest))
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
from typing import Any, Callable

from .ground import _require
from .native_rational_processor import (
    MAX_BITS,
    MAX_STEP,
    OPERATOR as TIME010_OPERATOR,
    _check,
    _native_compute,
)
from .temporal_intelligence import _encode, _fraction

PROVIDER_SCHEMA = "vl-i.capability-provider.v1"
ADMISSION_SCHEMA = "vl-i.abi.admission.v1"
OBSERVATION_SCHEMA = "vl-i.abi.observation.v1"
ADVANCE_SCHEMA = "vl-i.abi.advance.v1"
CAPSULE_SCHEMA = "vl-i.capability-capsule.v1"
CAPSULE_COMPAT = "vl.key-state-capsule.v1"

TIME010_CAPABILITY = f"{TIME010_OPERATOR}@1"
CLT008_CAPABILITY = "vli.retained_trajectory@1"


def contains_float(value: Any) -> bool:
    """Return True if any nested value is a Python float."""
    if isinstance(value, float):
        return True
    if isinstance(value, dict):
        return any(contains_float(k) or contains_float(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(contains_float(item) for item in value)
    return False


def assert_zero_float(value: Any, label: str = "record") -> Any:
    """Fail closed if a canonical record contains any floating-point value."""
    _require(not contains_float(value), f"Zero-float boundary violated in {label}")
    return value


def _parse_rational(value: Any) -> Fraction:
    """Parse canonical VL-I 'n/d' string or exact {'num': int, 'den': int} dict."""
    if isinstance(value, dict) and set(value.keys()) == {"num", "den"}:
        num, den = value["num"], value["den"]
        _require(type(num) is int and type(den) is int and den > 0,
                 "Rational dict requires int num and positive int den")
        return _check(Fraction(num, den))
    return _check(_fraction(value))


def canonical_bytes(value: Any) -> bytes:
    """Deterministic UTF-8 canonical JSON encoding with strict zero-float check."""
    assert_zero_float(value)
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def domain_digest(domain: str, body: dict[str, Any]) -> str:
    """Compute SHA256(domain || 0x00 || canon(body))."""
    _require(isinstance(domain, str) and len(domain) > 0, "Digest domain must be non-empty")
    return sha256(domain.encode("utf-8") + b"\x00" + canonical_bytes(body)).hexdigest()


class _Meter:
    """Bounded deterministic work meter matching CLT-008's Meter."""

    def __init__(self, limit: int) -> None:
        _require(type(limit) is int and limit >= 0, "Budget limit must be a non-negative int")
        self.limit = limit
        self.used = 0

    def pay(self, cost: int = 1) -> bool:
        if self.used + cost > self.limit:
            return False
        self.used += cost
        return True


class RetainedTrajectoryAtlas:
    """Exact segment-indexed partial trajectory Ground (CLT-008).

    Each retained state `x` has a unique `(segment_id, offset)` address.
    Segments store exact ordered transitions with optional tail links into
    prior segments (supporting non-injective merges and cross-segment cycles).
    Unresolved queries (`PAUSED` or `MEMORY`) never emit a fabricated result.
    """

    def __init__(
        self,
        *,
        step_fn: Callable[[int], int],
        law_signature: str,
        step_cost: int = 1,
        capacity: int = 6000,
    ) -> None:
        _require(callable(step_fn), "CLT-008 step_fn must be callable")
        _require(isinstance(law_signature, str) and len(law_signature) > 0, "law_signature required")
        _require(type(step_cost) is int and step_cost >= 1, "step_cost must be positive int")
        _require(type(capacity) is int and capacity >= 1, "capacity must be positive int")
        self.step_fn = step_fn
        self.law_signature = law_signature
        self.law_digest = domain_digest("vl-i.clt008.law.v1", {"signature": law_signature})
        self.step_cost = step_cost
        self.capacity = capacity
        self.index: dict[int, tuple[int, int]] = {}
        self.segments: list[dict[str, Any]] = []
        self.edges = 0
        self.jumps = 0
        self.skipped = 0

    def lookup(self, state: int) -> dict[str, Any]:
        """Observe whether `state` is already retained in the segment atlas."""
        _require(type(state) is int, "CLT-008 state must be an integer")
        loc = self.index.get(state)
        if loc is None:
            return {
                "present": False,
                "state": state,
                "law_digest": self.law_digest,
            }
        seg_id, offset = loc
        seg = self.segments[seg_id]
        return {
            "present": True,
            "state": state,
            "segment_id": seg_id,
            "offset": offset,
            "segment_length": len(seg["states"]),
            "has_tail_link": seg["link"] is not None,
            "law_digest": self.law_digest,
        }

    def navigate(
        self,
        *,
        anchor: int,
        horizon: int,
        budget: int,
        quantum: int | None = None,
    ) -> dict[str, Any]:
        """Navigate `horizon` steps from `anchor` under `budget`.

        Returns status in {"EXACT", "PAUSED", "MEMORY"}. Only "EXACT" includes
        `result_state`; unresolved statuses return `result_state = None` plus
        the last reached frontier state and remaining steps.
        """
        _require(type(anchor) is int, "anchor must be an int")
        _require(type(horizon) is int and horizon >= 0, "horizon must be a non-negative int")
        meter = _Meter(budget)
        step_quantum = budget if quantum is None else quantum
        _require(type(step_quantum) is int and step_quantum >= 0, "quantum must be non-negative int")

        spent = 0

        def pay(cost: int) -> bool:
            nonlocal spent
            if spent + cost > step_quantum or not meter.pay(cost):
                return False
            spent += cost
            return True

        x = anchor
        t = horizon
        visited: dict[int, int] = {}
        edges_before = self.edges
        jumps_before = self.jumps
        skipped_before = self.skipped

        status = "EXACT"
        while t > 0:
            if not pay(1):
                status = "PAUSED"
                break
            loc = self.index.get(x)
            if loc is None:
                if len(self.index) >= self.capacity:
                    status = "MEMORY"
                    break
                if not pay(2):
                    status = "PAUSED"
                    break
                seg_id = len(self.segments)
                self.segments.append({"states": [x], "link": None})
                loc = (seg_id, 0)
                self.index[x] = loc

            seg_id, offset = loc
            seg = self.segments[seg_id]
            dist_to_tail = len(seg["states"]) - 1 - offset
            if dist_to_tail > 0:
                k = t if t < dist_to_tail else dist_to_tail
                x = seg["states"][offset + k]
                t -= k
                self.jumps += 1
                self.skipped += k
                continue

            if x in visited:
                period = visited[x] - t
                _require(period > 0, "CLT-008 detected non-positive cycle period")
                removed = t - (t % period)
                t %= period
                self.skipped += removed
                visited.clear()
                if t == 0:
                    break

            visited[x] = t
            if seg["link"] is not None:
                x = seg["link"]
                t -= 1
                continue

            if len(self.index) >= self.capacity:
                status = "MEMORY"
                break
            if not pay(self.step_cost + 3):
                status = "PAUSED"
                break

            y = self.step_fn(x)
            _require(type(y) is int, "CLT-008 step_fn must return an int")
            self.edges += 1
            if y in self.index:
                seg["link"] = y
            else:
                self.index[y] = (seg_id, len(seg["states"]))
                seg["states"].append(y)
            x = y
            t -= 1

        return {
            "status": status,
            "anchor": anchor,
            "horizon": str(horizon),
            "remaining_steps": str(t),
            "frontier_state": x,
            "result_state": x if status == "EXACT" else None,
            "work_used": meter.used,
            "work_limit": meter.limit,
            "new_edges": self.edges - edges_before,
            "jumps": self.jumps - jumps_before,
            "skipped_transitions": str(self.skipped - skipped_before),
            "retained_states": len(self.index),
            "retained_segments": len(self.segments),
            "law_digest": self.law_digest,
        }

    def audit(self, oracle_step_fn: Callable[[int], int]) -> dict[str, Any]:
        """Independently verify every retained segment edge against `oracle_step_fn`."""
        checked = 0
        for seg_id, seg in enumerate(self.segments):
            states = seg["states"]
            for offset, x in enumerate(states):
                _require(self.index.get(x) == (seg_id, offset), "CLT-008 index mismatch")
                y = states[offset + 1] if offset + 1 < len(states) else seg["link"]
                if y is not None:
                    _require(oracle_step_fn(x) == y, "CLT-008 edge audit mismatch")
                    checked += 1
        _require(checked == self.edges, "CLT-008 edge count mismatch")
        return {
            "audited_edges": checked,
            "retained_states": len(self.index),
            "retained_segments": len(self.segments),
            "law_digest": self.law_digest,
            "verified": True,
        }


@dataclass
class _AdmittedGround:
    ground_id: str
    capability: str
    epistemic_status: str
    admission_record: dict[str, Any]
    epoch: int = 1
    committed_head: str | None = None
    # Capability-specific state
    matrix: tuple[tuple[Fraction, ...], ...] | None = None
    initial: tuple[Fraction, ...] | None = None
    max_observed_step: int = 0
    atlas: RetainedTrajectoryAtlas | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


class VLICapabilityProvider:
    """Unified VL-I capability provider for The Virtual Layer & VL-K.

    Exposes the four canonical VL-K Kernel Intention/Realization ABI methods:
      - `admit(ground_spec)`
      - `observe(ground_id, query)`
      - `advance(ground_id, intention, *, budget, allow_projection=False)`
      - `commit_fenced(ground_id, advance_receipt, *, expected_head, owner_epoch)`

    And `provider_manifest()` for The Virtual Layer `VLRouter` / `/v1/vli/*` / MCP.
    """

    def __init__(self, *, provider_id: str = "vl-i.provider.local") -> None:
        _require(isinstance(provider_id, str) and len(provider_id) > 0, "provider_id required")
        self.provider_id = provider_id
        self._grounds: dict[str, _AdmittedGround] = {}

    def provider_manifest(self) -> dict[str, Any]:
        """Return The Virtual Layer + VL-K registration descriptor (zero-float)."""
        body = {
            "schema": PROVIDER_SCHEMA,
            "provider_id": self.provider_id,
            "zero_float_boundary": True,
            "capsule_compat": CAPSULE_COMPAT,
            "vlk_abi_methods": ["admit", "observe", "advance", "commit_fenced"],
            "http_routes": [
                "/v1/vli/manifest",
                "/v1/vli/admit",
                "/v1/vli/observe",
                "/v1/vli/advance",
                "/v1/vli/commit",
            ],
            "mcp_tools": [
                "vli.admit_ground",
                "vli.observe_ground",
                "vli.advance_ground",
                "vli.commit_fenced",
            ],
            "capabilities": [
                {
                    "id": TIME010_CAPABILITY,
                    "kind": "exact_rational_companion",
                    "epistemic_gate": "WITNESS_GROUNDED",
                    "effect_mode": "pure",
                    "vl_lang_stage": "exec",
                    "max_dimension": 4,
                    "max_step": MAX_STEP,
                    "max_intermediate_bits": MAX_BITS,
                },
                {
                    "id": CLT008_CAPABILITY,
                    "kind": "retained_trajectory_atlas",
                    "epistemic_gate": "PREFIX_GROUNDED",
                    "effect_mode": "pure",
                    "vl_lang_stage": "locus",
                    "supports_cycle_reduction": True,
                    "fail_closed_statuses": ["PAUSED", "MEMORY"],
                },
            ],
        }
        return {**body, "manifest_digest": domain_digest(PROVIDER_SCHEMA, body)}

    def admit(
        self,
        ground_spec: dict[str, Any],
        *,
        step_fn: Callable[[int], int] | None = None,
    ) -> dict[str, Any]:
        """Admit a TIME-010 rational companion Ground or CLT-008 trajectory Ground."""
        _require(isinstance(ground_spec, dict), "ground_spec must be a dict")
        assert_zero_float(ground_spec, "ground_spec")
        capability = ground_spec.get("capability")
        _require(
            capability in (TIME010_CAPABILITY, CLT008_CAPABILITY),
            f"Unsupported VL-I capability: {capability}",
        )

        if capability == TIME010_CAPABILITY:
            raw_matrix = ground_spec.get("transition_operator")
            raw_initial = ground_spec.get("initial_state")
            _require(isinstance(raw_matrix, list) and isinstance(raw_initial, list),
                     "TIME-010 requires transition_operator and initial_state lists")
            dim = len(raw_initial)
            _require(1 <= dim <= 4 and len(raw_matrix) == dim,
                     "TIME-010 dimension must be in [1, 4]")
            matrix = tuple(
                tuple(_parse_rational(q) for q in row)
                for row in raw_matrix
            )
            initial = tuple(_parse_rational(q) for q in raw_initial)
            _require(all(len(row) == dim for row in matrix), "Malformed companion matrix")
            max_obs = ground_spec.get("max_observed_step", 0)
            _require(type(max_obs) is int and 0 <= max_obs <= MAX_STEP,
                     "Invalid max_observed_step")
            source_digest = ground_spec.get("source_ground_digest")
            _require(isinstance(source_digest, str) and len(source_digest) >= 16,
                     "TIME-010 requires source_ground_digest")
            epistemic = ground_spec.get("epistemic_status", "WITNESS_GROUNDED")
            _require(epistemic in ("WITNESS_GROUNDED", "PREFIX_GROUNDED", "HYPOTHESIS"),
                     "Invalid epistemic_status")

            body = {
                "schema": ADMISSION_SCHEMA,
                "provider_id": self.provider_id,
                "capability": TIME010_CAPABILITY,
                "status": "ADMITTED",
                "epistemic_status": epistemic,
                "source_ground_digest": source_digest,
                "dimension": dim,
                "transition_operator": [[_encode(q) for q in row] for row in matrix],
                "initial_state": [_encode(q) for q in initial],
                "max_observed_step": max_obs,
                "owner_epoch": 1,
            }
            ground_id = domain_digest(ADMISSION_SCHEMA, body)
            record = {**body, "ground_id": ground_id}
            self._grounds[ground_id] = _AdmittedGround(
                ground_id=ground_id,
                capability=TIME010_CAPABILITY,
                epistemic_status=epistemic,
                admission_record=record,
                matrix=matrix,
                initial=initial,
                max_observed_step=max_obs,
            )
            return record

        # CLT-008 retained trajectory Ground
        law_signature = ground_spec.get("law_signature")
        step_cost = ground_spec.get("step_cost", 1)
        capacity = ground_spec.get("capacity", 6000)
        epistemic = ground_spec.get("epistemic_status", "PREFIX_GROUNDED")
        _require(epistemic in ("WITNESS_GROUNDED", "PREFIX_GROUNDED", "HYPOTHESIS"),
                 "Invalid epistemic_status")
        atlas = RetainedTrajectoryAtlas(
            step_fn=step_fn,  # type: ignore[arg-type]
            law_signature=law_signature,  # type: ignore[arg-type]
            step_cost=step_cost,
            capacity=capacity,
        )
        body = {
            "schema": ADMISSION_SCHEMA,
            "provider_id": self.provider_id,
            "capability": CLT008_CAPABILITY,
            "status": "ADMITTED",
            "epistemic_status": epistemic,
            "law_digest": atlas.law_digest,
            "step_cost": step_cost,
            "capacity": capacity,
            "owner_epoch": 1,
        }
        ground_id = domain_digest(ADMISSION_SCHEMA, body)
        record = {**body, "ground_id": ground_id}
        self._grounds[ground_id] = _AdmittedGround(
            ground_id=ground_id,
            capability=CLT008_CAPABILITY,
            epistemic_status=epistemic,
            admission_record=record,
            atlas=atlas,
        )
        return record

    def _get(self, ground_id: str) -> _AdmittedGround:
        _require(isinstance(ground_id, str) and ground_id in self._grounds,
                 f"Unknown or unadmitted ground_id: {ground_id}")
        return self._grounds[ground_id]

    def observe(self, ground_id: str, query: dict[str, Any] | None = None) -> dict[str, Any]:
        """Observe current Ground metadata, epoch, or retained CLT-008 coordinate."""
        entry = self._get(ground_id)
        q = query or {}
        assert_zero_float(q, "observe_query")
        if entry.capability == TIME010_CAPABILITY:
            body: dict[str, Any] = {
                "schema": OBSERVATION_SCHEMA,
                "ground_id": ground_id,
                "capability": entry.capability,
                "epistemic_status": entry.epistemic_status,
                "owner_epoch": entry.epoch,
                "committed_head": entry.committed_head,
                "dimension": len(entry.initial or ()),
                "max_observed_step": entry.max_observed_step,
            }
        else:
            assert entry.atlas is not None
            state_query = q.get("state")
            state_info = entry.atlas.lookup(state_query) if state_query is not None else None
            body = {
                "schema": OBSERVATION_SCHEMA,
                "ground_id": ground_id,
                "capability": entry.capability,
                "epistemic_status": entry.epistemic_status,
                "owner_epoch": entry.epoch,
                "committed_head": entry.committed_head,
                "law_digest": entry.atlas.law_digest,
                "retained_states": len(entry.atlas.index),
                "retained_segments": len(entry.atlas.segments),
                "retained_edges": entry.atlas.edges,
                "state_lookup": state_info,
            }
        return {**body, "observation_digest": domain_digest(OBSERVATION_SCHEMA, body)}

    def advance(
        self,
        ground_id: str,
        intention: dict[str, Any],
        *,
        budget: int = 100_000,
        allow_projection: bool = False,
    ) -> dict[str, Any]:
        """Execute an intention step on an admitted TIME-010 or CLT-008 Ground."""
        entry = self._get(ground_id)
        _require(isinstance(intention, dict), "intention must be a dict")
        assert_zero_float(intention, "intention")
        _require(type(budget) is int and budget >= 0, "budget must be a non-negative int")

        if entry.capability == TIME010_CAPABILITY:
            step = intention.get("step")
            output_index = intention.get("output_index", 0)
            _require(type(step) is int and 0 <= step <= MAX_STEP,
                     "TIME-010 step must be an int in [0, MAX_STEP]")
            if step > entry.max_observed_step and not allow_projection:
                raise ValueError(
                    "TIME-010 refused future projection without explicit allow_projection=True"
                )
            assert entry.matrix is not None and entry.initial is not None
            result = _native_compute(entry.matrix, entry.initial, step, output_index)
            _require(result["matrix_products"] <= budget,
                     "TIME-010 matrix-product work exceeded declared budget")
            evidence_status = (
                "WITNESSED_INTERVAL" if step <= entry.max_observed_step else "PROJECTED_FUTURE"
            )
            body = {
                "schema": ADVANCE_SCHEMA,
                "ground_id": ground_id,
                "capability": TIME010_CAPABILITY,
                "owner_epoch": entry.epoch,
                "status": "EXACT",
                "evidence_status": evidence_status,
                "step": step,
                "output_index": output_index,
                "result": result,
            }
            return {**body, "advance_digest": domain_digest(ADVANCE_SCHEMA, body)}

        # CLT-008 retained trajectory navigation
        assert entry.atlas is not None
        anchor = intention.get("anchor")
        horizon = intention.get("horizon")
        quantum = intention.get("quantum")
        nav = entry.atlas.navigate(
            anchor=anchor,  # type: ignore[arg-type]
            horizon=horizon,  # type: ignore[arg-type]
            budget=budget,
            quantum=quantum,
        )
        body = {
            "schema": ADVANCE_SCHEMA,
            "ground_id": ground_id,
            "capability": CLT008_CAPABILITY,
            "owner_epoch": entry.epoch,
            "status": nav["status"],
            "evidence_status": "EXACT_TRAJECTORY" if nav["status"] == "EXACT" else "UNRESOLVED",
            "navigation": nav,
        }
        return {**body, "advance_digest": domain_digest(ADVANCE_SCHEMA, body)}

    def commit_fenced(
        self,
        ground_id: str,
        advance_receipt: dict[str, Any],
        *,
        expected_head: str | None,
        owner_epoch: int,
    ) -> dict[str, Any]:
        """Epoch-fenced pure commitment emitting a `vl.key-state-capsule.v1`-compatible capsule.

        Fail-closed gates:
        - `ground_id` must match the admitted Ground and receipt.
        - `owner_epoch` must equal the Ground's current epoch (stale epochs refuse).
        - `expected_head` must match `committed_head` (prevents lost-update races).
        - `advance_receipt` digest must verify and status must be `EXACT` (unresolved
          or `HYPOTHESIS`-only runs cannot mutate the committed head).
        """
        entry = self._get(ground_id)
        _require(isinstance(advance_receipt, dict), "advance_receipt must be a dict")
        assert_zero_float(advance_receipt, "advance_receipt")
        _require(advance_receipt.get("ground_id") == ground_id, "Receipt ground_id mismatch")
        _require(entry.epistemic_status in ("WITNESS_GROUNDED", "PREFIX_GROUNDED"),
                 "HYPOTHESIS-only Ground cannot commit a fenced capsule")
        _require(type(owner_epoch) is int and owner_epoch == entry.epoch,
                 "Stale or mismatched owner_epoch refused")
        _require(expected_head == entry.committed_head,
                 "Stale expected_head refused")
        _require(advance_receipt.get("status") == "EXACT",
                 "Cannot commit unresolved (PAUSED/MEMORY) advance receipt")

        recorded_digest = advance_receipt.get("advance_digest")
        check_body = {k: v for k, v in advance_receipt.items() if k != "advance_digest"}
        _require(
            recorded_digest == domain_digest(ADVANCE_SCHEMA, check_body),
            "Tampered advance_receipt digest refused",
        )

        next_epoch = entry.epoch + 1
        capsule_body = {
            "schema": CAPSULE_SCHEMA,
            "capsule_compat": CAPSULE_COMPAT,
            "provider_id": self.provider_id,
            "ground_id": ground_id,
            "capability": entry.capability,
            "epistemic_status": entry.epistemic_status,
            "previous_head": entry.committed_head,
            "committed_epoch": owner_epoch,
            "next_epoch": next_epoch,
            "advance_digest": recorded_digest,
            "effect_mode": "pure",
        }
        capsule_head = domain_digest(CAPSULE_SCHEMA, capsule_body)
        capsule = {**capsule_body, "capsule_head": capsule_head}

        entry.committed_head = capsule_head
        entry.epoch = next_epoch
        entry.history.append(capsule)
        return capsule

    def audit_trajectory(
        self, ground_id: str, oracle_step_fn: Callable[[int], int]
    ) -> dict[str, Any]:
        """Run independent edge-by-edge audit on an admitted CLT-008 Ground."""
        entry = self._get(ground_id)
        _require(entry.capability == CLT008_CAPABILITY and entry.atlas is not None,
                 "audit_trajectory requires a CLT-008 Ground")
        return entry.atlas.audit(oracle_step_fn)
