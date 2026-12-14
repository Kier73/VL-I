"""Adversarial and functional tests for VL-I TIME-010 & CLT-008 capability provider."""
from __future__ import annotations

import unittest

from vli.capability_provider import (
    ADMISSION_SCHEMA,
    ADVANCE_SCHEMA,
    CAPSULE_COMPAT,
    CAPSULE_SCHEMA,
    CLT008_CAPABILITY,
    PROVIDER_SCHEMA,
    TIME010_CAPABILITY,
    VLICapabilityProvider,
    contains_float,
    domain_digest,
)


def _fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


class CapabilityProviderTest(unittest.TestCase):
    def setUp(self):
        self.provider = VLICapabilityProvider(provider_id="vl-i.test.provider")

    def test_manifest_is_zero_float_and_declares_abi(self):
        manifest = self.provider.provider_manifest()
        self.assertFalse(contains_float(manifest))
        self.assertEqual(manifest["schema"], PROVIDER_SCHEMA)
        self.assertEqual(manifest["capsule_compat"], CAPSULE_COMPAT)
        self.assertEqual(
            manifest["vlk_abi_methods"],
            ["admit", "observe", "advance", "commit_fenced"],
        )
        body = {k: v for k, v in manifest.items() if k != "manifest_digest"}
        self.assertEqual(manifest["manifest_digest"], domain_digest(PROVIDER_SCHEMA, body))

    def test_time010_exact_rational_companion_and_fenced_commit(self):
        # Fibonacci companion matrix [[1, 1], [1, 0]] with initial [1, 0] -> state_k = [F_{k+1}, F_k]
        spec = {
            "capability": TIME010_CAPABILITY,
            "source_ground_digest": "a" * 64,
            "transition_operator": [
                [{"num": 1, "den": 1}, {"num": 1, "den": 1}],
                [{"num": 1, "den": 1}, {"num": 0, "den": 1}],
            ],
            "initial_state": [{"num": 1, "den": 1}, {"num": 0, "den": 1}],
            "max_observed_step": 10,
            "epistemic_status": "WITNESS_GROUNDED",
        }
        admitted = self.provider.admit(spec)
        self.assertFalse(contains_float(admitted))
        self.assertEqual(admitted["schema"], ADMISSION_SCHEMA)
        gid = admitted["ground_id"]

        obs = self.provider.observe(gid)
        self.assertFalse(contains_float(obs))
        self.assertEqual(obs["owner_epoch"], 1)
        self.assertIsNone(obs["committed_head"])

        # Within witnessed interval -> exact without allow_projection
        adv1 = self.provider.advance(gid, {"step": 10, "output_index": 1}, budget=64)
        self.assertFalse(contains_float(adv1))
        self.assertEqual(adv1["status"], "EXACT")
        self.assertEqual(adv1["evidence_status"], "WITNESSED_INTERVAL")
        self.assertEqual(adv1["result"]["exact_value"], f"{_fib(10)}/1")
        self.assertEqual(adv1["result"]["source_transitions_replayed"], 0)

        # Future step without allow_projection must fail closed
        with self.assertRaises(ValueError):
            self.provider.advance(gid, {"step": 100, "output_index": 1}, budget=64)

        # Future step with explicit allow_projection=True succeeds via binary powering
        adv2 = self.provider.advance(
            gid, {"step": 100, "output_index": 1}, budget=64, allow_projection=True
        )
        self.assertFalse(contains_float(adv2))
        self.assertEqual(adv2["evidence_status"], "PROJECTED_FUTURE")
        self.assertEqual(adv2["result"]["exact_value"], f"{_fib(100)}/1")
        self.assertLessEqual(adv2["result"]["matrix_products"], 16)

        # Tight budget refuses
        with self.assertRaises(ValueError):
            self.provider.advance(
                gid, {"step": 100, "output_index": 1}, budget=1, allow_projection=True
            )

        # Commit fenced at epoch 1 -> advances epoch to 2
        cap1 = self.provider.commit_fenced(gid, adv1, expected_head=None, owner_epoch=1)
        self.assertFalse(contains_float(cap1))
        self.assertEqual(cap1["schema"], CAPSULE_SCHEMA)
        self.assertEqual(cap1["capsule_compat"], CAPSULE_COMPAT)
        self.assertEqual(cap1["committed_epoch"], 1)
        self.assertEqual(cap1["next_epoch"], 2)

        # Stale epoch 1 must refuse
        with self.assertRaises(ValueError):
            self.provider.commit_fenced(
                gid, adv2, expected_head=cap1["capsule_head"], owner_epoch=1
            )

        # Wrong expected_head must refuse
        with self.assertRaises(ValueError):
            self.provider.commit_fenced(gid, adv2, expected_head="0" * 64, owner_epoch=2)

        # Tampered advance digest must refuse
        tampered = {**adv2, "step": 99}
        with self.assertRaises(ValueError):
            self.provider.commit_fenced(
                gid, tampered, expected_head=cap1["capsule_head"], owner_epoch=2
            )

        # Valid epoch 2 commit succeeds
        cap2 = self.provider.commit_fenced(
            gid, adv2, expected_head=cap1["capsule_head"], owner_epoch=2
        )
        self.assertEqual(cap2["previous_head"], cap1["capsule_head"])
        self.assertEqual(cap2["next_epoch"], 3)

    def test_zero_float_and_hypothesis_gates(self):
        # Float in ground_spec refused
        with self.assertRaises(ValueError):
            self.provider.admit({
                "capability": TIME010_CAPABILITY,
                "source_ground_digest": "b" * 64,
                "transition_operator": [[1.0]],
                "initial_state": [1.0],
            })

        # HYPOTHESIS-only Ground can advance for inspection, but cannot commit_fenced
        admitted = self.provider.admit({
            "capability": TIME010_CAPABILITY,
            "source_ground_digest": "c" * 64,
            "transition_operator": [["2/1"]],
            "initial_state": ["3/1"],
            "max_observed_step": 5,
            "epistemic_status": "HYPOTHESIS",
        })
        gid = admitted["ground_id"]
        adv = self.provider.advance(gid, {"step": 3, "output_index": 0}, budget=10)
        self.assertEqual(adv["result"]["exact_value"], "24/1")
        with self.assertRaises(ValueError):
            self.provider.commit_fenced(gid, adv, expected_head=None, owner_epoch=1)

    def test_clt008_retained_trajectory_controls_and_audit(self):
        # Exact 6-state control from experiments/retained_trajectory_grounds/clt008.js
        table = [1, 2, 3, 4, 2, 4]
        step_fn = lambda x: table[x]

        admitted = self.provider.admit(
            {
                "capability": CLT008_CAPABILITY,
                "law_signature": "six-state-control",
                "step_cost": 1,
                "capacity": 20,
                "epistemic_status": "PREFIX_GROUNDED",
            },
            step_fn=step_fn,
        )
        self.assertFalse(contains_float(admitted))
        gid = admitted["ground_id"]

        # Prefix 0 -> 1 -> 2
        r1 = self.provider.advance(gid, {"anchor": 0, "horizon": 2}, budget=100)
        self.assertEqual(r1["status"], "EXACT")
        self.assertEqual(r1["navigation"]["result_state"], 2)

        # Second prefix 5 -> 4
        r2 = self.provider.advance(gid, {"anchor": 5, "horizon": 1}, budget=100)
        self.assertEqual(r2["status"], "EXACT")
        self.assertEqual(r2["navigation"]["result_state"], 4)

        # Cross-segment cycle at T = 10^12 + 39 -> 4
        horizon = 1_000_000_000_039
        r3 = self.provider.advance(gid, {"anchor": 0, "horizon": horizon}, budget=1000)
        self.assertFalse(contains_float(r3))
        self.assertEqual(r3["status"], "EXACT")
        self.assertEqual(r3["navigation"]["result_state"], 4)

        # Non-injective merge path from 5 at T = 10^12 + 39 -> 4
        r4 = self.provider.advance(gid, {"anchor": 5, "horizon": horizon}, budget=1000)
        self.assertEqual(r4["status"], "EXACT")
        self.assertEqual(r4["navigation"]["result_state"], 4)

        # Observe retained state coordinate
        obs = self.provider.observe(gid, {"state": 0})
        self.assertFalse(contains_float(obs))
        self.assertTrue(obs["state_lookup"]["present"])
        self.assertEqual(obs["state_lookup"]["segment_id"], 0)
        self.assertEqual(obs["state_lookup"]["offset"], 0)

        # Independent edge audit passes on true oracle, refuses altered oracle
        audit_ok = self.provider.audit_trajectory(gid, step_fn)
        self.assertTrue(audit_ok["verified"])
        self.assertGreater(audit_ok["audited_edges"], 0)
        with self.assertRaises(ValueError):
            self.provider.audit_trajectory(gid, lambda x: (table[x] + 1) % 6)

        # Changed law signature yields a distinct ground_id and law_digest
        admitted_alt = self.provider.admit(
            {
                "capability": CLT008_CAPABILITY,
                "law_signature": "six-state-control-v2",
                "step_cost": 1,
                "capacity": 20,
            },
            step_fn=step_fn,
        )
        self.assertNotEqual(admitted_alt["ground_id"], gid)
        self.assertNotEqual(admitted_alt["law_digest"], admitted["law_digest"])

        # Tight capacity triggers MEMORY refusal and cannot be committed
        small = self.provider.admit(
            {
                "capability": CLT008_CAPABILITY,
                "law_signature": "six-state-small",
                "step_cost": 1,
                "capacity": 2,
            },
            step_fn=step_fn,
        )
        r_mem = self.provider.advance(small["ground_id"], {"anchor": 0, "horizon": 10}, budget=100)
        self.assertEqual(r_mem["status"], "MEMORY")
        self.assertIsNone(r_mem["navigation"]["result_state"])
        with self.assertRaises(ValueError):
            self.provider.commit_fenced(
                small["ground_id"], r_mem, expected_head=None, owner_epoch=1
            )

        # Tight budget triggers PAUSED refusal and cannot be committed
        r_pause = self.provider.advance(
            admitted_alt["ground_id"], {"anchor": 0, "horizon": 10}, budget=2
        )
        self.assertEqual(r_pause["status"], "PAUSED")
        self.assertIsNone(r_pause["navigation"]["result_state"])
        with self.assertRaises(ValueError):
            self.provider.commit_fenced(
                admitted_alt["ground_id"], r_pause, expected_head=None, owner_epoch=1
            )


if __name__ == "__main__":
    unittest.main()
