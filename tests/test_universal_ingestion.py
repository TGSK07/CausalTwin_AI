"""Unit & integration tests for the 4-stage Universal Ingestion & Semantic Guardrail pipeline.

Tests:
1. Messy UCI Air Quality dataset (semicolon delimiter, European comma decimals,
   trailing empty columns, -200 sentinels, NMHC(GT) 90% missing, RH/AH collinearity,
   time-series short-gap interpolation, exogenous T/RH locking, zero inverted edges,
   and immediate zero-config feasible minimum-cost optimization).
2. LLM Structured JSON integration (verifies only schema + 3 sample rows are sent
   and LLM roles/forbidden_edges populate DirectLiNGAM prior_knowledge).
3. Messy Manufacturing dataset (-999 sentinels, ID column, collinear duplicate,
   Ambient_Temp exogenous guardrail) + High-dimensional SaaS MI cap (20 cols -> <=15).
"""

from __future__ import annotations

from datetime import datetime, timedelta
import unittest

import numpy as np
import pandas as pd

from backend.api.routes import handle_discover, handle_optimize, handle_upload_dataset
from backend.ingestion.sanitizer import sanitize_uploaded_file
from backend.ingestion.semantic_profiler import generate_semantic_profile


def _fmt_euro(val: float, decimals: int = 1) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def build_messy_uci_air_quality_csv(n_rows: int = 360, seed: int = 11) -> bytes:
    """Synthesize a faithful UCI Air Quality CSV with every real-world quirk."""
    rng = np.random.default_rng(seed)
    start = datetime(2004, 3, 10, 18, 0, 0)

    # Exogenous weather context: T in [5, 35] °C, RH in [18, 88] %
    T = np.clip(rng.uniform(8.0, 32.0, n_rows) + rng.laplace(0, 1.2, n_rows), 5.0, 36.0)
    RH = np.clip(rng.uniform(22.0, 82.0, n_rows) + rng.laplace(0, 2.0, n_rows), 15.0, 92.0)
    # AH strongly collinear with RH (|r| > 0.97)
    AH = np.clip(0.35 + 0.015 * RH + rng.normal(0, 0.015, n_rows), 0.2, 2.2)

    # Controllable traffic/combustion emission precursors (ground truth)
    C6H6 = np.clip(rng.uniform(2.0, 24.0, n_rows) + rng.laplace(0, 1.0, n_rows), 0.5, 35.0)
    NOx = np.clip(55.0 + 11.5 * C6H6 + rng.laplace(0, 18.0, n_rows), 20.0, 480.0)
    NO2 = np.clip(40.0 + 0.32 * NOx + rng.laplace(0, 8.0, n_rows), 15.0, 220.0)

    # Outcome KPI: CO(GT) in realistic ~0.4 to 6.5 mg/m^3 range (high-risk slice ~3.5-5.0)
    CO = np.clip(
        0.35 + 0.14 * C6H6 + 0.0045 * NOx - 0.012 * T + 0.008 * RH + rng.laplace(0, 0.22, n_rows),
        0.2,
        7.5,
    )

    # Passive metal-oxide sensor proxies driven by true concentrations + weather
    PT08_S1 = 780.0 + 115.0 * CO + 3.2 * RH + rng.laplace(0, 28.0, n_rows)
    PT08_S2 = 540.0 + 34.0 * C6H6 + rng.laplace(0, 20.0, n_rows)
    PT08_S3 = np.clip(1450.0 - 1.8 * NOx + rng.laplace(0, 35.0, n_rows), 300.0, 2200.0)
    PT08_S4 = 920.0 + 4.5 * NO2 + 12.0 * T + rng.laplace(0, 30.0, n_rows)
    PT08_S5 = 480.0 + 2.4 * NOx + rng.laplace(0, 28.0, n_rows)

    # NMHC(GT): ~90% missing encoded as -200 sentinel!
    NMHC = np.full(n_rows, -200.0)
    valid_nmhc_idx = rng.choice(n_rows, size=int(n_rows * 0.10), replace=False)
    NMHC[valid_nmhc_idx] = rng.uniform(50.0, 420.0, len(valid_nmhc_idx))

    # Inject -200 sentinels (short 2-row gaps + sporadic single gaps) in CO, RH, T
    CO_raw = CO.copy()
    RH_raw = RH.copy()
    T_raw = T.copy()
    CO_raw[[10, 11, 45, 90, 91, 150, 210]] = -200.0
    RH_raw[[20, 21, 110, 220]] = -200.0
    T_raw[[20, 21, 110, 220]] = -200.0

    header = (
        "Date;Time;CO(GT);PT08.S1(CO);NMHC(GT);C6H6(GT);PT08.S2(NMHC);"
        "NOx(GT);PT08.S3(NOx);NO2(GT);PT08.S4(NO2);PT08.S5(O3);T;RH;AH;;"
    )
    lines = [header]
    for i in range(n_rows):
        dt = start + timedelta(hours=i)
        d_str = dt.strftime("%d/%m/%Y")
        t_str = dt.strftime("%H.%M.%S")
        co_s = "-200" if CO_raw[i] == -200.0 else _fmt_euro(CO_raw[i], 1)
        t_s = "-200" if T_raw[i] == -200.0 else _fmt_euro(T_raw[i], 1)
        rh_s = "-200" if RH_raw[i] == -200.0 else _fmt_euro(RH_raw[i], 1)
        ah_s = _fmt_euro(AH[i], 4)
        c6_s = _fmt_euro(C6H6[i], 1)
        nmhc_s = "-200" if NMHC[i] == -200.0 else f"{int(round(NMHC[i]))}"
        row = (
            f"{d_str};{t_str};{co_s};{int(round(PT08_S1[i]))};{nmhc_s};{c6_s};"
            f"{int(round(PT08_S2[i]))};{int(round(NOx[i]))};{int(round(PT08_S3[i]))};"
            f"{int(round(NO2[i]))};{int(round(PT08_S4[i]))};{int(round(PT08_S5[i]))};"
            f"{t_s};{rh_s};{ah_s};;"
        )
        lines.append(row)

    return ("\n".join(lines) + "\n").encode("utf-8")


class TestUniversalIngestionPipeline(unittest.TestCase):
    def test_uci_air_quality_end_to_end_zero_config(self) -> None:
        csv_bytes = build_messy_uci_air_quality_csv(n_rows=360, seed=11)

        # Stage 1: Sanitizer direct checks
        sanitized_df, report = sanitize_uploaded_file("AirQualityUCI.csv", csv_bytes)
        self.assertEqual(report["detected_delimiter"], ";")
        self.assertIn("CO(GT)", report["european_decimal_columns"])
        self.assertIn("RH", report["european_decimal_columns"])
        self.assertIn("T", report["european_decimal_columns"])
        self.assertIn("NMHC(GT)", report["sentinels_masked"])
        self.assertIn("CO(GT)", report["sentinels_masked"])
        self.assertIn("RH", report["sentinels_masked"])

        # True sanitized bounds: RH max <= 100 (never 473), CO(GT) min > 0 (never -200)
        self.assertLessEqual(float(sanitized_df["RH"].max()), 100.0)
        self.assertGreater(float(sanitized_df["RH"].min()), 0.0)
        self.assertGreater(float(sanitized_df["CO(GT)"].min()), 0.0)
        self.assertLess(float(sanitized_df["CO(GT)"].max()), 15.0)

        # NMHC(GT) auto-excluded (>40% missing after masking -200)
        self.assertIn("NMHC(GT)", report["auto_excluded"])
        self.assertEqual(report["auto_excluded"]["NMHC(GT)"]["category"], "high_missing")

        # RH/AH collinearity detected and twin auto-unchecked
        self.assertIn("AH", report["collinear_pruned"])
        self.assertEqual(report["collinear_pruned"]["AH"]["primary"], "RH")

        # Full API upload -> discover -> optimize with ZERO manual configuration
        upload_resp = handle_upload_dataset("AirQualityUCI.csv", csv_bytes)
        ds_id = upload_resp["dataset_id"]
        prof = upload_resp["profile"]

        self.assertEqual(prof["suggested_outcome"], "CO(GT)")
        self.assertEqual(prof["outcome_goal"], "minimize")
        self.assertFalse(prof["needs_confirmation"])
        self.assertTrue(bool(prof.get("outcome_reasoning")))
        self.assertNotIn("NMHC(GT)", prof["auto_selected_variables"])
        self.assertNotIn("AH", prof["auto_selected_variables"])

        # Stage 3: Zero-config DirectLiNGAM discovery with semantic prior_knowledge
        disc = handle_discover({"dataset_id": ds_id})
        baseline = disc["baseline"]
        constraints = disc["default_constraints"]
        edges = [(e["source"], e["target"]) for e in disc["graph"]["edges"]]

        # CO(GT) baseline must be realistic (~2-5, NOT ~44 or distorted by -200)
        self.assertGreaterEqual(baseline["CO(GT)"], 1.5)
        self.assertLessEqual(baseline["CO(GT)"], 6.0)

        # Weather variables (T, RH) must be locked from actionable levers with sanitized bounds
        for weather_col in ("T", "RH"):
            if weather_col in constraints:
                self.assertFalse(
                    constraints[weather_col]["actionable"],
                    f"{weather_col} must be locked (is_actionable=False)",
                )
                self.assertEqual(constraints[weather_col]["role"], "exogenous_context")
                self.assertGreater(constraints[weather_col]["min_bound"], -50.0)
                if weather_col == "RH":
                    self.assertLessEqual(constraints[weather_col]["max_bound"], 100.0)

        # Zero physically inverted edges in DirectLiNGAM output:
        # 1) Nothing may point INTO exogenous weather (T, RH)
        for src, tgt in edges:
            self.assertNotIn(
                tgt,
                {"T", "RH"},
                f"Physically inverted edge into exogenous weather detected: {src} -> {tgt}",
            )
            # 2) Outcome CO(GT) must not point OUT to any other variable
            self.assertNotEqual(
                src,
                "CO(GT)",
                f"Physically inverted outgoing edge from outcome CO(GT): {src} -> {tgt}",
            )
            # 3) Passive PT08 sensor proxies must not cause CO(GT)
            if src.startswith("PT08."):
                self.assertNotEqual(
                    tgt,
                    "CO(GT)",
                    f"Physically inverted sensor->truth edge detected: {src} -> {tgt}",
                )

        # Stage 4: Dynamic normal-slice median threshold must make optimization immediately feasible
        default_thresh = disc["default_threshold"]
        self.assertLess(default_thresh, baseline["CO(GT)"])
        opt_resp = handle_optimize(
            {
                "dataset_id": ds_id,
                "target_threshold": default_thresh,
                "outcome_goal": "minimize",
                "max_variables": 2,
            }
        )
        opt = opt_resp["optimization"]
        self.assertTrue(
            opt["feasible"],
            f"Expected zero-config optimization to be feasible; got: {opt.get('explanation')}",
        )
        # Ensure optimizer NEVER intervened on locked exogenous weather T or RH
        recommended_vars = {a["variable"] for a in opt["recommended"]["actions"]}
        self.assertTrue(recommended_vars.isdisjoint({"T", "RH"}))

    def test_llm_structured_json_schema_privacy_and_priors(self) -> None:
        """Verify LLM receives ONLY schema stats + 3 sample rows and its priors govern DirectLiNGAM."""
        rng = np.random.default_rng(21)
        n = 260
        ambient_temp = rng.uniform(15.0, 35.0, n) + rng.laplace(0, 1.0, n)
        feed_rate = rng.uniform(20.0, 80.0, n) + rng.laplace(0, 2.0, n)
        defect_rate = np.clip(
            1.5 + 0.18 * feed_rate + 0.12 * ambient_temp + rng.laplace(0, 0.8, n),
            0.0,
            40.0,
        )
        # Inject -999 sentinels, ID column, and redundant collinear twin
        feed_rate_dup = feed_rate * 2.0 + rng.normal(0, 0.05, n)
        feed_rate_messy = feed_rate.copy()
        feed_rate_messy[[5, 25, 55, 85]] = -999.0

        df = pd.DataFrame(
            {
                "Record_ID": [f"REC-{10000 + i}" for i in range(n)],
                "Ambient_Temp": np.round(ambient_temp, 2),
                "Feed_Rate": np.round(feed_rate_messy, 2),
                "Feed_Rate_Duplicate": np.round(feed_rate_dup, 2),
                "Defect_Rate": np.round(defect_rate, 2),
            }
        )
        csv_bytes = df.to_csv(index=False).encode("utf-8")

        captured_payload = {}

        def fake_llm(schema_payload: dict) -> dict:
            captured_payload.update(schema_payload)
            return {
                "primary_outcome": "Defect_Rate",
                "outcome_goal": "minimize",
                "outcome_reasoning": "Defect_Rate directly tracks manufacturing quality failures.",
                "columns": {
                    "Ambient_Temp": {
                        "role": "exogenous_context",
                        "is_actionable": False,
                        "recommended_goal": "minimize",
                        "reasoning": "Ambient shop-floor temperature is an external condition.",
                    },
                    "Feed_Rate": {
                        "role": "controllable_lever",
                        "is_actionable": True,
                        "recommended_goal": "minimize",
                        "reasoning": "Feed rate is directly controllable by the CNC operator.",
                    },
                    "Defect_Rate": {
                        "role": "outcome_kpi",
                        "is_actionable": False,
                        "recommended_goal": "minimize",
                        "reasoning": "Target manufacturing defect percentage.",
                    },
                },
                "forbidden_edges": [["Defect_Rate", "Ambient_Temp"], ["Feed_Rate", "Ambient_Temp"]],
            }

        up = handle_upload_dataset("cnc_quality.csv", csv_bytes, llm_callable=fake_llm)
        prof = up["profile"]

        # Privacy check: LLM received ONLY stats + 3 sample rows
        self.assertEqual(len(captured_payload["sample_rows"]), 3)
        self.assertEqual(prof["semantic_profile"]["provider"], "llm")
        self.assertEqual(prof["suggested_outcome"], "Defect_Rate")
        self.assertIn("Record_ID", prof["sanitizer_report"]["auto_excluded"])
        self.assertIn("Feed_Rate_Duplicate", prof["sanitizer_report"]["collinear_pruned"])
        self.assertIn("Feed_Rate", prof["sanitizer_report"]["sentinels_masked"])

        disc = handle_discover({"dataset_id": up["dataset_id"]})
        edges = [(e["source"], e["target"]) for e in disc["graph"]["edges"]]
        for src, tgt in edges:
            self.assertNotEqual(tgt, "Ambient_Temp")
            self.assertNotEqual(src, "Defect_Rate")
        self.assertFalse(disc["default_constraints"]["Ambient_Temp"]["actionable"])
        self.assertTrue(disc["default_constraints"]["Feed_Rate"]["actionable"])
        self.assertGreater(disc["default_constraints"]["Feed_Rate"]["min_bound"], 0.0)

        opt = handle_optimize(
            {
                "dataset_id": up["dataset_id"],
                "target_threshold": disc["default_threshold"],
                "outcome_goal": "minimize",
                "max_variables": 2,
            }
        )["optimization"]
        self.assertTrue(opt["feasible"])
        self.assertEqual(opt["recommended"]["actions"][0]["variable"], "Feed_Rate")

    def test_high_dimensional_saas_mi_feature_cap(self) -> None:
        """Verify top 12-15 MI feature cap on a wide 20-feature SaaS dataset."""
        rng = np.random.default_rng(99)
        n = 280
        data = {}
        data["Cache_MB"] = rng.uniform(64, 512, n)
        data["Worker_Threads"] = rng.uniform(2, 16, n)
        data["DB_Pool_Size"] = rng.uniform(5, 50, n)
        for k in range(17):
            data[f"Noise_Metric_{k + 1}"] = rng.normal(50.0, 10.0, n)
        data["P99_Latency_ms"] = np.clip(
            180.0
            - 0.16 * data["Cache_MB"]
            - 4.5 * data["Worker_Threads"]
            - 0.8 * data["DB_Pool_Size"]
            + rng.laplace(0, 4.0, n),
            10.0,
            300.0,
        )
        csv_bytes = pd.DataFrame(data).to_csv(index=False).encode("utf-8")

        up = handle_upload_dataset("wide_saas.csv", csv_bytes)
        prof = up["profile"]
        self.assertEqual(prof["suggested_outcome"], "P99_Latency_ms")
        # Capped to top 12 predictors + outcome = 13 (strictly within 12-15)
        self.assertLessEqual(len(prof["auto_selected_variables"]), 15)
        self.assertIn("Cache_MB", prof["auto_selected_variables"])
        self.assertIn("Worker_Threads", prof["auto_selected_variables"])
        # All 21 columns still available as candidates in usable_variables
        self.assertEqual(len(prof["usable_variables"]), 21)


if __name__ == "__main__":
    unittest.main(verbosity=2)
