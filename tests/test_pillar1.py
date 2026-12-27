import json
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app
from onboarding.bill_compiler import SAMPLE_SHIFT_NOTES, SAMPLE_UTILITY_BILL_TEXT, compile_utility_bill
from onboarding.byod_pipeline import generate_sample_factory_csv, ingest_byod_csv

client = TestClient(app)


def test_bill_compiler_extracts_tariff_and_shifts():
    spec = compile_utility_bill(
        bill_text=SAMPLE_UTILITY_BILL_TEXT,
        shift_notes=SAMPLE_SHIFT_NOTES,
        plant_name="Apex Precision Foundry",
        provider="regex",
    )
    assert spec.tariff.billing_basis == "kVA"
    assert spec.tariff.demand_charge_per_kva == 21.5
    assert spec.tariff.on_peak_rate == 0.29
    assert spec.tariff.pf_penalty_threshold == 0.90
    assert spec.tariff.pf_penalty_per_kvarh == 0.05
    assert len(spec.shift_constraints) == 2


def test_byod_csv_ingestor_derives_q_from_pf_and_converts_kwh():
    ts = pd.date_range("2026-11-01", periods=96, freq="15min")
    df = pd.DataFrame({
        "Date": ts.strftime("%Y-%m-%d %H:%M"),
        "Usage_kWh": np.full(96, 50.0),  # 50 kWh per 15-min = 200 kW
        "Power_Factor": np.full(96, 85.0),  # Percentage scale -> 0.85
    })
    out = ingest_byod_csv(df.to_csv(index=False).encode("utf-8"))
    assert out["intervals"] == 96
    assert out["lifecycle_stage"] == "COLD_START_ZERO_SHOT"
    assert np.allclose(out["p_kw"], 200.0)
    expected_q = 200.0 * np.tan(np.arccos(0.85))
    assert np.allclose(out["q_kvar"], expected_q, rtol=1e-2)


def test_onboarding_end_to_end_api_and_cfo_pdf():
    # 1. Compile tariff
    r_comp = client.post(
        "/api/onboarding/compile-tariff",
        data={
            "plant_name": "Apex Precision Foundry",
            "bill_text": SAMPLE_UTILITY_BILL_TEXT,
            "shift_notes": SAMPLE_SHIFT_NOTES,
            "provider": "regex",
        },
    )
    assert r_comp.status_code == 200
    spec_json = r_comp.json()
    assert spec_json["tariff"]["demand_charge_per_kva"] == 21.5

    # 2. Upload 14-day CSV & run 4-config CLARABEL 4Q-SOCP sweep
    csv_bytes = generate_sample_factory_csv(days=14).encode("utf-8")
    r_an = client.post(
        "/api/onboarding/analyze-plant",
        data={
            "compiled_spec_json": json.dumps(spec_json),
            "capex_per_kwh": "320",
            "max_payback_years": "4.0",
        },
        files={"meter_csv": ("factory_14d.csv", csv_bytes, "text/csv")},
    )
    assert r_an.status_code == 200
    body = r_an.json()
    assert len(body["sizing_sweep"]) == 4
    assert body["recommended_bess"]["circle_compliant"] is True
    assert body["recommended_bess"]["expected_annual_savings_usd"] > 0.0
    assert body["recommended_bess"]["optimized_pf_violation_pct"] < body["recommended_bess"]["baseline_pf_violation_pct"]
    assert body["data_audit"]["lifecycle_stage"] == "COLD_START_ZERO_SHOT"

    # 3. Download generated CFO PDF report
    r_pdf = client.get(f"/api/onboarding/report/{body['report_id']}")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF-")