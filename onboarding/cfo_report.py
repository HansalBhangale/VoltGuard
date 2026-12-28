from datetime import datetime
from typing import Any
import uuid


def _minimal_pdf_fallback(lines: list[str]) -> bytes:
    """Zero-dependency valid single-page PDF fallback if PyMuPDF is unavailable."""
    safe = [ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")[:95] for ln in lines[:48]]
    content_ops = ["BT", "/F1 10 Tf", "48 750 Td", "14 TL"]
    for idx, ln in enumerate(safe):
        content_ops.append(f"({ln}) Tj" if idx == 0 else f"T* ({ln}) Tj")
    content_ops.append("ET")
    stream = "\n".join(content_ops).encode("latin-1", errors="replace")

    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode() + stream + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


def build_cfo_pdf_report(analysis: dict[str, Any]) -> bytes:
    """Render an executive CFO BESS Feasibility & 4Q-SOCP Audit PDF report."""
    spec = analysis["compiled_spec"]
    tariff = spec["tariff"]
    cur = tariff.get("currency_symbol", "$")
    basis = tariff.get("billing_basis", "kVA")
    rec = analysis["recommended_bess"]
    audit = analysis["data_audit"]
    wd = analysis["watchdog"]
    assump = analysis["assumptions"]

    def _money(v: float) -> str:
        return f"{cur}{round(v):,}"

    try:
        import fitz  # type: ignore

        doc = fitz.open()
        page = doc.new_page(width=595, height=842)  # A4 portrait

        ink = (0.08, 0.09, 0.11)
        mute = (0.36, 0.40, 0.45)
        line = (0.88, 0.89, 0.91)
        bg_light = (0.93, 0.94, 0.95)
        teal = (0.055, 0.518, 0.463)
        orange = (0.85, 0.28, 0.06)

        # Dark graphite header bar
        page.draw_rect(fitz.Rect(0, 0, 595, 92), color=ink, fill=ink)
        page.insert_text((36, 36), "VOLTGUARD  |  4-QUADRANT BESS FEASIBILITY REPORT", fontsize=14, fontname="helv", color=(1, 1, 1))
        page.insert_text(
            (36, 58),
            f"Plant: {analysis['plant_name']}   |   Utility: {tariff['utility_name']} ({basis} billing)",
            fontsize=10,
            fontname="helv",
            color=(0.67, 0.70, 0.75),
        )
        page.insert_text(
            (36, 76),
            f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}   |   Analyzed window: {audit['window_start']} to {audit['window_end']} ({audit['history_days']} days uploaded)",
            fontsize=8.5,
            fontname="helv",
            color=(0.67, 0.70, 0.75),
        )

        # Executive Recommendation Strip
        y = 112
        page.draw_rect(fitz.Rect(36, y, 559, y + 78), color=line, fill=bg_light)
        page.insert_text((48, y + 20), "RECOMMENDED 4-QUADRANT BATTERY CONFIGURATION", fontsize=9, fontname="helv", color=mute)
        page.insert_text(
            (48, y + 44),
            f"{rec['capacity_kwh']:.0f} kWh / {rec['s_max_kva']:.0f} kVA  —  Expected {_money(rec['expected_annual_savings_usd'])}/yr",
            fontsize=15,
            fontname="helv",
            color=ink,
        )
        pb_str = f"{rec['simple_payback_years']:.2f} years" if rec["simple_payback_years"] is not None else "N/A"
        page.insert_text(
            (48, y + 64),
            f"CapEx: {_money(rec['capex_usd'])} ({cur}{assump['capex_per_kwh']}/kWh)   |   Simple Payback: {pb_str}   |   Peak cut: {rec['peak_cut']:.1f} {basis}   |   PF < {tariff['pf_penalty_threshold']:.2f}: {rec['baseline_pf_violation_pct']:.1f}% -> {rec['optimized_pf_violation_pct']:.2f}%",
            fontsize=8.8,
            fontname="helv",
            color=teal,
        )

        # Compiled Tariff & Governance Summary
        y = 212
        page.insert_text((36, y), "1. Compiled Utility Tariff & Operating Lifecycle", fontsize=11.5, fontname="helv", color=ink)
        y += 16
        tariff_lines = [
            f"Compiler engine: {spec['compiler_engine']} (confidence {spec['confidence_pct']:.0f}%)",
            f"Monthly demand charge: {cur}{tariff['demand_charge_per_kva']:.2f} per {basis}   |   PF surcharge: {cur}{tariff['pf_penalty_per_kvarh']:.3f}/kVArh below {tariff['pf_penalty_threshold']:.2f} PF",
            f"ToU energy rates: On-peak {cur}{tariff['on_peak_rate']:.3f}  |  Mid-peak {cur}{tariff['mid_peak_rate']:.3f}  |  Off-peak {cur}{tariff['off_peak_rate']:.3f} per kWh",
            f"Onboarding stage: {audit['lifecycle_stage']} ({audit['history_days']} of {audit['promotion_threshold_days']} days for site XGBoost promotion)",
            f"SCADA PQ Watchdog: {wd['dispatch_safety_mode']} — {wd['safety_reason'][:90]}",
        ]
        for ln in tariff_lines:
            page.insert_text((36, y), ln, fontsize=9, fontname="helv", color=mute)
            y += 14

        # 4-Config CLARABEL 4Q-SOCP Sizing Table
        y += 14
        page.insert_text((36, y), "2. Four-Configuration CLARABEL 4Q-SOCP Sizing Sweep", fontsize=11.5, fontname="helv", color=ink)
        y += 8
        page.insert_text(
            (36, y + 10),
            f"Expected savings reflect {assump['realized_capture_ratio_pct']:.1f}% verified DFL-Conformal capture of the CLARABEL physics ceiling.",
            fontsize=8.5,
            fontname="helv",
            color=mute,
        )
        y += 24

        headers = ["BESS Size", "CapEx", f"Peak ({basis})", "Peak Cut", "PF Viol %", "Expected / yr", "Payback", "4Q Circle"]
        col_x = [36, 134, 206, 272, 336, 404, 480, 526]
        page.draw_rect(fitz.Rect(36, y - 12, 559, y + 6), color=line, fill=bg_light)
        for cx, h in zip(col_x, headers):
            page.insert_text((cx, y), h, fontsize=8.5, fontname="helv", color=ink)
        y += 18

        for row in analysis["sizing_sweep"]:
            is_rec = row["capacity_kwh"] == rec["capacity_kwh"] and row["s_max_kva"] == rec["s_max_kva"]
            if is_rec:
                page.draw_rect(fitz.Rect(36, y - 11, 559, y + 5), color=teal, fill=(0.91, 0.96, 0.95))
            vals = [
                f"{row['capacity_kwh']:.0f} kWh / {row['s_max_kva']:.0f} kVA",
                _money(row["capex_usd"]),
                f"{row['optimized_peak']:.1f}",
                f"-{row['peak_cut']:.1f}",
                f"{row['optimized_pf_violation_pct']:.2f}%",
                _money(row["expected_annual_savings_usd"]),
                f"{row['simple_payback_years']:.2f}y" if row["simple_payback_years"] is not None else "—",
                "PASS" if row["circle_compliant"] else "FAIL",
            ]
            for cx, val in zip(col_x, vals):
                c = orange if val == "FAIL" else (teal if val == "PASS" else ink)
                page.insert_text((cx, y), val, fontsize=8.5, fontname="helv", color=c)
            page.draw_line((36, y + 5), (559, y + 5), color=line, width=0.5)
            y += 18

        # Shift constraints & Extracted Clauses
        y += 16
        page.insert_text((36, y), "3. Extracted Tariff Clauses & Operational Shift Notes", fontsize=11.5, fontname="helv", color=ink)
        y += 16
        for cl in spec.get("extracted_clauses", [])[:5]:
            page.insert_text((42, y), f"- {cl[:96]}", fontsize=8.8, fontname="helv", color=mute)
            y += 13
        for sc in spec.get("shift_constraints", [])[:4]:
            page.insert_text(
                (42, y),
                f"- [{sc['action']}] {sc['start_hour']:02d}:00-{sc['end_hour']:02d}:00: {sc['notes'][:80]}",
                fontsize=8.8,
                fontname="helv",
                color=ink,
            )
            y += 13

        # Footer
        page.draw_line((36, 798), (559, 798), color=line, width=0.8)
        page.insert_text(
            (36, 814),
            "VoltGuard Industrial 4-Quadrant EMS  |  Physics-verified via CLARABEL SOCP (P^2 + Q^2 <= S_max^2)",
            fontsize=8,
            fontname="helv",
            color=mute,
        )

        pdf_bytes = doc.tobytes()
        doc.close()
        return pdf_bytes
    except ImportError:
        lines = [
            f"VOLTGUARD CFO FEASIBILITY REPORT - {analysis['plant_name']}",
            f"Utility: {tariff['utility_name']} ({basis} billing) | Demand: {cur}{tariff['demand_charge_per_kva']}/{basis}",
            f"Recommended BESS: {rec['capacity_kwh']} kWh / {rec['s_max_kva']} kVA | CapEx: {_money(rec['capex_usd'])}",
            f"Expected Annual Savings: {_money(rec['expected_annual_savings_usd'])} | Simple Payback: {rec['simple_payback_years']} yrs",
            f"Peak Cut: {rec['peak_cut']} {basis} | PF Violations: {rec['baseline_pf_violation_pct']}% -> {rec['optimized_pf_violation_pct']}%",
            f"Lifecycle: {audit['lifecycle_stage']} ({audit['history_days']} days) | Watchdog: {wd['dispatch_safety_mode']}",
        ]
        return _minimal_pdf_fallback(lines)


_CFO_REPORT_CACHE: dict[str, tuple[str, bytes]] = {}


def store_cfo_report(plant_name: str, pdf_bytes: bytes, max_entries: int = 25) -> str:
    """Store a generated CFO PDF in the shared in-memory cache and return its report_id."""
    report_id = uuid.uuid4().hex[:12]
    safe_name = "".join(c if c.isalnum() else "_" for c in plant_name).strip("_") or "plant"
    _CFO_REPORT_CACHE[report_id] = (f"VoltGuard_CFO_Report_{safe_name}.pdf", pdf_bytes)
    while len(_CFO_REPORT_CACHE) > max_entries:
        _CFO_REPORT_CACHE.pop(next(iter(_CFO_REPORT_CACHE)))
    return report_id


def get_stored_cfo_report(report_id: str) -> tuple[str, bytes] | None:
    """Retrieve (filename, pdf_bytes) for a previously generated CFO report."""
    return _CFO_REPORT_CACHE.get(report_id)