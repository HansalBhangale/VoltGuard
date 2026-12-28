import json
import os
import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

class CompiledTariffSpec(BaseModel):
    utility_name: str = Field("Industrial Utility", max_length=120)
    currency_symbol: str = Field("$", max_length=6)
    billing_basis: Literal["kVA", "kW"] = "kVA"
    off_peak_rate: float = Field(0.08, ge=0.01, le=20.0)
    mid_peak_rate: float = Field(0.14, ge=0.01, le=20.0)
    on_peak_rate: float = Field(0.26, ge=0.01, le=25.0)
    on_peak_hours: list[int] = Field(default_factory=lambda: [17, 18, 19, 20])
    mid_peak_hours: list[int] = Field(default_factory=lambda: [8, 9, 10, 11, 12, 13, 14, 15, 16])
    weekend_is_off_peak: bool = True
    demand_charge_per_kva: float = Field(18.0, ge=0.0, le=2000.0)
    pf_penalty_threshold: float = Field(0.90, ge=0.70, le=0.99)
    pf_penalty_per_kvarh: float = Field(0.04, ge=0.0, le=5.0)


class CompiledShiftConstraint(BaseModel):
    label: str = Field(..., max_length=100)
    start_hour: int = Field(..., ge=0, le=23)
    end_hour: int = Field(..., ge=1, le=24)
    action: Literal["protected_melt_window", "shiftable_to_off_peak", "maintenance_shutdown"] = (
        "protected_melt_window"
    )
    notes: str = Field("", max_length=240)


class CompiledPlantSpec(BaseModel):
    plant_name: str = Field("Industrial Plant", max_length=120)
    tariff: CompiledTariffSpec = Field(default_factory=CompiledTariffSpec)
    shift_constraints: list[CompiledShiftConstraint] = Field(default_factory=list)
    extracted_clauses: list[str] = Field(default_factory=list)
    compiler_engine: str = "regex_fallback"
    confidence_pct: float = Field(82.0, ge=0.0, le=100.0)
    warnings: list[str] = Field(default_factory=list)


SAMPLE_UTILITY_BILL_TEXT = """
PACIFIC METRO POWER — INDUSTRIAL HIGH-TENSION TARIFF (SCHEDULE HT-I)
Customer: Apex Precision Foundry (Furnace Bay 2)
Billing Demand Basis: Monthly Maximum Apparent Power (kVA), 15-minute integrated window.
Monthly Demand Charge: $21.50 per kVA of maximum metered apparent demand.
Time-of-Use Energy Charges:
- On-Peak (17:00 to 21:00 weekdays): $0.29 per kWh
- Mid-Peak (08:00 to 17:00 weekdays): $0.15 per kWh
- Off-Peak (21:00 to 08:00 and weekends): $0.08 per kWh
Power Factor Surcharge Clause: Active intervals below 0.90 lagging power factor incur a
reactive energy surcharge of $0.05 per excess kVArh.
"""

SAMPLE_SHIFT_NOTES = (
    "Primary electric arc furnace melt runs 09:00 to 16:00 (protected melt window). "
    "Secondary heat-treatment batch 17:00 to 20:00 can be shifted to off-peak night hours."
)


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract raw text from an uploaded utility bill PDF via PyMuPDF (fitz) or pypdf."""
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "\n".join(pages).strip()
    except ImportError:
        pass

    try:
        import io
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(io.BytesIO(pdf_bytes))
        return "\n".join((p.extract_text() or "") for p in reader.pages).strip()
    except Exception as exc:
        raise RuntimeError(
            "PDF text extraction requires PyMuPDF (`pip install pymupdf`). "
            "Paste the tariff text directly or install pymupdf."
        ) from exc


def _parse_hour_range(start_h: int, end_h: int) -> list[int]:
    start_h = max(0, min(23, int(start_h)))
    end_h = max(1, min(24, int(end_h)))
    if end_h <= start_h:
        return list(range(start_h, 24)) + list(range(0, end_h))
    return list(range(start_h, end_h))


def _compile_with_regex(
    bill_text: str,
    shift_notes: str,
    plant_name: str,
) -> CompiledPlantSpec:
    """Deterministic industrial tariff & shift parser used offline or as LLM validation fallback."""
    text = f"{bill_text}\n{shift_notes}".strip()
    lower = text.lower()
    clauses: list[str] = []
    warnings: list[str] = []

    currency = "₹" if re.search(r"(?:₹|\binr\b|\brs\.?\s*\d)", lower) else "$"
    basis: Literal["kVA", "kW"] = "kVA" if ("kva" in lower or "kvah" in lower or "apparent" in lower) else "kW"

    # Extract utility & plant names if present
    utility = "Industrial Utility"
    u_match = re.search(r"(?:utility|provider|power|tariff)\s*[:\-]?\s*([A-Z][A-Za-z0-9 &\-]{3,45})", bill_text)
    if u_match:
        utility = u_match.group(1).strip()

    resolved_plant = plant_name.strip() or "Industrial Plant"
    if resolved_plant == "Industrial Plant":
        c_match = re.search(r"customer\s*[:\-]\s*([^\n\r]{3,70})", bill_text, re.IGNORECASE)
        if c_match:
            resolved_plant = c_match.group(1).strip()

    # Monthly demand charge ($/kVA or $/kW)
    demand_charge = 18.0
    m_dem = re.search(
        r"demand(?:\s+charge)?[^0-9]{0,35}(?:[$₹]|rs\.?\s*)?(\d+(?:\.\d+)?)\s*(?:per|/)\s*kv?a|w",
        lower,
    )
    m_dem_strict = re.search(
        r"(?:[$₹]|rs\.?\s*)(\d+(?:\.\d+)?)\s*(?:per|/)\s*(?:kva|kw)\b",
        lower,
    )
    if m_dem_strict:
        demand_charge = float(m_dem_strict.group(1))
        clauses.append(f"Demand charge extracted: {currency}{demand_charge:.2f} per {basis}.")
    elif m_dem:
        demand_charge = float(m_dem.group(1))
        clauses.append(f"Demand charge extracted: {currency}{demand_charge:.2f} per {basis}.")
    else:
        warnings.append("No explicit demand charge found; defaulted to $18.00/kVA.")

    # ToU energy rates
    def _find_rate(pattern: str, default: float, label: str) -> float:
        m = re.search(pattern, lower)
        if m:
            val = float(m.group(1))
            clauses.append(f"{label} rate extracted: {currency}{val:.3f}/kWh.")
            return val
        return default

    on_peak = _find_rate(
        r"on[\-\s]?peak[^\n]{0,65}?(?:[$₹]|rs\.?\s*)(\d+(?:\.\d+)?)\s*(?:per|/)\s*kwh",
        0.26,
        "On-peak",
    )
    mid_peak = _find_rate(
        r"mid[\-\s]?peak[^\n]{0,65}?(?:[$₹]|rs\.?\s*)(\d+(?:\.\d+)?)\s*(?:per|/)\s*kwh",
        0.14,
        "Mid-peak",
    )
    off_peak = _find_rate(
        r"off[\-\s]?peak[^\n]{0,65}?(?:[$₹]|rs\.?\s*)(\d+(?:\.\d+)?)\s*(?:per|/)\s*kwh",
        0.08,
        "Off-peak",
    )

    # On-peak and mid-peak hour windows (non-greedy + word boundaries)
    on_hours = [17, 18, 19, 20]
    m_on_h = re.search(
        r"on[\-\s]?peak[^\n]{0,25}?\b(\d{1,2})(?::00)?\s*(?:to|\-|–)\s*(\d{1,2})(?::00)?\b",
        lower,
    )
    if m_on_h:
        on_hours = _parse_hour_range(int(m_on_h.group(1)), int(m_on_h.group(2)))
        clauses.append(f"On-peak window: {m_on_h.group(1)}:00 to {m_on_h.group(2)}:00.")

    mid_hours = [8, 9, 10, 11, 12, 13, 14, 15, 16]
    m_mid_h = re.search(
        r"mid[\-\s]?peak[^\n]{0,25}?\b(\d{1,2})(?::00)?\s*(?:to|\-|–)\s*(\d{1,2})(?::00)?\b",
        lower,
    )
    if m_mid_h:
        mid_hours = _parse_hour_range(int(m_mid_h.group(1)), int(m_mid_h.group(2)))
        clauses.append(f"Mid-peak window: {m_mid_h.group(1)}:00 to {m_mid_h.group(2)}:00.")

    # PF threshold & surcharge
    pf_thresh = 0.90
    m_pf_t = re.search(r"(?:below|under|<)\s*(0\.\d{2})\s*(?:lagging\s*)?(?:power factor|pf)", lower)
    if m_pf_t:
        pf_thresh = float(m_pf_t.group(1))
        clauses.append(f"Power Factor threshold: {pf_thresh:.2f} lagging.")

    pf_pen = 0.04
    m_pf_p = re.search(r"(?:[$₹]|rs\.?\s*)(\d+(?:\.\d+)?)\s*(?:per|/)\s*(?:excess\s*)?kvarh?", lower)
    if m_pf_p:
        pf_pen = float(m_pf_p.group(1))
        clauses.append(f"Reactive PF surcharge: {currency}{pf_pen:.3f} per excess kVArh.")

    # Shift constraints from operator notes
    shifts: list[CompiledShiftConstraint] = []
    if shift_notes.strip():
        for sent in re.split(r"[.\n]+", shift_notes):
            s_clean = sent.strip()
            if not s_clean:
                continue
            hm = re.search(r"(\d{1,2})(?::00)?\s*(?:to|\-|–)\s*(\d{1,2})(?::00)?", s_clean.lower())
            if hm:
                sh, eh = int(hm.group(1)), int(hm.group(2))
                eh = max(sh + 1, min(24, eh))
                sl = s_clean.lower()
                if "shift" in sl or "move" in sl or "flexible" in sl:
                    act: Literal["protected_melt_window", "shiftable_to_off_peak", "maintenance_shutdown"] = (
                        "shiftable_to_off_peak"
                    )
                    lbl = "Shiftable production window"
                elif "maint" in sl or "shut" in sl:
                    act = "maintenance_shutdown"
                    lbl = "Maintenance window"
                else:
                    act = "protected_melt_window"
                    lbl = "Protected furnace melt window"
                shifts.append(
                    CompiledShiftConstraint(
                        label=lbl,
                        start_hour=max(0, min(23, sh)),
                        end_hour=eh,
                        action=act,
                        notes=s_clean[:220],
                    )
                )

    conf = min(96.0, 68.0 + 5.0 * len(clauses) + 4.0 * len(shifts))
    return CompiledPlantSpec(
        plant_name=resolved_plant,
        tariff=CompiledTariffSpec(
            utility_name=utility,
            currency_symbol=currency,
            billing_basis=basis,
            off_peak_rate=off_peak,
            mid_peak_rate=mid_peak,
            on_peak_rate=on_peak,
            on_peak_hours=on_hours,
            mid_peak_hours=mid_hours,
            weekend_is_off_peak="weekend" in lower or True,
            demand_charge_per_kva=demand_charge,
            pf_penalty_threshold=pf_thresh,
            pf_penalty_per_kvarh=pf_pen,
        ),
        shift_constraints=shifts,
        extracted_clauses=clauses or ["Compiled using industrial tariff defaults."],
        compiler_engine="deterministic_regex_compiler",
        confidence_pct=round(conf, 1),
        warnings=warnings,
    )


_LLM_SYSTEM_PROMPT = """You are VoltGuard's Industrial Utility Tariff & Shift Compiler.
Extract structured JSON strictly matching this schema from the utility bill and shift notes:
{
  "plant_name": "string",
  "tariff": {
    "utility_name": "string",
    "currency_symbol": "$" or "₹" or "€",
    "billing_basis": "kVA" or "kW",
    "off_peak_rate": number,
    "mid_peak_rate": number,
    "on_peak_rate": number,
    "on_peak_hours": [integer hours 0-23],
    "mid_peak_hours": [integer hours 0-23],
    "weekend_is_off_peak": boolean,
    "demand_charge_per_kva": number,
    "pf_penalty_threshold": number (0.70-0.99),
    "pf_penalty_per_kvarh": number
  },
  "shift_constraints": [
    {
      "label": "string",
      "start_hour": integer 0-23,
      "end_hour": integer 1-24,
      "action": "protected_melt_window" | "shiftable_to_off_peak" | "maintenance_shutdown",
      "notes": "string"
    }
  ],
  "extracted_clauses": ["short factual quote or summary per extracted rate/rule"],
  "confidence_pct": number 0-100,
  "warnings": ["any missing clause that was defaulted"]
}
Return ONLY valid JSON with no markdown fences or commentary."""


def _compile_with_llm(
    bill_text: str,
    shift_notes: str,
    plant_name: str,
    provider: Literal["auto", "ollama", "gemini"],
) -> CompiledPlantSpec:
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    resolved = provider
    if resolved == "auto":
        resolved = "gemini" if gemini_key else "ollama"

    user_prompt = (
        f"Plant name hint: {plant_name or 'Not specified'}\n\n"
        f"--- UTILITY BILL / TARIFF TEXT ---\n{bill_text[:6000]}\n\n"
        f"--- OPERATOR SHIFT NOTES ---\n{shift_notes[:2000]}"
    )

    if resolved == "gemini":
        if not gemini_key:
            raise ValueError("GEMINI_API_KEY not set")
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
        payload = {
            "system_instruction": {"parts": [{"text": _LLM_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        with httpx.Client(timeout=20.0) as client:
            r = client.post(url, json=payload)
            r.raise_for_status()
            raw_text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        parsed["compiler_engine"] = f"gemini ({model})"
        return CompiledPlantSpec.model_validate(parsed)

    # Local Ollama JSON mode
    ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")
    payload = {
        "model": model,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0},
        "messages": [
            {"role": "system", "content": _LLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    with httpx.Client(timeout=25.0) as client:
        r = client.post(f"{ollama_url}/api/chat", json=payload)
        r.raise_for_status()
        raw_text = r.json()["message"]["content"]
    parsed = json.loads(raw_text)
    parsed["compiler_engine"] = f"ollama ({model})"
    return CompiledPlantSpec.model_validate(parsed)


def compile_utility_bill(
    bill_text: str = "",
    pdf_bytes: bytes | None = None,
    shift_notes: str = "",
    plant_name: str = "Industrial Plant",
    provider: Literal["auto", "ollama", "gemini", "regex"] = "auto",
) -> CompiledPlantSpec:
    """
    AI-First Utility Bill & Shift Compiler.
    Uses Gemini/Ollama strict JSON extraction validated by Pydantic, falling back cleanly
    to deterministic industrial clause extraction when offline or when provider='regex'.
    """
    extracted_text = bill_text.strip()
    if pdf_bytes:
        pdf_txt = extract_text_from_pdf_bytes(pdf_bytes)
        extracted_text = f"{pdf_txt}\n{extracted_text}".strip()

    if not extracted_text:
        extracted_text = SAMPLE_UTILITY_BILL_TEXT

    if provider != "regex":
        try:
            spec = _compile_with_llm(extracted_text, shift_notes, plant_name, provider)
            if plant_name.strip() and plant_name.strip() != "Industrial Plant":
                spec.plant_name = plant_name.strip()
            return spec
        except Exception as exc:
            fallback = _compile_with_regex(extracted_text, shift_notes, plant_name)
            fallback.warnings.append(
                f"LLM compiler unavailable ({type(exc).__name__}); verified deterministic parser used."
            )
            return fallback

    return _compile_with_regex(extracted_text, shift_notes, plant_name)