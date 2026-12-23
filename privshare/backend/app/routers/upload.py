from __future__ import annotations

from datetime import date, datetime
import hashlib
import io
import json
import re
from typing import Any

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from pydantic import BaseModel, Field

from app.routers.auth import require_role

router = APIRouter(prefix="/dataset", tags=["dataset"])
UploadAuthDep = Depends(require_role("DATA_CUSTODIAN", "SYSTEM_ADMINISTRATOR"))

IN_MEMORY_DATASETS: dict[str, list[dict[str, Any]]] = {}

NRIC_RE = re.compile(r"\b\d{6}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(r"\b(?:\+?6?01\d[-.\s]?\d{7,8})\b")
POSKOD_RE = re.compile(r"\b(poskod|postcode)\s*:?\s*\d{5}\b", re.IGNORECASE)

# Initialize Presidio once at module load
_presidio_analyzer = AnalyzerEngine()
_presidio_anonymizer = AnonymizerEngine()

PRESIDIO_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "LOCATION", "DATE_TIME"]
PRESIDIO_OPERATORS = {
    "PERSON": OperatorConfig("replace", {"new_value": "[NAME_MASKED]"}),
    "EMAIL_ADDRESS": OperatorConfig("replace", {"new_value": "[EMAIL_MASKED]"}),
    "LOCATION": OperatorConfig("replace", {"new_value": "[LOCATION_MASKED]"}),
    "DATE_TIME": OperatorConfig("replace", {"new_value": "[DATE_MASKED]"}),
}


class MaskRequest(BaseModel):
    action_overrides: dict[str, str] = Field(default_factory=dict)
    age_band_size: int | None = Field(default=None, ge=1, le=50)
    postcode_prefix_len: int | None = Field(default=None, ge=1, le=10)


class KLMetricsRequest(BaseModel):
    quasi_identifiers: list[str] = Field(default_factory=lambda: ["age", "postcode"])
    sensitive_column: str = "diagnosis_code"
    k_threshold: int = Field(default=5, ge=1)
    l_threshold: int = Field(default=2, ge=1)
    age_band_size: int = Field(default=10, ge=1, le=50)
    postcode_prefix_len: int = Field(default=2, ge=1, le=10)


def _guess_role(col: str) -> str:
    low = col.lower()
    if any(
        k in low
        for k in ("nric", "mykad", "ic_no", "name", "patient_id", "email", "phone")
    ):
        return "direct_identifier"
    if any(
        k in low
        for k in (
            "age",
            "age_band",
            "dob",
            "birth",
            "postcode",
            "zip",
            "gender",
            "sex",
            "state",
            "district",
        )
    ):
        return "quasi_identifier"
    return "sensitive_or_safe"


def _generalize_dob_band(value: Any, band_size: int) -> str:
    if value is None or str(value).strip() == "":
        return "UNKNOWN"
    text = str(value).strip()
    parsed: date | None = None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            parsed = datetime.strptime(text, fmt).date()
            break
        except ValueError:
            continue
    if not parsed:
        return text
    today = date.today()
    age = today.year - parsed.year - ((today.month, today.day) < (parsed.month, parsed.day))
    if age < 0:
        return text
    band = max(1, int(band_size))
    low = (age // band) * band
    high = low + band - 1
    return f"{low} to {high}"


def _generalize_postcode_prefix(value: Any, prefix_len: int) -> str:
    if value is None or str(value).strip() == "":
        return "UNKNOWN"
    digits = re.sub(r"\D", "", str(value))
    if not digits:
        return str(value).strip()
    prefix = digits[: max(1, int(prefix_len))]
    return f"{prefix}{'*' * max(0, len(digits) - len(prefix))}"


def _redact_freetext_with_presidio(text: str) -> str:
    # Skip short structured values (codes, ages, postcodes, gender)
    if not text or len(text.split()) < 3:
        return text

    results = _presidio_analyzer.analyze(
        text=text,
        entities=PRESIDIO_ENTITIES,
        language="en",
    )
    if not results:
        return text

    # Avoid replacing medical/diagnosis terms that Presidio occasionally misflags as PERSON
    filtered = [
        r
        for r in results
        if not (
            r.entity_type == "PERSON"
            and text[r.start : r.end].istitle()
            and "reviewed for" in text[max(0, r.start - 15) : r.start]
        )
    ]
    if not filtered:
        return text

    anonymized = _presidio_anonymizer.anonymize(
        text=text,
        analyzer_results=filtered,
        operators=PRESIDIO_OPERATORS,
    )
    return anonymized.text


def _mask_cell(value: Any, action: str) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    if action == "drop":
        return "[REDACTED]"
    if action == "hash":
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    text = NRIC_RE.sub("[NRIC_MASKED]", text)
    text = PHONE_RE.sub("[PHONE_MASKED]", text)
    text = POSKOD_RE.sub(r"\1 [POSTCODE_MASKED]", text)
    text = _redact_freetext_with_presidio(text)
    return text


@router.post("/upload-memory")
async def upload_memory(
    file: UploadFile = File(...),
    dataset_label: str = Query(default="psych_demo"),
    _user: dict = UploadAuthDep,
) -> dict[str, Any]:
    raw = await file.read()
    name = (file.filename or "").lower()
    try:
        if name.endswith(".json"):
            data = json.loads(raw.decode("utf-8"))
            df = pd.DataFrame(data if isinstance(data, list) else [data])
        else:
            df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to parse file: {exc}"
        ) from exc

    records = df.fillna("").to_dict(orient="records")
    IN_MEMORY_DATASETS[dataset_label] = records
    return {
        "dataset_label": dataset_label,
        "rows": len(records),
        "columns": list(df.columns),
    }


@router.post("/{dataset_label}/profile")
def profile_dataset(dataset_label: str, _user: dict = UploadAuthDep) -> dict[str, Any]:
    records = IN_MEMORY_DATASETS.get(dataset_label)
    if records is None:
        raise HTTPException(
            status_code=404, detail=f"Dataset '{dataset_label}' not found."
        )
    df = pd.DataFrame(records)
    columns = [
        {"column": col, "suggested_role": _guess_role(col)} for col in df.columns
    ]
    return {"dataset_label": dataset_label, "columns": columns}


@router.post("/{dataset_label}/mask")
def mask_dataset(
    dataset_label: str,
    payload: MaskRequest,
    _user: dict = UploadAuthDep,
) -> dict[str, Any]:
    records = IN_MEMORY_DATASETS.get(dataset_label)
    if records is None:
        raise HTTPException(
            status_code=404, detail=f"Dataset '{dataset_label}' not found."
        )

    df = pd.DataFrame(records).copy()
    overrides = payload.action_overrides or {}

    for col in list(df.columns):
        role = _guess_role(col)
        action = overrides.get(col)
        low = col.lower()
        if action == "drop" or (action is None and role == "direct_identifier"):
            df = df.drop(columns=[col])
        elif action == "hash":
            df[col] = [_mask_cell(v, "hash") for v in df[col]]
        elif payload.age_band_size and ("dob" in low or "birth" in low):
            banded = [_generalize_dob_band(v, payload.age_band_size) for v in df[col]]
            df = df.drop(columns=[col])
            df["age_band"] = banded
        elif payload.postcode_prefix_len and ("postcode" in low or "zip" in low):
            df[col] = [
                _generalize_postcode_prefix(v, payload.postcode_prefix_len)
                for v in df[col]
            ]
        else:
            df[col] = [_mask_cell(v, "text") for v in df[col]]

    masked_label = f"{dataset_label}_masked"
    IN_MEMORY_DATASETS[masked_label] = df.fillna("").to_dict(orient="records")
    return {
        "dataset_label": dataset_label,
        "masked_dataset_label": masked_label,
        "rows": len(df),
        "columns": list(df.columns),
    }


@router.post("/{dataset_label}/kl-metrics")
def kl_metrics(
    dataset_label: str,
    payload: KLMetricsRequest,
    _user: dict = UploadAuthDep,
) -> dict[str, Any]:
    records = IN_MEMORY_DATASETS.get(dataset_label)
    if records is None:
        raise HTTPException(
            status_code=404, detail=f"Dataset '{dataset_label}' not found."
        )

    df = pd.DataFrame(records)
    if df.empty:
        return {
            "min_k": 0,
            "min_l": 0,
            "passes_k_anonymity": False,
            "passes_l_diversity": False,
        }

    work = df.copy()
    qis = [c for c in payload.quasi_identifiers if c in work.columns]
    if "age_band" not in qis and "age_band" in work.columns and "dob" in payload.quasi_identifiers:
        qis.append("age_band")

    age_col = (
        "age"
        if "age" in qis
        else ("dob" if "dob" in qis else ("age_band" if "age_band" in qis else None))
    )
    if age_col == "age":
        ages = pd.to_numeric(work["age"], errors="coerce")
        low = (ages // payload.age_band_size) * payload.age_band_size
        high = low + payload.age_band_size - 1
        work["age"] = [
            f"{int(a)} to {int(b)}" if pd.notna(a) and pd.notna(b) else "UNKNOWN"
            for a, b in zip(low, high)
        ]
    elif age_col == "dob":
        work["dob"] = [
            _generalize_dob_band(v, payload.age_band_size) for v in work["dob"]
        ]
    if "postcode" in qis:
        work["postcode"] = [
            (
                str(v).strip()[: payload.postcode_prefix_len]
                if pd.notna(v) and str(v).strip() != ""
                else "UNKNOWN"
            )
            for v in work["postcode"]
        ]

    if not qis:
        min_k = len(work)
        min_l = (
            int(work[payload.sensitive_column].nunique(dropna=True))
            if payload.sensitive_column in work.columns
            else 1
        )
    else:
        grouped = work.groupby(qis, dropna=False)
        min_k = int(grouped.size().min())
        if payload.sensitive_column in work.columns:
            min_l = int(
                grouped[payload.sensitive_column]
                .apply(lambda s: s.nunique(dropna=True))
                .min()
            )
        else:
            min_l = 1

    return {
        "min_k": min_k,
        "min_l": min_l,
        "passes_k_anonymity": min_k >= payload.k_threshold,
        "passes_l_diversity": min_l >= payload.l_threshold,
    }
