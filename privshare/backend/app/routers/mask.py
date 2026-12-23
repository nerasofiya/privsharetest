from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.routers.auth import require_role
from app.routers.upload import IN_MEMORY_DATASETS
from app.services.masking import mask_records

router = APIRouter(prefix="/dataset", tags=["Masking & Redaction"])

ALLOWED_ACTIONS = {"drop", "hash", "mask", "generalize", "redact_text", "keep"}


class MaskRequest(BaseModel):
    action_overrides: dict[str, str] = Field(
        default_factory=dict,
        example={"patient_name": "drop", "nric": "hash"},
        description="Optional per-column override. Allowed: drop, hash, mask, generalize, redact_text, keep",
    )
    age_band_size: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional age-band width for generalizing DOB columns",
    )
    postcode_prefix_len: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="Optional digit prefix length for generalizing postcode columns",
    )


@router.post("/{dataset_label}/mask")
def mask_dataset(
    dataset_label: str,
    payload: MaskRequest | None = None,
    current_user: dict = Depends(require_role("DATA_CUSTODIAN", "SYSTEM_ADMINISTRATOR")),
):
    if dataset_label not in IN_MEMORY_DATASETS:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{dataset_label}' not found in memory. Upload it first via /dataset/upload-memory.",
        )

    overrides = payload.action_overrides if payload else {}
    invalid = {k: v for k, v in overrides.items() if v not in ALLOWED_ACTIONS}
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid action overrides: {invalid}. Allowed actions: {sorted(ALLOWED_ACTIONS)}",
        )

    result = mask_records(
        records=IN_MEMORY_DATASETS[dataset_label],
        action_overrides=overrides,
        age_band_size=payload.age_band_size if payload else None,
        postcode_prefix_len=payload.postcode_prefix_len if payload else None,
    )

    # Store masked version in memory so k-anonymity / l-diversity can use it next
    masked_label = f"{dataset_label}_masked"
    IN_MEMORY_DATASETS[masked_label] = result["records"]

    return {
        "dataset_label": dataset_label,
        "masked_dataset_label": masked_label,
        "processed_by": current_user["username"],
        "role": current_user["role"],
        **result,
    }
