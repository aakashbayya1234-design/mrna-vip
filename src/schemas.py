from typing import List
from pydantic import BaseModel, Field, ConfigDict

class ClinicalSafetyReport(BaseModel):
    model_config = ConfigDict(extra='forbid')
    Eligible_For_Vaccine: bool = Field(..., description='Educational flag only; not a clinical eligibility determination.')
    Recommended_Dose_mg: float = Field(..., description='0.0 means no dose recommendation is made; otherwise mg representation only.')
    Reasoning_Steps: List[str]
    FDA_Safety_Warnings_Cited: List[str]
    Disclaimer: str
