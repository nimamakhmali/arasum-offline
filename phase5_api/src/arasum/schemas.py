from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class SummarizeRequest(BaseModel):
    text: str = Field(..., description="Standard Arabic text. Default limits: 300 to 3000 words.")
    ratio: Optional[float] = Field(
        default=None,
        description="Target summary length as a fraction of the input, 0.10 to 0.30. Default 0.20.")
    mbr: bool = Field(
        default=False,
        description="High-quality mode (MBR selection over 16 samples per chunk). Slower. Default: beam search.")
    format: Literal["paragraph", "bullets"] = "paragraph"
    details: bool = Field(default=False, description="Also return the summary of each source section.")

    model_config = ConfigDict(json_schema_extra={
        "example": {"text": "<Arabic text, 300-3000 words>", "ratio": 0.2, "mbr": False,
                    "format": "paragraph", "details": False}})


class SectionOut(BaseModel):
    index: int
    source_words: int
    summary: str


class SummarizeResponse(BaseModel):
    summary: str
    input_words: int
    summary_words: int
    requested_ratio: float
    achieved_ratio: float
    chunks: int
    mbr: bool
    elapsed_seconds: float
    model: str
    sections: Optional[List[SectionOut]] = None


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[dict] = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
