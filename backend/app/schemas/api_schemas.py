"""Pydantic request/response validation schemas for Spend It Right API."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class UnderstandRequest(BaseModel):
    brief: str = Field(..., min_length=5, max_length=2000)


class GeneratePlanRequest(BaseModel):
    brief: str = Field(..., min_length=5, max_length=2000)
    budget_inr: Optional[int] = Field(default=None, ge=20_000, le=50_000_000)
    weights: Optional[Dict[str, float]] = None
    constraints: Optional[Dict] = None


class UpdatePlanRequest(BaseModel):
    campaign_id: str
    budget_inr: Optional[int] = Field(default=None, ge=20_000, le=50_000_000)
    weights: Optional[Dict[str, float]] = None
    constraints: Optional[Dict] = None
    manual_creator_posts: Optional[Dict[str, int]] = None  # direct editor override
    change_reason: Optional[str] = "Manual plan adjustment"


class ChatRequest(BaseModel):
    campaign_id: str
    message: str = Field(..., min_length=2, max_length=1500)


class ApproveRequest(BaseModel):
    campaign_id: str


class TrendScoutRequest(BaseModel):
    target_topics: Optional[List[str]] = None
    campaign_text: Optional[str] = ""


class InfluencerIntelRequest(BaseModel):
    creator_id: Optional[str] = None
    min_posts: int = Field(default=2, ge=1, le=50)
    limit: int = Field(default=50, ge=1, le=300)


class CampaignAuditorRequest(BaseModel):
    creator_id: Optional[str] = None
    target_topics: Optional[List[str]] = None
    require_brand_safe: bool = True
    limit: int = Field(default=40, ge=1, le=200)


class OptimizerAllocateRequest(BaseModel):
    budget_inr: int = Field(default=1_000_000, ge=20_000, le=50_000_000)
    target_topics: List[str] = Field(default_factory=lambda: ["Skincare & Beauty", "College & Education", "Travel & Lifestyle"])
    campaign_text: Optional[str] = ""
    weights: Optional[Dict[str, float]] = None
    constraints: Optional[Dict] = None
