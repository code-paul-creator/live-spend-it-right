"""Database setup (PostgreSQL in production, SQLite fallback locally)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_SQLITE_URL = f"sqlite:///{ROOT_DIR / 'spend_it_right.db'}"

DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_SQLITE_URL).strip() or DEFAULT_SQLITE_URL
# Handle Render/Heroku postgres:// prefix
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CampaignRecord(Base):
    __tablename__ = "campaigns"

    id = Column(String(64), primary_key=True, index=True)
    title = Column(String(200), nullable=False)
    brief = Column(Text, nullable=False)
    budget_inr = Column(Integer, nullable=False, default=1_000_000)
    objective = Column(String(120), nullable=False)
    product_category = Column(String(120), nullable=False)
    target_audience = Column(String(200), nullable=False)
    status = Column(String(32), nullable=False, default="draft")  # draft | reviewed | approved
    parsed_intent_json = Column(Text, nullable=False)
    constraints_json = Column(Text, nullable=False)
    weights_json = Column(Text, nullable=False)
    active_plan_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow, nullable=False)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)
    approved_at = Column(DateTime, nullable=True)


class CampaignMessageRecord(Base):
    __tablename__ = "campaign_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(String(64), index=True, nullable=False)
    role = Column(String(20), nullable=False)  # user | assistant | system
    content = Column(Text, nullable=False)
    metadata_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow, nullable=False)


class PlanVersionRecord(Base):
    __tablename__ = "plan_versions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    campaign_id = Column(String(64), index=True, nullable=False)
    version_num = Column(Integer, nullable=False)
    budget_inr = Column(Integer, nullable=False)
    change_reason = Column(String(300), nullable=False)
    plan_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
