"""
models.py — SQLAlchemy ORM table definitions
Tables:
  - Scan : one row per detection run
"""

from datetime import datetime
from typing import Optional
from sqlalchemy import Integer, Float, String, DateTime, func
from sqlalchemy.orm import Mapped, mapped_column
from database import Base


class Scan(Base):
    __tablename__ = "scans"

    id:              Mapped[int]            = mapped_column(Integer, primary_key=True, index=True)
    timestamp:       Mapped[datetime]       = mapped_column(DateTime, nullable=False)
    ts_source:       Mapped[str]            = mapped_column(String(10), nullable=False, default="auto")
    source:          Mapped[str]            = mapped_column(String(20), nullable=False, default="upload")
    count:           Mapped[int]            = mapped_column(Integer, nullable=False)
    status:          Mapped[str]            = mapped_column(String(20), nullable=False)
    fill_pct:        Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    inference_ms:    Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    conf_threshold:  Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    iou_threshold:   Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at:      Mapped[datetime]       = mapped_column(DateTime, default=func.now(), nullable=False)
