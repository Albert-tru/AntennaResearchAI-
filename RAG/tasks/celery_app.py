"""Celery app bootstrap for async simulation tasks."""

from __future__ import annotations

import os

from celery import Celery

BROKER = os.getenv("CELERY_BROKER_URL", os.getenv("REDIS_URL", "redis://localhost:6379/0"))
BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")

# Explicitly include task modules so worker startup always registers tasks.
celery_app = Celery(
    "rag_cst",
    broker=BROKER,
    backend=BACKEND,
    include=["tasks.simulation_tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    timezone="Asia/Shanghai",
    enable_utc=False,
)
