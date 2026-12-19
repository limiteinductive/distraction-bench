"""Minimal HTTP and AWS Bedrock client helpers shared by run.py and judge.py."""

from __future__ import annotations

import json
import threading
import urllib.request

import boto3
from botocore.config import Config

from src.paths import aws_region

_THREAD_LOCAL = threading.local()


def post_json(url: str, payload: dict, api_key: str, timeout: int) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_openai_text(response: dict) -> str:
    return "\n".join(
        content["text"]
        for item in response.get("output", [])
        if item.get("type") == "message"
        for content in item.get("content", [])
        if content.get("type") in ("output_text", "text") and content.get("text")
    ).strip()


def bedrock_client(read_timeout: int = 180, max_attempts: int = 1):
    """Return a thread-local Bedrock Runtime client cached per (read_timeout, max_attempts)."""
    cache = getattr(_THREAD_LOCAL, "bedrock", None)
    if cache is None:
        cache = {}
        _THREAD_LOCAL.bedrock = cache
    key = (read_timeout, max_attempts)
    if key not in cache:
        cache[key] = boto3.Session(region_name=aws_region()).client(
            "bedrock-runtime",
            config=Config(read_timeout=read_timeout, connect_timeout=30, retries={"max_attempts": max_attempts}),
        )
    return cache[key]
