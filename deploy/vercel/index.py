"""Vercel serverless entry point — exposes the FastAPI app.

The @vercel/python builder serves the ASGI ``app`` exported here; vercel.json
rewrites every route (UI at /, API at /chat, /docs, ...) to this single
function. The backend is stateless, so serverless invocations are safe.
"""
from api.main import app  # noqa: F401
