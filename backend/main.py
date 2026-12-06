"""CausalTwin Backend Application Entry Point.

Uses FastAPI when installed (recommended via requirements.txt) and seamlessly
provides an identical ASGI REST API via Starlette if FastAPI is not installed
in the active environment.
"""

from __future__ import annotations

from typing import Any, Dict

from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

from backend.api.routes import (
    APIError,
    handle_discover,
    handle_get_dataset,
    handle_load_synthetic,
    handle_optimize,
    handle_simulate,
    handle_upload_dataset,
)

try:
    from fastapi import Body, FastAPI, File, HTTPException, UploadFile  # type: ignore

    app = FastAPI(
        title="CausalTwin API",
        description="Causal Decision Intelligence System — Discovery, SCM Intervention, and Minimum-Cost Optimization",
        version="1.0.0",
    )
    FRAMEWORK = "fastapi"

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "service": "CausalTwin", "framework": FRAMEWORK}

    @app.post("/api/datasets/synthetic")
    def load_synthetic() -> Dict[str, Any]:
        try:
            return handle_load_synthetic()
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/api/datasets/upload")
    async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
        try:
            content = await file.read()
            return handle_upload_dataset(file.filename or "uploaded.csv", content)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: str) -> Dict[str, Any]:
        try:
            return handle_get_dataset(dataset_id)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/api/discover")
    def discover(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return handle_discover(payload)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/api/simulate")
    def simulate(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return handle_simulate(payload)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    @app.post("/api/optimize")
    def optimize(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        try:
            return handle_optimize(payload)
        except APIError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

except ImportError:
    from starlette.applications import Starlette
    from starlette.routing import Route

    FRAMEWORK = "starlette"

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "CausalTwin", "framework": FRAMEWORK})

    async def load_synthetic(_request: Request) -> JSONResponse:
        try:
            return JSONResponse(handle_load_synthetic())
        except APIError as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    async def upload_dataset(request: Request) -> JSONResponse:
        try:
            form = await request.form()
            upload = form.get("file")
            if upload is None:
                raise APIError("Multipart form field 'file' is required.", status_code=400)
            content = await upload.read()
            filename = getattr(upload, "filename", "uploaded.csv")
            return JSONResponse(handle_upload_dataset(filename, content))
        except APIError as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    async def get_dataset(request: Request) -> JSONResponse:
        try:
            return JSONResponse(handle_get_dataset(request.path_params["dataset_id"]))
        except APIError as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    async def discover(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            return JSONResponse(handle_discover(payload))
        except APIError as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    async def simulate(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            return JSONResponse(handle_simulate(payload))
        except APIError as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    async def optimize(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            return JSONResponse(handle_optimize(payload))
        except APIError as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    app = Starlette(
        routes=[
            Route("/api/health", health, methods=["GET"]),
            Route("/api/datasets/synthetic", load_synthetic, methods=["POST"]),
            Route("/api/datasets/upload", upload_dataset, methods=["POST"]),
            Route("/api/datasets/{dataset_id}", get_dataset, methods=["GET"]),
            Route("/api/discover", discover, methods=["POST"]),
            Route("/api/simulate", simulate, methods=["POST"]),
            Route("/api/optimize", optimize, methods=["POST"]),
        ]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
