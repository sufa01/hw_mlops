
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.model import (
    MODEL_NAME,
    MODEL_VERSION,
    classifier,
    model_metadata,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("inference")


@asynccontextmanager
async def lifespan(_: FastAPI):
    classifier.load()
    logger.info(
        "Loaded model %s version %s",
        MODEL_NAME,
        MODEL_VERSION,
    )
    yield


app = FastAPI(
    title="MobileNetV3 Small KServe V2 Inference Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health/live")
@app.get("/v2/health/live")
async def live() -> dict[str, bool]:
    return {"live": True}


@app.get("/health/ready")
@app.get("/v2/health/ready")
async def ready() -> JSONResponse:
    if not classifier.ready:
        return JSONResponse(
            status_code=503,
            content={"ready": False},
        )

    return JSONResponse(content={"ready": True})


@app.get("/v2")
async def server_metadata() -> dict[str, Any]:
    return {
        "name": "mobilenetv3-inference",
        "version": "1.0.0",
        "extensions": [],
    }


@app.get("/v2/models/{model_name}")
@app.get("/v2/models/{model_name}/versions/{version}")
async def model_metadata_endpoint(
    model_name: str,
    version: str = MODEL_VERSION,
) -> dict[str, Any]:
    if model_name != MODEL_NAME or version != MODEL_VERSION:
        raise HTTPException(
            status_code=404,
            detail="model not found",
        )

    return model_metadata()


@app.get("/v2/models/{model_name}/ready")
@app.get("/v2/models/{model_name}/versions/{version}/ready")
async def model_ready(model_name: str, version: str = MODEL_VERSION) -> JSONResponse:
    if model_name != MODEL_NAME or version != MODEL_VERSION:
        raise HTTPException(
            status_code=404,
            detail="model not found",
        )

    if not classifier.ready:
        return JSONResponse(
            status_code=503,
            content={"error": "model not ready"},
        )

    return JSONResponse(
        content={
            "name": model_name,
            "ready": True,
        }
    )


@app.post("/v2/models/{model_name}/infer")
@app.post("/v2/models/{model_name}/versions/{version}/infer")
async def infer(
    model_name: str,
    request: Request,
    version: str = MODEL_VERSION,
) -> dict[str, Any]:

    if model_name != MODEL_NAME or version != MODEL_VERSION:
        raise HTTPException(
            status_code=404,
            detail="model not found",
        )

    if not classifier.ready:
        raise HTTPException(
            status_code=503,
            detail="model not ready",
        )

    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="request body must be valid JSON",
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400,
            detail="request body must be a JSON object",
        )

    inputs = payload.get("inputs")

    if not isinstance(inputs, list) or len(inputs) != 1:
        raise HTTPException(
            status_code=400,
            detail="exactly one input tensor is required",
        )

    item = inputs[0]

    if not isinstance(item, dict):
        raise HTTPException(
            status_code=400,
            detail="each input must be an object",
        )

    if item.get("name") != classifier.input_name:
        raise HTTPException(
            status_code=400,
            detail=f"input name must be '{classifier.input_name}'",
        )

    if item.get("datatype") != "FP32":
        raise HTTPException(
            status_code=400,
            detail="datatype must be FP32",
        )

    shape = item.get("shape")
    data = item.get("data")

    if not isinstance(shape, list) or len(shape) != 4:
        raise HTTPException(
            status_code=400,
            detail="shape must be [N, 3, 224, 224]",
        )

    if not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim > 0
        for dim in shape
    ):
        raise HTTPException(
            status_code=400,
            detail="all shape dimensions must be positive integers",
        )

    if shape[1:] != [3, 224, 224]:
        raise HTTPException(
            status_code=400,
            detail="expected tensor shape [N, 3, 224, 224]",
        )

    if not isinstance(data, list):
        raise HTTPException(
            status_code=400,
            detail="data must be a flat numeric array",
        )

    expected = int(np.prod(shape))

    try:
        tensor = np.asarray(data, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(
            status_code=400,
            detail="data must contain numeric values",
        ) from exc

    if tensor.size != expected or tensor.shape not in ((expected,), tuple(shape)):
        raise HTTPException(
            status_code=400,
            detail=f"data length mismatch: expected {expected}",
        )

    tensor = tensor.reshape(shape)

    if not np.isfinite(tensor).all():
        raise HTTPException(
            status_code=400,
            detail="data must contain only finite values",
        )

    try:
        output = classifier.predict(tensor).astype(np.float32)
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(
            status_code=500,
            detail="inference failed",
        ) from exc

    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "id": payload.get("id", ""),
        "outputs": [
            {
                "name": classifier.output_name,
                "datatype": "FP32",
                "shape": list(output.shape),
                "data": output.reshape(-1).tolist(),
            }
        ],
    }


@app.exception_handler(StarletteHTTPException)
async def kserve_http_exception_handler(
    _: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": str(exc.detail)},
    )
