#!/usr/bin/env python3
"""Simple REST API for SoulX inference with Bearer auth from restapikey.yaml."""

import os
import re
import secrets
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional
from uuid import uuid4

import yaml
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

SOULX_HOME = Path(os.getenv("SOULX_HOME", "/opt/SoulX-FlashHead"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", "/workspace/models"))
REST_OUTPUT_DIR = Path(os.getenv("REST_OUTPUT_DIR", "/opt/SoulX-FlashHead/gradio_results"))
REST_API_KEYS_FILE = Path(os.getenv("REST_API_KEYS_FILE", "/workspace/restapikey.yaml"))
REST_ALLOWED_INPUT_ROOTS = [
    Path(p.strip()).expanduser().resolve()
    for p in os.getenv(
        "REST_ALLOWED_INPUT_ROOTS",
        "/workspace/inputs,/opt/SoulX-FlashHead/examples",
    ).split(",")
    if p.strip()
]
REST_REQUEST_TIMEOUT_SEC = int(os.getenv("REST_REQUEST_TIMEOUT_SEC", "0"))
DEFAULT_USE_FACE_CROP = os.getenv("SOULX_USE_FACE_CROP_DEFAULT", "1") == "1"
DEFAULT_CKPT_DIR = Path(os.getenv("FLASHHEAD_MODEL_DIR", str(MODELS_DIR / "SoulX-FlashHead-1_3B")))
DEFAULT_WAV2VEC_DIR = Path(os.getenv("WAV2VEC_MODEL_DIR", str(MODELS_DIR / "wav2vec2-base-960h")))


class ApiKeyStore:
    def __init__(self, path: Path):
        self.path = path
        self._keys: Dict[str, str] = {}
        self._mtime_ns = -1

    def _parse(self, data: object) -> Dict[str, str]:
        if not isinstance(data, dict):
            raise ValueError("restapikey.yaml must be a mapping")

        keys: Dict[str, str] = {}

        key_map = data.get("keys")
        if isinstance(key_map, dict):
            for user, token in key_map.items():
                if user and token:
                    keys[str(user)] = str(token)

        users = data.get("users")
        if isinstance(users, dict):
            for user, token in users.items():
                if user and token:
                    keys[str(user)] = str(token)
        elif isinstance(users, list):
            for item in users:
                if isinstance(item, dict):
                    user = item.get("name") or item.get("user")
                    token = item.get("key") or item.get("token")
                    if user and token:
                        keys[str(user)] = str(token)

        if not keys:
            raise ValueError("No API keys found. Expected `keys:` or `users:` entries")

        return keys

    def _load(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Missing API key file: {self.path}")
        raw = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self._keys = self._parse(raw or {})
        self._mtime_ns = self.path.stat().st_mtime_ns

    def _reload_if_changed(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Missing API key file: {self.path}")
        mtime = self.path.stat().st_mtime_ns
        if mtime != self._mtime_ns:
            self._load()

    def resolve_user(self, token: str) -> Optional[str]:
        self._reload_if_changed()
        for user, key in self._keys.items():
            if secrets.compare_digest(token, key):
                return user
        return None


key_store = ApiKeyStore(REST_API_KEYS_FILE)
security = HTTPBearer(auto_error=False)


def _resolve_path(value: str) -> Path:
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = (Path("/workspace") / p).resolve()
    else:
        p = p.resolve()
    return p


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _validate_input_file(value: str, field: str) -> Path:
    path = _resolve_path(value)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=400, detail=f"{field} not found: {path}")
    if REST_ALLOWED_INPUT_ROOTS and not any(_is_under(path, root) for root in REST_ALLOWED_INPUT_ROOTS):
        roots = ", ".join(str(r) for r in REST_ALLOWED_INPUT_ROOTS)
        raise HTTPException(status_code=400, detail=f"{field} must be inside allowed roots: {roots}")
    return path


def require_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token",
        )

    try:
        user = key_store.resolve_user(credentials.credentials)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"API key config error: {exc}",
        ) from exc

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API token",
        )

    return user


class InferenceRequest(BaseModel):
    cond_image_path: str = Field(..., description="Path to condition image")
    audio_path: str = Field(..., description="Path to audio file")
    model_type: str = Field("pro")
    audio_encode_mode: str = Field("stream")
    seed: int = Field(9999)
    use_face_crop: Optional[bool] = Field(None)
    ckpt_dir: Optional[str] = None
    wav2vec_dir: Optional[str] = None
    timeout_sec: Optional[int] = Field(None, ge=1, le=7200)


app = FastAPI(
    title=f"{os.getenv('BRAND', 'FlashHead Avatar Studio')} REST API",
    description="Simple authenticated inference API for FlashHead Avatar Studio",
    version="1.0.0",
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "keys_file": str(REST_API_KEYS_FILE),
        "output_dir": str(REST_OUTPUT_DIR),
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/v1/whoami")
def whoami(user: str = Depends(require_user)) -> dict:
    return {"user": user}


@app.post("/v1/inference")
def run_inference(request: InferenceRequest, user: str = Depends(require_user)) -> dict:
    if request.model_type not in {"pro", "lite"}:
        raise HTTPException(status_code=400, detail="model_type must be 'pro' or 'lite'")
    if request.audio_encode_mode not in {"stream", "once"}:
        raise HTTPException(status_code=400, detail="audio_encode_mode must be 'stream' or 'once'")

    cond_image = _validate_input_file(request.cond_image_path, "cond_image_path")
    audio_path = _validate_input_file(request.audio_path, "audio_path")

    ckpt_dir = _resolve_path(request.ckpt_dir) if request.ckpt_dir else DEFAULT_CKPT_DIR
    wav2vec_dir = _resolve_path(request.wav2vec_dir) if request.wav2vec_dir else DEFAULT_WAV2VEC_DIR

    if not ckpt_dir.exists():
        raise HTTPException(status_code=400, detail=f"ckpt_dir not found: {ckpt_dir}")
    if not wav2vec_dir.exists():
        raise HTTPException(status_code=400, detail=f"wav2vec_dir not found: {wav2vec_dir}")

    use_face_crop = DEFAULT_USE_FACE_CROP if request.use_face_crop is None else request.use_face_crop

    safe_user = re.sub(r"[^a-zA-Z0-9_-]", "_", user)
    out_dir = REST_OUTPUT_DIR / safe_user
    out_dir.mkdir(parents=True, exist_ok=True)

    req_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{uuid4().hex[:8]}"
    output_path = out_dir / f"res_{req_id}.mp4"

    cmd = [
        "python",
        "generate_video.py",
        "--ckpt_dir",
        str(ckpt_dir),
        "--wav2vec_dir",
        str(wav2vec_dir),
        "--model_type",
        request.model_type,
        "--cond_image",
        str(cond_image),
        "--audio_path",
        str(audio_path),
        "--audio_encode_mode",
        request.audio_encode_mode,
        "--base_seed",
        str(request.seed),
        "--save_file",
        str(output_path),
    ]
    if use_face_crop:
        cmd += ["--use_face_crop", "True"]

    timeout = request.timeout_sec if request.timeout_sec else (REST_REQUEST_TIMEOUT_SEC if REST_REQUEST_TIMEOUT_SEC > 0 else None)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(SOULX_HOME),
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=f"Inference timed out after {exc.timeout} seconds",
        ) from exc

    if proc.returncode != 0:
        stdout_tail = "\n".join(proc.stdout.splitlines()[-30:])
        stderr_tail = "\n".join(proc.stderr.splitlines()[-30:])
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "message": "Inference failed",
                "exit_code": proc.returncode,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            },
        )

    if not output_path.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference completed but output not found: {output_path}",
        )

    return {
        "request_id": req_id,
        "user": user,
        "output_path": str(output_path),
        "download_path": f"/v1/files/{safe_user}/{output_path.name}",
    }


@app.get("/v1/files/{owner}/{filename}")
def get_file(owner: str, filename: str, user: str = Depends(require_user)) -> FileResponse:
    if user != owner:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not allowed")

    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = REST_OUTPUT_DIR / owner / safe_name
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(path=file_path, media_type="video/mp4", filename=safe_name)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("REST_API_HOST", "0.0.0.0"),
        port=int(os.getenv("REST_API_PORT", "8080")),
    )
