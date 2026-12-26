import secrets
import time

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

router = APIRouter(prefix="/images", tags=["Images"])

MAX_IMAGE_BYTES = 10 * 1024 * 1024
TTL_SECONDS = 3600
MAX_ENTRIES = 60

# In-memory only: token -> (bytes, media_type, expires_at). Never written to disk.
_store: dict[str, tuple[bytes, str, float]] = {}


class EphemeralImageURL(BaseModel):
    url: str
    expires_in: int
    bytes: int


def _sniff_image_type(content: bytes) -> str | None:
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "image/webp"
    return None


def _evict_expired() -> None:
    now = time.time()
    for token in [t for t, entry in _store.items() if entry[2] <= now]:
        del _store[token]


@router.post("/url", response_model=EphemeralImageURL)
async def create_image_url(request: Request, file: UploadFile = File(...)):
    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    media_type = _sniff_image_type(content)
    if media_type is None:
        raise HTTPException(
            status_code=400, detail="Only PNG, JPEG, GIF and WebP images are supported."
        )

    _evict_expired()
    if len(_store) >= MAX_ENTRIES:
        oldest = min(_store, key=lambda t: _store[t][2])
        del _store[oldest]

    token = secrets.token_urlsafe(18)
    _store[token] = (content, media_type, time.time() + TTL_SECONDS)
    url = f"{str(request.base_url).rstrip('/')}/images/{token}"
    return EphemeralImageURL(url=url, expires_in=TTL_SECONDS, bytes=len(content))


@router.get("/{token}")
async def get_image(token: str):
    _evict_expired()
    entry = _store.get(token)
    if entry is None:
        raise HTTPException(status_code=404, detail="Image URL expired or not found.")
    content, media_type, _ = entry
    return Response(
        content=content,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=3600", "X-Content-Type-Options": "nosniff"},
    )
