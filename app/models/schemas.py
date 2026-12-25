import re
from typing import Annotated, Any, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from typing_extensions import TypedDict

MAX_IMAGE_URLS = 10

_DATA_IMAGE_URL_RE = re.compile(
    r"^data:image/(?:png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/=]+$",
    re.IGNORECASE,
)
_IMAGE_URL_ALIASES = AliasChoices(
    "image_urls", "img_urls", "images", "image_url", "img_url"
)


def _validate_image_url(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Image URL must be a string.")
    url = value.strip()
    is_http = url.lower().startswith(("http://", "https://")) and not any(
        c.isspace() for c in url
    )
    if is_http or _DATA_IMAGE_URL_RE.match(url):
        return url
    raise ValueError(
        "Invalid image URL: expected an http(s) URL or a base64 data:image/... URL."
    )


def _normalize_image_urls(value: Any) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    urls: list[str] = []
    for item in items:
        if isinstance(item, dict):
            item = item.get("image_url", item.get("url"))
            if isinstance(item, dict):
                item = item.get("url")
        urls.append(_validate_image_url(item))
    return urls


def _dedupe(urls: list[str]) -> list[str]:
    return list(dict.fromkeys(urls))


class AgentState(TypedDict):
    """LangGraph execution state representing the conversation workflow."""

    messages: Annotated[list[AnyMessage], add_messages]
    exam: str | None
    user_id: str | None
    session_id: str | None


class ChatTurn(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    role: Literal["user", "assistant", "system"]
    content: str | list[dict[str, Any]] = ""
    image_urls: list[str] | None = Field(
        default=None,
        validation_alias=_IMAGE_URL_ALIASES,
        description="One or more image URLs (http/https or base64 data:image/...) attached to this turn.",
    )

    @field_validator("image_urls", mode="before")
    @classmethod
    def _normalize_images(cls, value: Any) -> list[str] | None:
        return _normalize_image_urls(value) if value is not None else None

    @field_validator("content")
    @classmethod
    def _validate_content_images(
        cls, value: str | list[dict[str, Any]]
    ) -> str | list[dict[str, Any]]:
        if isinstance(value, list):
            for block in value:
                if block.get("type") == "image_url":
                    _normalize_image_urls([block.get("image_url")])
        return value

    def text_and_images(self) -> tuple[str, list[str]]:
        if isinstance(self.content, str):
            return self.content.strip(), _dedupe(_normalize_image_urls(self.image_urls))

        texts: list[str] = []
        urls = _normalize_image_urls(self.image_urls)
        for block in self.content:
            block_type = block.get("type")
            if block_type == "text" and isinstance(block.get("text"), str):
                texts.append(block["text"])
            elif block_type == "image_url":
                urls.extend(_normalize_image_urls([block.get("image_url")]))
            elif block_type == "image":
                source = block.get("source")
                if isinstance(source, dict):
                    if source.get("type") == "url":
                        urls.extend(_normalize_image_urls([source.get("url")]))
                    elif (
                        source.get("type") == "base64"
                        and source.get("media_type")
                        and source.get("data")
                    ):
                        urls.extend(
                            _normalize_image_urls(
                                [f"data:{source['media_type']};base64,{source['data']}"]
                            )
                        )
        return "".join(texts).strip(), _dedupe(urls)

    @model_validator(mode="after")
    def _check_image_limit(self) -> "ChatTurn":
        if len(self.text_and_images()[1]) > MAX_IMAGE_URLS:
            raise ValueError(
                f"At most {MAX_IMAGE_URLS} image URLs are allowed per message."
            )
        return self


class AgentChatRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    session_id: str
    user_id: str
    messages: list[ChatTurn]
    stream: bool = False
    exam: str | None = None
    assistant_id: str | None = "assistant"
    image_urls: list[str] | None = Field(
        default=None,
        validation_alias=_IMAGE_URL_ALIASES,
        description="Image URLs attached to the latest user turn (one or many).",
    )

    @field_validator("image_urls", mode="before")
    @classmethod
    def _normalize_request_images(cls, value: Any) -> list[str] | None:
        return _normalize_image_urls(value) if value is not None else None

    def resolve_user_input(self) -> tuple[str, list[str]]:
        user_turns = [m for m in self.messages if m.role == "user"]
        text, urls = user_turns[-1].text_and_images() if user_turns else ("", [])
        urls.extend(_normalize_image_urls(self.image_urls))
        return text, _dedupe(urls)

    @model_validator(mode="after")
    def _check_request_image_limit(self) -> "AgentChatRequest":
        if len(self.resolve_user_input()[1]) > MAX_IMAGE_URLS:
            raise ValueError(
                f"At most {MAX_IMAGE_URLS} image URLs are allowed per request."
            )
        return self


class ChatMessageCreateDB(BaseModel):
    session_id: str
    sender_id: str
    sender_type: Literal["user", "assistant"]
    message: str


class ChatMessageReadDB(ChatMessageCreateDB):
    id: str
    created_at: int
    updated_at: int | None = None
    deleted_at: int | None = None


class SessionSummaryOutput(BaseModel):
    summary: str = Field(
        ...,
        description="A concise, compressed academic summary of the conversation including topics, key concepts, formulas, resolved doubts, and student progress.",
    )


class SessionSummaryDB(BaseModel):
    id: str
    session_id: str
    summary: str
    messages_count: int
    created_at: int
    updated_at: int | None = None


class DocumentUploadResponse(BaseModel):
    filename: str
    chunks_indexed: int
    message: str


class DocumentDeleteResponse(BaseModel):
    filename: str
    chunks_deleted: int
    message: str


class RetrievalFilterInput(BaseModel):
    query: str = Field(..., description="Target search query or core academic topic.")
    subject: str | None = Field(
        None, description="Academic subject (e.g., Physics, Chemistry, Mathematics)."
    )
