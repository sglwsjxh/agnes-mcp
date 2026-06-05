"""Tests for Agnes image client behavior."""

import json

import httpx
import pytest

from agnes_mcp.client import MAX_IMAGE_BYTES, AgnesClient
from agnes_mcp.config import AgnesSettings
from agnes_mcp.errors import APIError, TimeoutError, ValidationError
from agnes_mcp.models import Base64MediaInput, PathMediaInput, UrlMediaInput

IMAGE_ENDPOINT = "https://apihub.agnes-ai.com/v1/images/generations"


def make_client() -> AgnesClient:
    settings = AgnesSettings(AGNES_API_KEY="test-key", _env_file=None)
    return AgnesClient(settings)


def request_json(request: httpx.Request) -> dict:
    return json.loads(request.content.decode())


@pytest.mark.asyncio
async def test_t2i_posts_expected_payload(respx_mock):
    route = respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )
    client = make_client()

    try:
        result = await client.create_image("draw a cat")
    finally:
        await client.close()

    assert result == {"data": [{"url": "https://example.com/out.png"}]}
    assert route.called
    payload = request_json(route.calls.last.request)
    assert payload == {
        "model": "agnes-image-2.1-flash",
        "prompt": "draw a cat",
        "extra_body": {"response_format": "url"},
    }


@pytest.mark.asyncio
async def test_i2i_with_url_images_sets_extra_body_image(respx_mock):
    route = respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )
    client = make_client()
    images = [UrlMediaInput(type="url", url="https://example.com/in.png")]

    try:
        await client.create_image("restyle", images=images)
    finally:
        await client.close()

    payload = request_json(route.calls.last.request)
    assert payload["extra_body"]["image"] == ["https://example.com/in.png"]


@pytest.mark.asyncio
async def test_i2i_with_base64_images_normalizes_to_data_uri(respx_mock):
    route = respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )
    client = make_client()
    images = [
        Base64MediaInput(
            type="base64",
            data="dGVzdA==",
            media_type="image/jpeg",
        )
    ]

    try:
        await client.create_image("restyle", images=images)
    finally:
        await client.close()

    payload = request_json(route.calls.last.request)
    assert payload["extra_body"]["image"] == [
        "data:image/jpeg;base64,dGVzdA=="
    ]


@pytest.mark.asyncio
async def test_i2i_with_path_image_normalizes_to_data_uri(respx_mock, tmp_path):
    route = respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )
    client = make_client()
    image_path = tmp_path / "in.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    images = [PathMediaInput(type="path", path=str(image_path))]

    try:
        await client.create_image("restyle", images=images)
    finally:
        await client.close()

    payload = request_json(route.calls.last.request)
    assert payload["extra_body"]["image"] == [
        "data:image/png;base64,iVBORw0KGgo="
    ]


@pytest.mark.asyncio
async def test_i2i_with_mixed_url_and_base64_images(respx_mock):
    route = respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )
    client = make_client()
    data_uri = "data:image/png;base64,dGVzdA=="
    images = [
        UrlMediaInput(type="url", url="https://example.com/in.png"),
        Base64MediaInput(type="base64", data=data_uri),
    ]

    try:
        await client.create_image("mix", images=images)
    finally:
        await client.close()

    payload = request_json(route.calls.last.request)
    assert payload["extra_body"]["image"] == [
        "https://example.com/in.png",
        data_uri,
    ]


@pytest.mark.asyncio
async def test_i2i_with_mixed_path_and_url_images(respx_mock, tmp_path):
    route = respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )
    client = make_client()
    image_path = tmp_path / "in.jpg"
    image_path.write_bytes(b"jpg")
    images = [
        PathMediaInput(type="path", path=str(image_path)),
        UrlMediaInput(type="url", url="https://example.com/in.png"),
    ]

    try:
        await client.create_image("mix", images=images)
    finally:
        await client.close()

    payload = request_json(route.calls.last.request)
    assert payload["extra_body"]["image"] == [
        "data:image/jpeg;base64,anBn",
        "https://example.com/in.png",
    ]


@pytest.mark.asyncio
async def test_http_error_raises_api_error(respx_mock):
    respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(500, text="server exploded")
    )
    client = make_client()

    try:
        with pytest.raises(APIError) as exc_info:
            await client.create_image("draw")
    finally:
        await client.close()

    assert exc_info.value.status_code == 500
    assert exc_info.value.response_body == "server exploded"


@pytest.mark.asyncio
async def test_timeout_raises_custom_timeout_error(respx_mock):
    respx_mock.post(IMAGE_ENDPOINT).mock(
        side_effect=httpx.ReadTimeout("request timed out")
    )
    client = make_client()

    try:
        with pytest.raises(TimeoutError):
            await client.create_image("draw")
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_size_parameter_is_passed(respx_mock):
    route = respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )
    client = make_client()

    try:
        await client.create_image("wide", size="1024x768")
    finally:
        await client.close()

    payload = request_json(route.calls.last.request)
    assert payload["size"] == "1024x768"


@pytest.mark.asyncio
async def test_raw_string_url_passed_to_create_image(respx_mock):
    route = respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )
    client = make_client()

    try:
        await client.create_image("use raw url", images=["https://example.com/in.png"])
    finally:
        await client.close()

    payload = request_json(route.calls.last.request)
    assert payload["extra_body"]["image"] == ["https://example.com/in.png"]


@pytest.mark.asyncio
async def test_mixed_image_array_rejects_invalid_item(respx_mock):
    client = make_client()

    try:
        with pytest.raises(ValidationError):
            await client.create_image(
                "bad mix",
                images=["https://example.com/in.png", "not a url or base64"],
            )
    finally:
        await client.close()

    assert not respx_mock.calls


@pytest.mark.asyncio
async def test_oversized_base64_rejected_near_20mb_boundary():
    client = make_client()
    oversized = "A" * ((20 * 1024 * 1024 + 1 + 2) // 3 * 4)

    try:
        with pytest.raises(ValidationError):
            client._normalize_images([Base64MediaInput(type="base64", data=oversized)])
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_oversized_path_image_rejected(tmp_path):
    client = make_client()
    image_path = tmp_path / "oversized.png"
    image_path.write_bytes(b"\0" * (MAX_IMAGE_BYTES + 1))

    try:
        with pytest.raises(ValidationError):
            client._normalize_images([PathMediaInput(type="path", path=str(image_path))])
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_path_image_with_unsupported_extension_raises_validation_error(tmp_path):
    client = make_client()
    image_path = tmp_path / "image.txt"
    image_path.write_bytes(b"text")

    try:
        with pytest.raises(ValidationError):
            client._normalize_images([PathMediaInput(type="path", path=str(image_path))])
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_raw_path_dict_normalizes_to_data_uri(respx_mock, tmp_path):
    route = respx_mock.post(IMAGE_ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"url": "https://example.com/out.png"}]},
        )
    )
    client = make_client()
    image_path = tmp_path / "in.webp"
    image_path.write_bytes(b"webp")

    try:
        await client.create_image(
            "use raw dict",
            images=[{"type": "path", "path": str(image_path)}],
        )
    finally:
        await client.close()

    payload = request_json(route.calls.last.request)
    assert payload["extra_body"]["image"] == [
        "data:image/webp;base64,d2VicA=="
    ]
