"""Bound application-level request work for the same-origin API."""

import logging
from collections import OrderedDict
from time import monotonic

from anyio import fail_after
from starlette.responses import JSONResponse

from app.core.config import settings

logger = logging.getLogger(__name__)


class ResearchAPIGuard:
    def __init__(self, app):
        self.app = app
        self.inflight = 0
        self.windows: OrderedDict[tuple, tuple[float, int]] = OrderedDict()

    def throttle(self, key: tuple, limit: int, seconds: int = 60) -> bool:
        now = monotonic()
        deadline, used = self.windows.get(key, (now + seconds, 0))
        if deadline <= now:
            deadline, used = now + seconds, 0
        if used >= limit:
            return False
        self.windows[key] = (deadline, used + 1)
        self.windows.move_to_end(key)
        if len(self.windows) > 4096:
            self.windows.popitem(last=False)
        return True

    async def __call__(self, scope, receive, send):
        prefix = settings.API_V1_PREFIX + "/"
        if scope["type"] != "http" or not scope["path"].startswith(prefix):
            await self.app(scope, receive, send)
            return

        async def reject(status: int, detail: str):
            headers = {"Cache-Control": "no-store"}
            if status == 429:
                headers["Retry-After"] = "60"
            await JSONResponse({"detail": detail}, status, headers)(
                scope, receive, send
            )

        response_started = False

        async def secure_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name not in {b"cache-control", b"x-content-type-options"}
                ]
                message["headers"] = [
                    *headers,
                    (b"cache-control", b"private, no-store"),
                    (b"x-content-type-options", b"nosniff"),
                ]
            await send(message)

        async def run_api(body_receive):
            try:
                await self.app(scope, body_receive, secure_send)
            except Exception as exc:  # noqa: BLE001 - sanitize unexpected API failures
                logger.warning("API request failed: %s", type(exc).__name__)
                if response_started:
                    raise RuntimeError("Response interrupted.") from None
                await reject(500, "The request could not be completed.")

        if scope["method"] not in {"POST", "PUT", "PATCH", "DELETE"}:
            await run_api(receive)
            return

        headers = dict(scope["headers"])
        if headers.get(b"x-researchlens-request") != b"workspace":
            await reject(403, "Workspace request verification failed.")
            return

        route = scope["path"].removeprefix(prefix)
        ip = (scope.get("client") or ("unknown",))[0]
        auth = route in {"auth/login", "auth/register"}
        if not self.throttle((ip, "auth" if auth else "work"), 10 if auth else 24):
            await reject(429, "Too many requests. Try again in a minute.")
            return
        if self.inflight >= 2:
            await reject(429, "The service is busy. Try again shortly.")
            return

        limit = (
            settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024 + 65536
            if route == "documents/upload"
            else 65536
        )
        self.inflight += 1
        try:
            length = headers.get(b"content-length")
            if length is not None:
                if not length.isdigit() or len(length) > 10:
                    await reject(400, "Invalid request length.")
                    return
                if int(length) > limit:
                    await reject(413, "Request exceeds the size limit.")
                    return
            chunks = []
            size = 0
            try:
                with fail_after(35):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        size += len(message.get("body", b""))
                        if size > limit:
                            await reject(413, "Request exceeds the size limit.")
                            return
                        chunks.append(message)
                        if not message.get("more_body"):
                            break
            except TimeoutError:
                await reject(408, "Request upload timed out.")
                return

            messages = iter(chunks)

            async def replay():
                cached = next(messages, None)
                return cached if cached is not None else await receive()

            await run_api(replay)
        finally:
            self.inflight -= 1
