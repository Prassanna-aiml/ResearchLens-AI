"""Coordinate workspace requests across threads and local backend processes."""

import fcntl
import hashlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from anyio import sleep
from fastapi import Depends

from app.core.config import settings
from app.workspace.auth import CurrentUser, User


@asynccontextmanager
async def workspace_lock(owner: str, *, write: bool) -> AsyncIterator[None]:
    database = settings.WORKSPACE_DB.resolve()
    directory = database.with_name(database.name + ".locks")
    directory.mkdir(mode=0o700, exist_ok=True)
    name = hashlib.sha256(owner.encode()).hexdigest()
    operation = fcntl.LOCK_EX if write else fcntl.LOCK_SH
    with (directory / name).open("ab") as lock:
        while True:
            try:
                fcntl.flock(lock, operation | fcntl.LOCK_NB)
            except BlockingIOError:
                await sleep(0.05)
            else:
                break
        yield


async def read_workspace(user: CurrentUser) -> AsyncIterator[User]:
    async with workspace_lock(user.id, write=False):
        yield user


async def write_workspace(user: CurrentUser) -> AsyncIterator[User]:
    async with workspace_lock(user.id, write=True):
        yield user


WorkspaceReader = Annotated[User, Depends(read_workspace)]
WorkspaceWriter = Annotated[User, Depends(write_workspace)]
