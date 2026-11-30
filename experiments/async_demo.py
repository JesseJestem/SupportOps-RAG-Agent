import asyncio
import time

from fastapi import FastAPI

app = FastAPI(title="FastAPI Concurrency Experiment")


@app.get("/sync")
def sync_endpoint() -> dict[str, str]:
    time.sleep(2)
    return {"status": "ok"}


@app.get("/async-blocking")
async def async_blocking_endpoint() -> dict[str, str]:
    time.sleep(2)  # noqa: ASYNC251
    return {"status": "ok"}


@app.get("/async-nonblocking")
async def async_nonblocking_endpoint() -> dict[str, str]:
    await asyncio.sleep(2)
    return {"status": "ok"}


@app.get("/async-thread")
async def async_thread_endpoint() -> dict[str, str]:
    await asyncio.to_thread(time.sleep, 2)
    return {"status": "ok"}
