import asyncio
from time import perf_counter

from httpx2 import AsyncClient


async def benchmark_endpoint(
    client: AsyncClient,
    endpoint: str,
) -> None:
    start = perf_counter()
    tasks = [client.get(endpoint) for _ in range(5)]
    responses = await asyncio.gather(*tasks)
    elapsed = perf_counter() - start
    for response in responses:
        assert response.status_code == 200

    print(f"{endpoint} took {elapsed:.2f} seconds")


async def main() -> None:
    endpoints = [
        "/sync",
        "/async-blocking",
        "/async-nonblocking",
        "/async-thread",
    ]

    async with AsyncClient(
        base_url="http://127.0.0.1:8001",
        timeout=30.0,
    ) as client:
        for endpoint in endpoints:
            await benchmark_endpoint(client, endpoint)


if __name__ == "__main__":
    asyncio.run(main())
