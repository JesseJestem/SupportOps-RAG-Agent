# FastAPI concurrency experiment

The [demo app](async_demo.py) simulates two seconds of waiting per request. The [benchmark](benchmark.py) sends five requests together to each endpoint, times the group with `perf_counter` and checks every response for HTTP 200. It finishes one group before starting the next.

## Run locally

Use the [project setup](../README.md#quickstart) through dependency installation. Skip the API key, indexing and chat server. Start one worker from the repository root.

```bash
python -m uvicorn experiments.async_demo:app --port 8001 --workers 1
```

In a second terminal, activate the same environment and run the client from the repository root.

```bash
python -m experiments.benchmark
```

## Elapsed time for five requests

| Endpoint | Wait method | Expected | Historical run |
|---|---|---:|---:|
| `/sync` | Worker threads run `time.sleep` | ~2 s | 2.02 s |
| `/async-blocking` | `time.sleep` blocks the event loop | ~10 s | 10.01 s |
| `/async-nonblocking` | `asyncio.sleep` yields to other requests | ~2 s | 2.00 s |
| `/async-thread` | `asyncio.to_thread` moves the wait to a worker | ~2 s | 2.01 s |

The historical timings come from the previous project README. It records Linux, Python 3.13.5, FastAPI 0.128.2, Uvicorn 0.48.0 and httpx 0.28.1. The current benchmark imports httpx2. The two clients and local scheduling can affect timings.

With one worker, a blocking sleep inside an async handler makes the five waits run in sequence. The other handlers allow the waits to overlap when enough threads are available. This experiment measures simulated waiting and says nothing about retrieval or generation latency.
