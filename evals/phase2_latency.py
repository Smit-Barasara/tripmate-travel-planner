"""Measure sequential versus concurrent specialist latency with fake work."""

import asyncio
import statistics
import time


async def fake_specialist(delay: float) -> None:
    await asyncio.sleep(delay)


async def run_once() -> tuple[float, float]:
    delay = 0.05
    started = time.perf_counter()
    await fake_specialist(delay)
    await fake_specialist(delay)
    await fake_specialist(delay)
    sequential = time.perf_counter() - started

    started = time.perf_counter()
    await asyncio.gather(
        fake_specialist(delay),
        fake_specialist(delay),
        fake_specialist(delay),
    )
    parallel = time.perf_counter() - started
    return sequential, parallel


async def main() -> None:
    samples = [await run_once() for _ in range(20)]
    sequential = statistics.mean(item[0] for item in samples)
    parallel = statistics.mean(item[1] for item in samples)
    print(f"sequential_mean_seconds={sequential:.6f}")
    print(f"parallel_mean_seconds={parallel:.6f}")
    print(f"simulated_reduction_percent={(1 - parallel / sequential) * 100:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
