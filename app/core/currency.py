"""INR exchange-rate context for travel budget estimates."""

import asyncio
import json
import math
import re
import time
from email.utils import parsedate_to_datetime
from typing import Any

import requests

INR_RATES_URL = "https://open.er-api.com/v6/latest/INR"
_CACHE_TTL_SECONDS = 6 * 60 * 60
_MAX_STALE_SECONDS = 24 * 60 * 60
_cached_rates: dict[str, Any] | None = None
_cached_at = 0.0


def parse_inr_rates(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("result") != "success":
        raise ValueError("Exchange-rate provider returned an unsuccessful response.")

    rates = payload.get("rates")
    updated_at = payload.get("time_last_update_utc")
    if (
        payload.get("base_code") != "INR"
        or not isinstance(rates, dict)
        or not isinstance(updated_at, str)
        or not updated_at.strip()
    ):
        raise ValueError("Exchange-rate provider returned an invalid INR rate table.")

    try:
        normalized_update_time = parsedate_to_datetime(updated_at.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError("Exchange-rate provider returned an invalid update time.") from exc

    valid_rates = {
        currency: float(rate)
        for currency, rate in rates.items()
        if isinstance(currency, str)
        and re.fullmatch(r"[A-Z]{3}", currency)
        and isinstance(rate, (int, float))
        and not isinstance(rate, bool)
        and math.isfinite(rate)
        and rate > 0
    }
    if not math.isclose(valid_rates.get("INR", 0), 1.0):
        raise ValueError("Exchange-rate provider did not include the INR base rate.")

    return {
        "provider": "ExchangeRate-API",
        "updated_at": normalized_update_time.strftime("%a, %d %b %Y %H:%M:%S %z"),
        "base_code": "INR",
        "rates": valid_rates,
    }


def _fetch_inr_rates() -> dict[str, Any]:
    response = requests.get(INR_RATES_URL, timeout=5)
    response.raise_for_status()
    return parse_inr_rates(response.json())


def _format_rate_context(rates: dict[str, Any], stale: bool = False) -> str:
    context = json.dumps(rates, ensure_ascii=False, separators=(",", ":"))
    if stale:
        return (
            "Refresh failed; use these cached indicative rates only and clearly "
            f"identify their update time: {context}"
        )
    return context


async def get_inr_exchange_rates() -> str:
    global _cached_rates, _cached_at

    now = time.monotonic()
    age = now - _cached_at
    if _cached_rates is not None and age < _CACHE_TTL_SECONDS:
        return _format_rate_context(_cached_rates)

    try:
        rates = await asyncio.to_thread(_fetch_inr_rates)
    except (requests.RequestException, TypeError, ValueError) as exc:
        print(
            f"INR exchange-rate lookup failed: {type(exc).__name__}",
            flush=True,
        )
        if _cached_rates is not None and age < _MAX_STALE_SECONDS:
            return _format_rate_context(_cached_rates, stale=True)
        return (
            "Unavailable. Do not invent exchange rates or show foreign-currency "
            "amounts as INR; mark any unconvertible cost as unavailable."
        )

    _cached_rates = rates
    _cached_at = time.monotonic()
    return _format_rate_context(rates)
