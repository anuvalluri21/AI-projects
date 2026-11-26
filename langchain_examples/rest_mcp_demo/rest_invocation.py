from urllib.parse import quote

import httpx


def get_order_status(order_id: str) -> str:
    """Look up the shipping status of an order by its ID."""
    safe_id = quote(order_id, safe="")
    response = httpx.get(
        f"http://127.0.0.1:8000/orders/{safe_id}/status", timeout=5
    )
    if response.status_code == 404:
        return "Order not found"
    response.raise_for_status()
    return response.json()["status"]
