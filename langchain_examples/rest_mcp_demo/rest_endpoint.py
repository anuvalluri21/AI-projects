from fastapi import FastAPI, HTTPException

rest_api = FastAPI()


@rest_api.get("/orders/{order_id}/status")
def order_status(order_id: str) -> dict[str, str]:
    if order_id != "123":
        raise HTTPException(status_code=404, detail="Order not found")
    return {"status": "shipped"}
