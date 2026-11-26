import argparse

import uvicorn
from fastapi import FastAPI, HTTPException
from fastmcp import FastMCP

from rest_invocation import get_order_status

rest_api = FastAPI()
mcp = FastMCP("Orders")
mcp.tool(get_order_status)


@rest_api.get("/orders/{order_id}/status")
def order_status(order_id: str):
    if order_id != "123":
        raise HTTPException(status_code=404, detail="Order not found")
    return {"status": "shipped"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["rest", "mcp"])
    if parser.parse_args().mode == "rest":
        uvicorn.run(rest_api, host="127.0.0.1", port=8000)
    else:
        mcp.run(transport="http", host="127.0.0.1", port=8001)
