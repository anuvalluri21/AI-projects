import argparse

import uvicorn
from fastmcp import FastMCP

from rest_endpoint import rest_api
from rest_invocation import get_order_status

mcp = FastMCP("Orders")
mcp.tool(get_order_status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["rest", "mcp"])
    if parser.parse_args().mode == "rest":
        uvicorn.run(rest_api, host="127.0.0.1", port=8000)
    else:
        mcp.run(transport="http", host="127.0.0.1", port=8001)
