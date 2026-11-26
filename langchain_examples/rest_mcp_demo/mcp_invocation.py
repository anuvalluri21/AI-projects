from langchain.mcp import MCPAdapter


async def get_order_status_via_mcp(order_id: str):
    """Discover and invoke the order-status tool on the MCP server."""
    async with MCPAdapter("http://127.0.0.1:8001/mcp") as adapter:
        tools = await adapter.list_tools()
        for tool in tools:
            if tool.name == "get_order_status":
                return await tool.ainvoke({"order_id": order_id})
    raise LookupError("The MCP server did not advertise get_order_status")
