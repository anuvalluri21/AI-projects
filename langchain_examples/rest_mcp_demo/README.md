# REST and MCP order-status demo

Both paths look up sample order `123` using the same REST API. The MCP path discovers `get_order_status` on the MCP server before invoking it. Neither path needs a model or API key.

`rest_endpoint.py` defines the FastAPI route. `rest_invocation.py` calls that route over HTTP, and `orders_demo.py` starts either server.

Install the dependencies from this directory:

```powershell
python -m pip install -r requirements.txt
```

Start the REST and MCP servers in separate terminals:

```powershell
python orders_demo.py rest
```

```powershell
python orders_demo.py mcp
```

Run the client in a third terminal:

```powershell
python other_agent.py both --order-id 123
```

The result should contain `shipped` for both paths. Pass `rest` or `mcp` to run just one path. The `rest` client mode only needs the REST server. The `mcp` client mode needs both servers.
