import argparse
import asyncio


async def main():
    parser = argparse.ArgumentParser(description="Compare REST and MCP calls.")
    parser.add_argument("mode", choices=["rest", "mcp", "both"], nargs="?", default="both")
    parser.add_argument("--order-id", default="123")
    args = parser.parse_args()

    if args.mode in ("rest", "both"):
        from rest_invocation import get_order_status

        print("REST:", get_order_status(args.order_id))

    if args.mode in ("mcp", "both"):
        from mcp_invocation import get_order_status_via_mcp

        print("MCP:", await get_order_status_via_mcp(args.order_id))


if __name__ == "__main__":
    asyncio.run(main())
