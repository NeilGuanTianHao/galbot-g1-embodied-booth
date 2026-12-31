#!/usr/bin/env python3
"""Lightweight TCP 127.0.0.1:7875 -> Unix socket /data2/dm05-lab/runs/lab.sock bridge."""
import asyncio
import os
import sys

HOST = os.getenv("DM05_PROXY_HOST", "127.0.0.1")
PORT = int(os.getenv("DM05_PROXY_PORT", "7875"))
SOCK = os.getenv("DM05_UDS_PATH", "/data2/dm05-lab/runs/lab.sock")


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            chunk = await reader.read(65536)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def _handle(c_reader: asyncio.StreamReader, c_writer: asyncio.StreamWriter) -> None:
    try:
        u_reader, u_writer = await asyncio.open_unix_connection(SOCK)
    except Exception:
        c_writer.close()
        return
    await asyncio.gather(_pipe(c_reader, u_writer), _pipe(u_reader, c_writer))


async def main() -> None:
    srv = await asyncio.start_server(_handle, HOST, PORT)
    print(f"[dm05-proxy] listening on http://{HOST}:{PORT} -> {SOCK}", flush=True)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
