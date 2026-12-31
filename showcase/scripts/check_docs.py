"""Read SDK docs over ephemeral loopback, without running vendor code."""
import functools
import http.client
import http.server
import pathlib
import sys
import threading

root = pathlib.Path(sys.argv[1])
version = (root / "VERSION").read_text().strip()
print("Reference SDK", version)
if version != "1.10.0":
    raise SystemExit("Review reference SDK version")
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root / "docs"))
with http.server.HTTPServer(("127.0.0.1", 0), handler) as server:
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        for page, marker in [("", "galbot_sdk"), ("installation_system_requirements/", "22.04"),
                             ("installation_pc_wsl2/", "Mirrored"),
                             ("installation_version_compatibility/", "1.18")]:
            conn = http.client.HTTPConnection(*server.server_address, timeout=5)
            conn.request("GET", "/g1/zh/" + page)
            res = conn.getresponse()
            data = res.read().decode()
            conn.close()
            print(page or "index", res.status, marker)
            if res.status != 200 or marker.lower() not in data.lower():
                raise SystemExit("Documentation check failed")
    finally:
        server.shutdown()
        t.join()
