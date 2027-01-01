"""One-shot local-only WebSocket integration test. No robot or network peers."""
import asyncio, json, secrets, time
from pathlib import Path
import numpy as np
from openpi.policies import policy_config,aloha_policy
from openpi.training import config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi_client.websocket_client_policy import WebsocketClientPolicy

async def run():
    policy=policy_config.create_trained_policy(config.get_config("pi05_aloha"),"/data/pi05-g1/models/pi05_base")
    token=secrets.token_hex(12)
    server=WebsocketPolicyServer(policy,host="127.0.0.1",port=7861,metadata={"test_id":token})
    def client():
        c=WebsocketClientPolicy("127.0.0.1",7861)
        assert c.get_server_metadata()["test_id"]==token
        try:
            data=c.infer(aloha_policy.make_aloha_example())
            assert data["actions"].shape==(50,14) and np.isfinite(data["actions"]).all()
            r=dict(status="PASS",shape=list(data["actions"].shape),fixture="aloha",host="127.0.0.1",timing=data["server_timing"])
            Path("reports/policy.json").write_text(json.dumps(r,indent=2))
            print(r)
        finally: c._ws.close()
    task=asyncio.create_task(server.run())
    try:
        await asyncio.sleep(.6)
        if task.done(): await task
        await asyncio.to_thread(client)
    finally:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
asyncio.run(run())
