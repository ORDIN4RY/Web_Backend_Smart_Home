"""
bridge_client.py — Klien WebSocket Reverse-Bridge untuk Laptop -> VPS Backend.

Menghubungkan model AI/CV lokal (app.py di http://127.0.0.1:5000) ke backend-node
di VPS melalui koneksi WebSocket keluar (/ws/model) agar tidak perlu port-forwarding
atau IP publik di laptop.

Contoh pakai:
  python bridge_client.py --server wss://domain-vps-kamu/ws/model
  python bridge_client.py --server ws://IP_VPS:8080/ws/model --token rahasia
"""

import argparse
import json
import os
import socket
import threading
import time
import requests
import websocket


def handle_request(ws, msg: dict, local_url: str):
    req_id = msg.get("id")
    method = str(msg.get("method", "GET")).upper()
    path = str(msg.get("path", "/"))
    body = msg.get("body")
    url = f"{local_url.rstrip('/')}{path}"

    print(f"[bridge] <= RECV req id={req_id} {method} {path}")
    t0 = time.time()
    try:
        resp = requests.request(method, url, json=body, timeout=30)
        try:
            data = resp.json()
        except Exception:
            data = {"raw": resp.text}
        reply = {
            "type": "res",
            "id": req_id,
            "ok": resp.ok,
            "status": resp.status_code,
            "data": data,
        }
    except Exception as exc:
        reply = {
            "type": "res",
            "id": req_id,
            "ok": False,
            "status": 503,
            "data": {"error": f"Local Flask model error: {exc}"},
        }

    elapsed_ms = int((time.time() - t0) * 1000)
    try:
        raw_reply = json.dumps(reply)
        ws.send(raw_reply)
        print(
            f"[bridge] => SEND res id={req_id} status={reply['status']} "
            f"ok={reply['ok']} ({elapsed_ms}ms, {len(raw_reply)} bytes)"
        )
    except Exception as exc:
        print(f"[bridge] gagal kirim response {req_id}: {exc}")


def run_bridge(server_url: str, local_url: str, token: str = "", device_id: str = ""):
    if not device_id:
        device_id = socket.gethostname()

    headers = [f"x-device-id: {device_id}"]
    if token:
        headers.append(f"x-model-token: {token}")

    while True:
        print(f"[bridge] Menghubungkan ke {server_url} (local: {local_url})...")

        def on_open(ws):
            print(f"[bridge] => SEND hello device_id={device_id}")
            ws.send(json.dumps({"type": "hello", "device_id": device_id}))

        def on_message(ws, raw):
            try:
                msg = json.loads(raw)
            except Exception:
                return
            mtype = msg.get("type")
            if mtype == "hello_ack":
                print(f"[bridge] <= RECV hello_ack ok={msg.get('ok')} server_time={msg.get('server_time')}")
            elif mtype == "req":
                threading.Thread(
                    target=handle_request,
                    args=(ws, msg, local_url),
                    daemon=True,
                ).start()

        def on_error(ws, err):
            print(f"[bridge] Error: {err}")

        def on_close(ws, code, reason):
            print(f"[bridge] Koneksi terputus (code={code}, reason={reason}). Reconnect 3 detik...")

        app_ws = websocket.WebSocketApp(
            server_url,
            header=headers,
            on_open=on_open,
            on_message=on_message,
            on_error=on_error,
            on_close=on_close,
        )
        app_ws.run_forever(ping_interval=25, ping_timeout=10)
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Homatix Laptop Model WebSocket Bridge")
    parser.add_argument(
        "--server",
        default=os.getenv("MODEL_BRIDGE_SERVER", "ws://127.0.0.1:8000/ws/model"),
        help="URL WebSocket /ws/model pada backend-node di VPS",
    )
    parser.add_argument(
        "--local",
        default=os.getenv("LOCAL_MODEL_URL", "http://127.0.0.1:5000"),
        help="URL Flask model lokal di laptop",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("MODEL_BRIDGE_TOKEN", ""),
        help="Token opsional (harus sama dengan MODEL_BRIDGE_TOKEN di server)",
    )
    parser.add_argument(
        "--device-id",
        default=os.getenv("MODEL_DEVICE_ID", ""),
        help="Nama device laptop untuk identifikasi di server",
    )
    args = parser.parse_args()
    run_bridge(args.server, args.local, args.token, args.device_id)
