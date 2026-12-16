"""Capture genuine dashboard screenshots using the synthetic demo CSV.

Requires a running Streamlit app (default http://localhost:8502) and Google Chrome.
Does not read or use Sample Superstore. Does not commit anything.

Usage (from project root, with Streamlit already running):

    .\\.venv\\Scripts\\python.exe docs/screenshots/capture_synthetic_screenshots.py
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import requests
import websockets

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "data" / "demo" / "synthetic_retail_demo.csv"
OUT = Path(__file__).resolve().parent
APP_URL = "http://localhost:8502"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
DEBUG_PORT = 9223
# Tall enough to include KPI rows plus the first chart band on most sections.
DESKTOP = (1680, 1300)
MOBILE = (390, 844)
SECTIONS = (
    ("Overview", "01-overview.png"),
    ("Sales", "02-sales.png"),
    ("Products", "03-products.png"),
    ("Customers", "04-customers.png"),
    ("Regions", "05-regions.png"),
    ("Discounts", "06-discounts.png"),
    ("Shipping", "07-shipping.png"),
)


async def cdp(ws, method: str, params: dict | None = None, session_id: str | None = None) -> dict:
    message = {"id": int(time.time() * 1000) % 1_000_000_000, "method": method, "params": params or {}}
    if session_id:
        message["sessionId"] = session_id
    await ws.send(json.dumps(message))
    while True:
        raw = json.loads(await ws.recv())
        if raw.get("id") == message["id"]:
            if "error" in raw:
                raise RuntimeError(f"{method}: {raw['error']}")
            return raw.get("result", {})


async def runtime_eval(ws, expression: str, session_id: str, await_promise: bool = False):
    result = await cdp(
        ws,
        "Runtime.evaluate",
        {
            "expression": expression,
            "awaitPromise": await_promise,
            "returnByValue": True,
        },
        session_id,
    )
    return result.get("result", {}).get("value")


async def wait_text(ws, session_id: str, needle: str, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        text = await runtime_eval(ws, "document.body ? document.body.innerText : ''", session_id)
        if text and needle in text:
            return
        await asyncio.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for text: {needle!r}")


async def click_button(ws, session_id: str, label: str) -> bool:
    expression = f"""
    (() => {{
      const buttons = [...document.querySelectorAll('button')];
      const match = buttons.find(b => (b.innerText || '').trim() === {label!r});
      if (!match) return false;
      match.click();
      return true;
    }})()
    """
    return bool(await runtime_eval(ws, expression, session_id))


async def select_section(ws, session_id: str, label: str) -> bool:
    expression = f"""
    (() => {{
      const radios = [...document.querySelectorAll('input[type=radio], [role=radio]')];
      for (const el of radios) {{
        const text = (el.getAttribute('aria-label') || el.value || el.innerText || '').trim();
        const parent = (el.closest('label') || el.parentElement);
        const parentText = parent ? (parent.innerText || '').trim().split('\\n')[0] : '';
        if (text === {label!r} || parentText === {label!r}) {{
          el.click();
          return true;
        }}
      }}
      const labels = [...document.querySelectorAll('label, p, span, div')];
      const hit = labels.find(el => (el.innerText || '').trim() === {label!r});
      if (hit) {{ hit.click(); return true; }}
      return false;
    }})()
    """
    return bool(await runtime_eval(ws, expression, session_id))


async def screenshot(ws, session_id: str, path: Path) -> None:
    result = await cdp(ws, "Page.captureScreenshot", {"format": "png", "fromSurface": True}, session_id)
    path.write_bytes(__import__("base64").b64decode(result["data"]))
    print(f"wrote {path.name} ({path.stat().st_size} bytes)")


async def upload_demo(ws, session_id: str) -> None:
    if not await click_button(ws, session_id, "Upload retailer data"):
        raise RuntimeError("Upload retailer data button not found")
    await wait_text(ws, session_id, "Source file", timeout=30)
    await asyncio.sleep(1)
    doc = await cdp(ws, "DOM.getDocument", {"depth": -1}, session_id)
    # Find file input via querySelector evaluation + requestNode
    remote = await cdp(
        ws,
        "Runtime.evaluate",
        {"expression": "document.querySelector('input[type=file]')", "returnByValue": False},
        session_id,
    )
    object_id = remote.get("result", {}).get("objectId")
    if not object_id:
        raise RuntimeError("file input not found")
    node = await cdp(ws, "DOM.requestNode", {"objectId": object_id}, session_id)
    await cdp(
        ws,
        "DOM.setFileInputFiles",
        {"nodeId": node["nodeId"], "files": [str(DEMO)]},
        session_id,
    )
    await wait_text(ws, session_id, "synthetic_retail_demo.csv", timeout=30)
    # Walk wizard: Continue (map), Continue (validate entry), Validate, Continue x2, Publish
    for _ in range(2):
        if not await click_button(ws, session_id, "Continue"):
            break
        await asyncio.sleep(1.5)
    if not await click_button(ws, session_id, "Validate dataset"):
        raise RuntimeError("Validate dataset not found")
    await asyncio.sleep(2)
    for _ in range(2):
        await click_button(ws, session_id, "Continue")
        await asyncio.sleep(1.5)
    if not await click_button(ws, session_id, "Publish for the next phase"):
        # warnings acceptance path
        await runtime_eval(
            ws,
            """
            (() => {
              const box = [...document.querySelectorAll('input[type=checkbox], [role=checkbox]')]
                .find(el => {
                  const label = (el.getAttribute('aria-label') || el.innerText || el.parentElement?.innerText || '');
                  return label.toLowerCase().includes('reviewed the warnings');
                });
              if (box) box.click();
              return !!box;
            })()
            """,
            session_id,
        )
        await asyncio.sleep(1)
        if not await click_button(ws, session_id, "Publish for the next phase"):
            raise RuntimeError("Publish button not found")
    await wait_text(ws, session_id, "Retailer upload", timeout=60)
    await asyncio.sleep(2)


async def main() -> int:
    if not DEMO.is_file():
        print(f"missing demo csv: {DEMO}", file=sys.stderr)
        return 1
    if not CHROME.is_file():
        print(f"missing chrome: {CHROME}", file=sys.stderr)
        return 1
    try:
        requests.get(APP_URL, timeout=3)
    except Exception as exc:  # noqa: BLE001
        print(f"Streamlit not reachable at {APP_URL}: {exc}", file=sys.stderr)
        return 1

    profile = ROOT / ".chrome-screenshot-profile"
    profile.mkdir(exist_ok=True)
    chrome = subprocess.Popen(
        [
            str(CHROME),
            f"--remote-debugging-port={DEBUG_PORT}",
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
            f"--window-size={DESKTOP[0]},{DESKTOP[1]}",
            APP_URL,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 30
        version = None
        while time.time() < deadline:
            try:
                version = requests.get(f"http://127.0.0.1:{DEBUG_PORT}/json/version", timeout=1).json()
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        if not version:
            raise RuntimeError("Chrome debugging port did not open")
        browser_ws = version["webSocketDebuggerUrl"]
        async with websockets.connect(browser_ws, max_size=50 * 1024 * 1024) as ws:
            targets = requests.get(f"http://127.0.0.1:{DEBUG_PORT}/json/list", timeout=3).json()
            page = next(t for t in targets if t.get("type") == "page")
            attached = await cdp(ws, "Target.attachToTarget", {"targetId": page["id"], "flatten": True})
            session_id = attached["sessionId"]
            await cdp(ws, "Page.enable", session_id=session_id)
            await cdp(ws, "Runtime.enable", session_id=session_id)
            await cdp(
                ws,
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": DESKTOP[0],
                    "height": DESKTOP[1],
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
                session_id,
            )
            await wait_text(ws, session_id, "Retail Analytics", timeout=60)
            await asyncio.sleep(2)
            await upload_demo(ws, session_id)
            # Back to sections if still on upload
            await click_button(ws, session_id, "Back to the seven sections")
            await asyncio.sleep(2)
            await wait_text(ws, session_id, "Active dataset: Retailer upload", timeout=30)

            for label, filename in SECTIONS:
                ok = await select_section(ws, session_id, label)
                if not ok:
                    raise RuntimeError(f"Could not select section {label}")
                await asyncio.sleep(3)
                # Move pointer off charts
                await cdp(ws, "Input.dispatchMouseEvent", {"type": "mouseMoved", "x": 10, "y": 10}, session_id)
                await asyncio.sleep(0.5)
                await screenshot(ws, session_id, OUT / filename)

            # Mobile overview (sidebar collapsed)
            await select_section(ws, session_id, "Overview")
            await asyncio.sleep(2)
            await cdp(
                ws,
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": MOBILE[0],
                    "height": MOBILE[1],
                    "deviceScaleFactor": 2,
                    "mobile": True,
                },
                session_id,
            )
            await asyncio.sleep(2)
            # Prefer collapsed sidebar for the overview phone frame.
            await runtime_eval(
                ws,
                """
                (() => {
                  const closeBtn = [...document.querySelectorAll('button')].find(el => {
                    const label = (el.getAttribute('aria-label') || '').toLowerCase();
                    return label.includes('close sidebar') || label.includes('keyboard_double_arrow_left');
                  });
                  if (closeBtn) closeBtn.click();
                  return true;
                })()
                """,
                session_id,
            )
            await asyncio.sleep(1)
            await screenshot(ws, session_id, OUT / "08-mobile-overview.png")
            # Open sidebar for navigation shot.
            opened = await runtime_eval(
                ws,
                """
                (() => {
                  const openBtn = [...document.querySelectorAll('button')].find(el => {
                    const label = (el.getAttribute('aria-label') || '').toLowerCase();
                    const material = (el.querySelector('[data-testid="stIconMaterial"]') || {}).textContent || '';
                    return (
                      label.includes('keyboard_double_arrow_right')
                      || label.includes('open sidebar')
                      || material.includes('keyboard_double_arrow_right')
                      || material.includes('chevron_right')
                    );
                  });
                  if (openBtn) { openBtn.click(); return 'clicked'; }
                  return 'missing';
                })()
                """,
                session_id,
            )
            print(f"mobile sidebar open: {opened}")
            await asyncio.sleep(2)
            await wait_text(ws, session_id, "Shipping", timeout=20)
            await screenshot(ws, session_id, OUT / "09-mobile-navigation.png")
        print("capture complete")
        return 0
    finally:
        chrome.terminate()
        try:
            chrome.wait(timeout=5)
        except Exception:  # noqa: BLE001
            chrome.kill()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
