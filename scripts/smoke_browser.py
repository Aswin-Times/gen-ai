"""Synthetic, offline browser check. No Kaggle games, model or score."""

import json
from datetime import datetime, timezone
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright


LOG = Path(__file__).resolve().parents[1] / "logs" / "browser-smoke.json"
HTML = """
<style>
  body { background: #101010 }
  #target { position: absolute; top: 32px; left: 24px; width: 32px;
            height: 32px; background: #dc2020 }
</style>
<div id="target"></div>
<script>
  const box = document.getElementById("target");
  document.addEventListener("keydown", e => {
    if (e.code === "Space") {
      box.style.left = "104px";
      box.style.background = "#2060e0";
    }
  });
  box.addEventListener("click", () => box.style.background = "#20dc40");
</script>
"""


def observe(page, stage, x, expected):
    with Image.open(BytesIO(page.screenshot(type="jpeg", quality=95))) as image:
        if image.format != "JPEG" or image.size != (160, 96):
            raise AssertionError(f"{stage}: unexpected frame {image.format} {image.size}")
        rgb = image.convert("RGB").getpixel((x, 48))
    # Allow a small deviation from the CSS color due to JPEG compression.
    if any(abs(a - b) > 12 for a, b in zip(rgb, expected)):
        raise AssertionError(f"{stage}: expected {expected} at ({x}, 48), got {rgb}")
    return {"stage": stage, "pixel": [x, 48], "rgb": rgb}


def main():
    report = {
        "check": "synthetic browser smoke", "kaggle": False, "model": None,
        "utc": datetime.now(timezone.utc).isoformat(), "status": "failed",
        "playwright": version("playwright"), "pillow": version("pillow"),
        "jpeg_checks": [],
    }
    checks = report["jpeg_checks"]
    if LOG.is_symlink() or (LOG.exists() and json.loads(LOG.read_text()).get("check") != report["check"]):
        raise FileExistsError(f"Refusing to overwrite an unrelated file: {LOG}")
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            report["chromium"] = browser.version
            page = browser.new_page(offline=True, viewport={"width": 160, "height": 96})
            page.set_content(HTML)
            checks.append(observe(page, "initial", 40, (220, 32, 32)))
            page.keyboard.press("Space")
            checks.append(observe(page, "after Space", 120, (32, 96, 224)))
            page.mouse.click(120, 48)
            checks.append(observe(page, "after click", 120, (32, 220, 64)))
            browser.close()
        report["status"] = "passed"
    except Exception as exc:
        # Preserve the first relevant diagnostic without saving the process log.
        lines = str(exc).splitlines()
        reason = next((s for s in lines if "Operation not permitted" in s), lines[0] if lines else "")
        report["error"] = f"{type(exc).__name__}: {reason[:250]}"
        raise
    finally:
        LOG.parent.mkdir(exist_ok=True)
        LOG.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Synthetic browser smoke {report['status']}: {LOG}")


if __name__ == "__main__":
    main()
