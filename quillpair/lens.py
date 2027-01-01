"""Local crop editor and an explicit handoff to Google's image search UI."""
import base64
import io
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

HOME = "https://www.google.com/?hl=en"
EDITOR = Path(__file__).with_name("lens.html").resolve().as_uri()


def clean_png(value):
    if not isinstance(value, str) or len(value) > 12_000_000:
        raise ValueError("Invalid preview size.")
    raw = base64.b64decode(value, validate=True)
    with Image.open(io.BytesIO(raw), formats=["PNG"]) as im:
        if min(im.size) < 16 or max(im.size) > 1600 or im.is_animated:
            raise ValueError("Invalid preview dimensions.")
        output = io.BytesIO()
        rgb = im.convert("RGB")
        rgb.info.clear()
        rgb.save(output, format="PNG")
        return output.getvalue()


def check_origin(url):
    if urlsplit(url).netloc not in ("www.google.com", "images.google.com", "lens.google.com") or urlsplit(url).scheme != "https":
        raise ValueError("Check the Google page, then retry.")


def submit(page, payload):
    page.goto(HOME, wait_until="domcontentloaded", timeout=25000)
    check_origin(page.url)
    inputs = page.locator('input[type=file][accept*="image"]')
    if not inputs.count():
        trigger = page.locator('[aria-label*="Search by image" i], [title*="Search by image" i], [aria-label*="Google Lens" i]').first
        trigger.click(timeout=9000)
    picker = inputs.first
    picker.wait_for(state="attached", timeout=6000)
    check_origin(page.url)
    picker.set_input_files({"name":"crop.png", "mimeType":"image/png", "buffer":payload}, timeout=9000)


def main():
    import argparse
    import webbrowser
    parser = argparse.ArgumentParser()
    parser.add_argument("--automated", action="store_true", help="Experimental Google upload handoff")
    if not parser.parse_args().automated:
        if not webbrowser.open(EDITOR):
            raise SystemExit("Open quillpair/lens.html in Chrome.")
        return
    from playwright.sync_api import sync_playwright, Error
    with sync_playwright() as pw:
        for channel in ("chrome", "msedge"):
            try:
                browser = pw.chromium.launch(channel=channel, headless=False, chromium_sandbox=True)
                break
            except Error:
                continue
        else:
            raise SystemExit("Chrome or Edge could not start. Open quillpair/lens.html in Chrome for manual search.")
        editor = browser.new_page(no_viewport=True)
        editor.goto(EDITOR)
        # Keep Google separate from the editor. No browser extensions, local vault or login cookies.
        web = browser.new_context(no_viewport=True, locale="en-US", accept_downloads=False)
        result = None
        try:
            while not editor.is_closed() and editor.url == EDITOR:
                editor.wait_for_timeout(350)
                if editor.url != EDITOR:
                    break
                job = editor.evaluate("window.takeApprovedCrop?.()")
                if not job:
                    continue
                try:
                    png = clean_png(job)
                    if result is None or result.is_closed():
                        result = web.new_page()
                    result.bring_to_front()
                    submit(result, png)
                    message = "Crop passed to the Google upload control. Check the Google tab for results."
                except (Error, ValueError, OSError):
                    message = "Search handoff interrupted. If Google asks for consent, review it in that tab and retry. You can also right-click the preview in Chrome to use Lens."
                    if result and not result.is_closed():
                        check = urlsplit(result.url)
                        if check.hostname == "consent.google.com":
                            message = "Review Google's consent page, then return here and search again."
                finally:
                    job = png = None
                if not editor.is_closed() and editor.url == EDITOR:
                    editor.evaluate("msg => window.finishSearch(msg)", message)
        except Error:
            if not editor.is_closed():
                raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
