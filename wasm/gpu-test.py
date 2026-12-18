"""Run the GPU package integration test in isolated Chromium with SwiftShader."""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "http://localhost"
FILES = {
    "/wasm/gpu-test.html": "text/html",
    "/pkg/tsnc.js": "text/javascript",
    "/pkg/tsnc_bg.wasm": "application/wasm",
    "/editor/dist/index.html": "text/html",
    "/editor/dist/tsnc_editor.js": "text/javascript",
    "/editor/dist/tsnc_editor_bg.wasm": "application/wasm",
}


def serve(route):
    # Intercept every request so the page only receives local build artifacts.
    url = route.request.url
    path = url.removeprefix(ORIGIN)
    if path in FILES:
        route.fulfill(path=ROOT / path[1:], content_type=FILES[path])
    else:
        route.abort()


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("TSNC_CHROMIUM"),
            args=[
                "--enable-unsafe-webgpu",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
            ],
        )
        try:
            page = browser.new_page()
            page.route("**/*", serve)
            page.on("console", lambda msg: print(msg.text))
            errors = []
            page.on("pageerror", lambda err: errors.append(err))
            page.goto(ORIGIN + "/wasm/gpu-test.html")
            page.wait_for_function("document.body.dataset.status !== 'running'", timeout=120_000)
            result = page.locator("#result").inner_text()
            if page.locator("body").get_attribute("data-status") != "pass":
                raise RuntimeError(result)
            print(result)
            page.goto(ORIGIN + "/editor/dist/index.html")
            page.wait_for_function("!document.querySelector('#status') && document.querySelector('canvas').width > 300")
            if errors:
                raise RuntimeError(str(errors))
            print("Editor initialized")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
