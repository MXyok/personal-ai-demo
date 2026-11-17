"""浏览器桌面/手机视口检查与截图（Playwright，headless Chromium）。

运行：::

    PLAYWRIGHT_BROWSERS_PATH=$PWD/data/retrieval_acceptance/browsers \
    LD_LIBRARY_PATH=$PWD/data/retrieval_acceptance/browser_libs/root/usr/lib/x86_64-linux-gnu \
    .venv_browser/bin/python -m tools.browser_qa --base http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _snapshot(page, path: Path, report: dict[str, Any], name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(path), full_page=False)
    report["screenshots"].append({"name": name, "path": str(path), "viewport": page.viewport_size})


def _overflow(page) -> bool:
    return bool(page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1"))


def _wait_answer(page, timeout: int = 120000) -> None:
    page.wait_for_selector(".cards .card", timeout=timeout)
    page.wait_for_function(
        "() => { const el = document.querySelector('.answer-text'); "
        "return el && el.innerText.trim().length > 10 && !document.querySelector('.cursor'); }",
        timeout=timeout,
    )


def run(base: str, out: Path, question: str) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "base": base, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "screenshots": [], "console_errors": [], "page_errors": [], "checks": {},
    }
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        # 桌面
        desktop = browser.new_context(viewport={"width": 1366, "height": 900}, locale="zh-CN")
        page = desktop.new_page()
        page.on("console", lambda message: report["console_errors"].append(message.text) if message.type == "error" else None)
        page.on("pageerror", lambda error: report["page_errors"].append(str(error)))
        page.goto(base, wait_until="networkidle")
        page.wait_for_timeout(1500)
        _snapshot(page, out / "desktop_01_empty.png", report, "desktop_empty")
        report["checks"]["desktop_no_horizontal_overflow"] = not _overflow(page)
        report["checks"]["desktop_same_origin_api"] = bool(
            page.evaluate("location.origin === new URL('/api/health', location.href).origin")
        )
        page.fill("#question", question)
        page.click("#send-button")
        _wait_answer(page, timeout=120000)
        page.wait_for_timeout(800)
        _snapshot(page, out / "desktop_02_answer.png", report, "desktop_answer")
        page.locator(".answer-block").scroll_into_view_if_needed()
        page.wait_for_timeout(300)
        _snapshot(page, out / "desktop_08_answer_detail.png", report, "desktop_answer_detail")
        report["checks"]["desktop_cards_visible"] = page.locator(".cards .card").count() >= 1
        report["checks"]["desktop_answer_text"] = page.locator(".answer-text").inner_text()[:500]
        report["checks"]["desktop_citation_buttons"] = page.locator(".citations .cite").count()
        # 看图：命中帧、缩放、全部帧
        first_thumb = page.locator(".thumb").first
        if first_thumb.count():
            first_thumb.click()
            page.wait_for_selector("#viewer-modal.show", timeout=10000)
            page.wait_for_timeout(600)
            _snapshot(page, out / "desktop_03_viewer.png", report, "desktop_viewer")
            report["checks"]["viewer_has_image"] = page.locator("#viewer-image").get_attribute("src") is not None
            page.click("#viewer-zoom-in")
            page.wait_for_timeout(200)
            if page.locator("#viewer-next").is_enabled():
                page.click("#viewer-next")
                page.wait_for_timeout(300)
            else:
                report["checks"]["viewer_single_frame"] = True
            _snapshot(page, out / "desktop_04_viewer_next.png", report, "desktop_viewer_next")
            page.click("#viewer-all")
            page.wait_for_selector("#event-modal.show", timeout=10000)
            page.wait_for_timeout(500)
            _snapshot(page, out / "desktop_05_event.png", report, "desktop_event_detail")
            report["checks"]["event_frames_grid"] = page.locator(".frame-cell").count()
            page.click("[data-close='event-modal']")
        # 历史会话刷新
        page.reload(wait_until="networkidle")
        page.wait_for_timeout(1000)
        _snapshot(page, out / "desktop_06_reload_history.png", report, "desktop_reload")
        report["checks"]["desktop_history_restored"] = page.locator(".message.assistant").count() >= 1
        desktop.close()

        # 手机 390
        for width, height, name in ((390, 844, "mobile390"), (360, 800, "mobile360")):
            mobile = browser.new_context(
                viewport={"width": width, "height": height}, locale="zh-CN",
                is_mobile=True, has_touch=True, device_scale_factor=2,
            )
            mpage = mobile.new_page()
            mpage.on("console", lambda message: report["console_errors"].append(message.text) if message.type == "error" else None)
            mpage.on("pageerror", lambda error: report["page_errors"].append(str(error)))
            mpage.goto(base, wait_until="networkidle")
            mpage.wait_for_timeout(1200)
            _snapshot(mpage, out / f"{name}_01_empty.png", report, f"{name}_empty")
            report["checks"][f"{name}_no_horizontal_overflow"] = not _overflow(mpage)
            report["checks"][f"{name}_menu_button_visible"] = mpage.locator("#menu-button").is_visible()
            mpage.click("#menu-button")
            mpage.wait_for_timeout(400)
            _snapshot(mpage, out / f"{name}_02_sidebar.png", report, f"{name}_sidebar")
            report["checks"][f"{name}_sidebar_open"] = mpage.locator("#sidebar").evaluate("el => el.classList.contains('open')")
            mpage.click("#sidebar-close")
            mpage.fill("#question", question)
            mpage.click("#send-button")
            _wait_answer(mpage, timeout=120000)
            mpage.wait_for_timeout(600)
            _snapshot(mpage, out / f"{name}_03_answer.png", report, f"{name}_answer")
            report["checks"][f"{name}_cards_visible"] = mpage.locator(".cards .card").count() >= 1
            report["checks"][f"{name}_composer_visible"] = mpage.locator("#composer").is_visible()
            mobile.close()

        # SSE 断网重连（桌面，短时）
        reconnect = browser.new_context(viewport={"width": 1366, "height": 900}, locale="zh-CN")
        rpage = reconnect.new_page()
        rpage.goto(base, wait_until="networkidle")
        rpage.fill("#question", "最近一次查看微信是什么时候？")
        rpage.click("#send-button")
        rpage.wait_for_timeout(1200)
        reconnect.set_offline(True)
        rpage.wait_for_timeout(1500)
        reconnect.set_offline(False)
        try:
            _wait_answer(rpage, timeout=90000)
            report["checks"]["sse_reconnect_answer_visible"] = True
        except Exception as exc:  # noqa: BLE001
            report["checks"]["sse_reconnect_answer_visible"] = False
            report["checks"]["sse_reconnect_error"] = str(exc)
        report["checks"]["sse_no_duplicate_cards"] = (
            rpage.locator(".message.assistant").count() == 1
        )
        _snapshot(rpage, out / "desktop_07_reconnect.png", report, "desktop_reconnect")
        reconnect.close()
        browser.close()
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    report["ok"] = (
        not report["page_errors"]
        and report["checks"].get("desktop_no_horizontal_overflow", False)
        and report["checks"].get("desktop_cards_visible", False)
        and report["checks"].get("mobile390_no_horizontal_overflow", False)
        and report["checks"].get("mobile360_no_horizontal_overflow", False)
    )
    (out / "browser_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8765")
    parser.add_argument("--out", default=str(ROOT / "data/retrieval_acceptance/20261111_web/screenshots"))
    parser.add_argument("--question", default="最近看了哪些和博士论文有关的内容？")
    args = parser.parse_args(argv)
    report = run(args.base, Path(args.out), args.question)
    print(json.dumps({"ok": report["ok"], "checks": report["checks"],
                      "console_errors": report["console_errors"][:10],
                      "page_errors": report["page_errors"][:10]}, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
