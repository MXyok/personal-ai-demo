"""画像/意图页面浏览器验收（桌面 1366 + 手机 390/360）。

运行::

    FONTCONFIG_FILE=$PWD/data/retrieval_acceptance/fonts/fonts.conf \
    PLAYWRIGHT_BROWSERS_PATH=$PWD/data/retrieval_acceptance/browsers \
    LD_LIBRARY_PATH=$PWD/data/retrieval_acceptance/browser_libs/root/usr/lib/x86_64-linux-gnu \
    .venv_browser/bin/python -m tools.profile_browser_qa --base http://127.0.0.1:8769 \
      --out data/profile_acceptance/20261111_profile/screenshots
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _overflow(page) -> bool:
    return bool(page.evaluate("document.documentElement.scrollWidth > window.innerWidth + 1"))


def _shot(page, out: Path, report: dict[str, Any], name: str) -> None:
    path = out / f"{name}.png"
    page.screenshot(path=str(path), full_page=False)
    report["screenshots"].append({"name": name, "path": str(path),
                                  "viewport": page.viewport_size})


def _open_profile(page, base: str) -> None:
    page.goto(base, wait_until="networkidle")
    page.wait_for_timeout(800)
    page.click('.view-tab[data-view="profile"]')
    page.wait_for_timeout(500)
    page.click('#profile-presets .chip[data-preset="all"]')
    page.wait_for_timeout(800)
    # 首次进入默认 24h；如果切换时恰好仍在加载，点第二次确保拉到全部范围。
    page.click('#profile-presets .chip[data-preset="all"]')
    page.wait_for_function(
        "() => document.querySelectorAll('#profile-content .profile-card').length >= 20",
        timeout=60000,
    )
    page.wait_for_timeout(500)


def run(base: str, out: Path) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "base": base, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checks": {}, "console_errors": [], "page_errors": [], "screenshots": [],
    }
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)

        def attach(page) -> None:
            page.on("console", lambda message: report["console_errors"].append(message.text)
                    if message.type == "error" else None)
            page.on("pageerror", lambda error: report["page_errors"].append(str(error)))

        # 桌面：画像/意图/详情/记忆弹窗
        desktop = browser.new_context(viewport={"width": 1366, "height": 900}, locale="zh-CN")
        page = desktop.new_page()
        attach(page)
        _open_profile(page, base)
        report["checks"]["desktop_no_horizontal_overflow"] = not _overflow(page)
        report["checks"]["desktop_profile_cards"] = page.locator("#profile-content .profile-card").count()
        report["checks"]["desktop_supported_section"] = page.locator(
            "#profile-content .profile-section", has_text="有支持的结论"
        ).count()
        _shot(page, out, report, "desktop_01_profile")
        first_detail = page.locator("#profile-content .profile-card").first.locator(
            "button", has_text="详情与证据"
        )
        first_detail.click()
        page.wait_for_selector("#profile-detail-modal.show", timeout=10000)
        page.wait_for_timeout(700)
        report["checks"]["desktop_detail_modal"] = page.locator("#profile-detail-modal.show").count()
        report["checks"]["desktop_detail_evidence_rows"] = page.locator(
            "#profile-detail-body .evidence-row"
        ).count()
        report["checks"]["desktop_detail_version_history"] = page.locator(
            "#profile-detail-body .version-row"
        ).count()
        _shot(page, out, report, "desktop_02_detail")
        page.click('#profile-detail-modal [data-close="profile-detail-modal"]')
        page.click('.view-tab[data-view="intent"]')
        page.wait_for_timeout(800)
        report["checks"]["desktop_intent_cards"] = page.locator("#intent-content .intent-card").count()
        report["checks"]["desktop_intent_timeline"] = page.locator(
            "#intent-content .intent-timeline li"
        ).count()
        _shot(page, out, report, "desktop_03_intent")
        page.click('.view-tab[data-view="profile"]')
        page.wait_for_timeout(400)
        page.locator("#profile-content button", has_text="记住一条").first.click()
        page.wait_for_selector("#memory-modal.show", timeout=5000)
        report["checks"]["desktop_memory_modal"] = page.locator("#memory-modal.show").count()
        _shot(page, out, report, "desktop_04_memory")
        page.click('#memory-modal [data-close="memory-modal"]')

        # 问答 → P 引用 → 画像详情
        page.click('.view-tab[data-view="chat"]')
        page.wait_for_timeout(300)
        page.click("#new-conversation")
        page.wait_for_timeout(500)
        page.click('#preset-chips .chip[data-preset="all"]')
        page.fill("#question", "我最近关注什么？")
        page.click("#send-button")
        page.wait_for_function(
            "() => document.querySelectorAll('.citations .cite.profile').length >= 1",
            timeout=90000,
        )
        report["checks"]["chat_profile_citations"] = page.locator(".citations .cite.profile").count()
        _shot(page, out, report, "desktop_05_chat_profile_citation")
        page.locator(".citations .cite.profile").first.click()
        page.wait_for_selector("#profile-detail-modal.show", timeout=10000)
        report["checks"]["chat_citation_opens_profile_detail"] = page.locator(
            "#profile-detail-modal.show"
        ).count()
        _shot(page, out, report, "desktop_06_citation_detail")
        desktop.close()

        # 手机视口
        for width, height, name in ((390, 844, "mobile390"), (360, 800, "mobile360")):
            context = browser.new_context(
                viewport={"width": width, "height": height}, locale="zh-CN",
                is_mobile=True, has_touch=True,
            )
            page = context.new_page()
            attach(page)
            _open_profile(page, base)
            checks = {
                f"{name}_no_horizontal_overflow": not _overflow(page),
                f"{name}_profile_cards": page.locator("#profile-content .profile-card").count(),
                f"{name}_tabs_visible": page.locator(".view-tabs").is_visible(),
            }
            report["checks"].update(checks)
            _shot(page, out, report, f"{name}_01_profile")
            page.locator("#profile-content .profile-card").first.locator(
                "button", has_text="详情与证据"
            ).click()
            page.wait_for_selector("#profile-detail-modal.show", timeout=10000)
            report["checks"][f"{name}_detail_modal"] = page.locator(
                "#profile-detail-modal.show"
            ).count()
            report["checks"][f"{name}_detail_no_overflow"] = not _overflow(page)
            _shot(page, out, report, f"{name}_02_detail")
            page.click('#profile-detail-modal [data-close="profile-detail-modal"]')
            page.click('.view-tab[data-view="intent"]')
            page.wait_for_timeout(700)
            report["checks"][f"{name}_intent_cards"] = page.locator(
                "#intent-content .intent-card"
            ).count()
            _shot(page, out, report, f"{name}_03_intent")
            context.close()
        browser.close()
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    report["ok"] = (
        not report["console_errors"] and not report["page_errors"]
        and all(value is not False for key, value in report["checks"].items()
                if "overflow" in key or "visible" in key or "modal" in key)
    )
    (out / "browser_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8769")
    parser.add_argument("--out", default=str(ROOT / "data/profile_acceptance/20261111_profile/screenshots"))
    args = parser.parse_args()
    report = run(args.base, Path(args.out))
    print(json.dumps(report["checks"], ensure_ascii=False, indent=2))
    print("errors", report["console_errors"], report["page_errors"])


if __name__ == "__main__":
    main()
