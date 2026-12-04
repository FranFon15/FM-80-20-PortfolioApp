"""Takes screenshots of every tab of the running app (used by the Preview workflow on GitHub).
Usage: python preview/screenshots.py http://localhost:8501 output_folder"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
TABS = ["Strategy", "Performance", "Risk", "Savings plan", "Retirement simulation", "Method"]

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 2400})
    page.goto(URL, wait_until="networkidle")
    page.get_by_text("Global Growth Portfolio").first.wait_for(timeout=180_000)   # data downloaded
    page.wait_for_timeout(5_000)
    for i, name in enumerate(TABS, start=1):
        page.get_by_role("tab", name=name).click()
        page.wait_for_timeout(4_000)                  # let the charts draw
        if name == "Performance":                     # open the explanations box too
            page.get_by_text("What do these numbers mean").click()
            page.wait_for_timeout(1_000)
        page.screenshot(path=str(OUT / f"{i}_{name.replace(' ', '_').lower()}.png"))
        print("saved", name)

    # A user changing an assumption (for the prospectus): equity weight 80% -> 70%, Performance tab
    page.set_viewport_size({"width": 1440, "height": 1250})
    page.get_by_role("slider").first.focus()
    for _ in range(2):                                # the slider moves in steps of 5%
        page.keyboard.press("ArrowLeft")
        page.wait_for_timeout(500)
    page.wait_for_timeout(6_000)
    page.get_by_role("tab", name="Performance").click()
    page.wait_for_timeout(4_000)
    page.screenshot(path=str(OUT / "7_changed_equity_weight.png"))
    print("saved changed assumption")

    # Buy-and-hold at the group's weights: shows how far the weights drift without rebalancing
    page.get_by_text("Reset to the group").click()
    page.wait_for_timeout(5_000)
    page.get_by_test_id("stSidebarUserContent").get_by_text("Never (buy-and-hold)").click()
    page.wait_for_timeout(6_000)
    page.get_by_role("tab", name="Strategy").click()
    page.wait_for_timeout(4_000)
    page.screenshot(path=str(OUT / "8_buy_and_hold.png"))
    print("saved buy-and-hold")
    browser.close()
