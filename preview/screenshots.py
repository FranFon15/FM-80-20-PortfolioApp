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
    browser.close()
