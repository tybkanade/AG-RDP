from pathlib import Path
import re
from playwright.sync_api import sync_playwright

source = Path(__file__).with_name("fig.svg")
svg = source.read_text(encoding="utf-8")
width = 1800
height = 1120
preview_width = round(174 * 96 / 25.4)
preview_height = round(108.27 * 96 / 25.4)
html = (
    '<!doctype html><meta charset="utf-8">'
    f'<style>@page{{size:174mm 108.27mm;margin:0}}'
    f'html,body{{margin:0;background:#fff}}svg{{display:block;width:{preview_width}px;height:{preview_height}px}}'
    '@media print{html,body{width:174mm;height:108.27mm}svg{width:174mm;height:108.27mm}}</style>'
    + svg
)
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": preview_width, "height": preview_height}, device_scale_factor=2)
    page.set_content(html)
    page.evaluate("document.fonts.ready")
    page.screenshot(path=str(source.with_name("fig_nature.png")), full_page=True)
    page.pdf(
        path=str(source.with_name("fig_nature.pdf")),
        width="174mm",
        height="108.27mm",
        print_background=True,
        prefer_css_page_size=True,
        margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
    )
    browser.close()
