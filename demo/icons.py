"""Lucide icons (https://lucide.dev, lucide-static 1.86.0, ISC license), embedded as SVG shapes: no icon font, no network.

  svg(name, size=16, cls="")      inline <svg> element (stroke currentColor) for the HTML parts of the screen
  css_url(name, color)            data: URL of the icon, for CSS backgrounds and masks of Gradio components
"""
from urllib.parse import quote

SHAPES = {
    "search": '<path d="m21 21-4.34-4.34"/><circle cx="11" cy="11" r="8"/>',
    "upload": '<path d="M12 3v12"/><path d="m17 8-5-5-5 5"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>',
    "x": '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
    "chevron-down": '<path d="m6 9 6 6 6-6"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "car": ('<path d="M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4-2.2-2.3c-.5-.4-1.1-.7'
            '-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 1 1 1h2"/><circle cx="7" cy="17" r="2"/>'
            '<path d="M9 17h6"/><circle cx="17" cy="17" r="2"/>'),
    "search-x": '<path d="m13.5 8.5-5 5"/><path d="m8.5 8.5 5 5"/><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "play": '<path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z"/>',
    "pause": '<rect x="14" y="3" width="5" height="18" rx="1"/><rect x="5" y="3" width="5" height="18" rx="1"/>',
    "skip-back": '<path d="M17.971 4.285A2 2 0 0 1 21 6v12a2 2 0 0 1-3.029 1.715l-9.997-5.998a2 2 0 0 1-.003-3.432z"/><path d="M3 20V4"/>',
    "skip-forward": '<path d="M21 4v16"/><path d="M6.029 4.285A2 2 0 0 0 3 6v12a2 2 0 0 0 3.029 1.715l9.997-5.998a2 2 0 0 0 .003-3.432z"/>',
    "loader-circle": '<path d="M21 12a9 9 0 1 1-6.219-8.56"/>',
    "circle-alert": '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
}
ATTRS = 'viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'


def svg(name, size=16, cls=""):
    """Inline SVG of a Lucide icon; its colour follows the CSS `color` of the parent."""
    c = f' class="{cls}"' if cls else ""
    return (f'<svg{c} xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" {ATTRS} stroke="currentColor" '
            f'aria-hidden="true">{SHAPES[name]}</svg>')


def css_url(name, color="black"):
    """url("data:image/svg+xml,...") of an icon drawn in `color` (black for use as a CSS mask)."""
    s = f'<svg xmlns="http://www.w3.org/2000/svg" {ATTRS} stroke="{color}">{SHAPES[name]}</svg>'
    return f'url("data:image/svg+xml,{quote(s)}")'
