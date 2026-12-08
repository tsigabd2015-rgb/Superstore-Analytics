"""Data Upload page.

The workflow itself stays in ``dashboard.upload_page``. This module only
places that workflow in the page registry.
"""

from __future__ import annotations


def render() -> None:
    """Render the existing upload, mapping, and validation workflow."""
    from dashboard.upload_page import render_upload_page

    render_upload_page()


if __name__ == "__main__":
    from dashboard.page_support import render_as_standalone

    render_as_standalone(render)
