#!/usr/bin/env python3
"""Enhance sitemap.xml with accurate git lastmod dates and validate SEO files."""

from __future__ import annotations

import gzip
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

SITEMAP_NS = "http://www.sitemaps.org/schemas/sitemap/0.9"
DEFAULT_SITE_URL = "https://noctillio-ai.github.io/AutoTimm"


def resolve_doc_source(url_path: str, site_url: str, docs_dir: Path) -> Path | None:
    """Map a sitemap URL back to its Markdown source file under docs/."""
    prefix = site_url.rstrip("/") + "/"
    if not url_path.startswith(prefix):
        return None

    rel = url_path[len(prefix) :].strip("/")
    if not rel:
        candidate = docs_dir / "index.md"
        return candidate if candidate.exists() else None

    for candidate in (docs_dir / f"{rel}.md", docs_dir / rel / "index.md"):
        if candidate.exists():
            return candidate
    return None


def get_git_lastmod(file_path: Path, project_root: Path) -> str | None:
    """Return the ISO date (YYYY-MM-DD) of the last git commit touching file_path."""
    try:
        rel_path = file_path.relative_to(project_root)
        result = subprocess.run(
            ["git", "log", "-1", "--format=%cs", "--", str(rel_path)],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        date_str = result.stdout.strip()
        if len(date_str) == 10 and date_str[4] == "-" and date_str[7] == "-":
            return date_str
    except Exception:
        pass
    return None


def enhance_sitemap(
    sitemap_path: Path,
    project_root: Path,
    site_url: str = DEFAULT_SITE_URL,
) -> int:
    """Add accurate lastmod, changefreq, and priority metadata to sitemap URLs."""
    tree = ET.parse(sitemap_path)
    root = tree.getroot()

    ns = {"sm": SITEMAP_NS}
    ET.register_namespace("", SITEMAP_NS)

    docs_dir = project_root / "docs"
    fallback_date = datetime.now().astimezone().strftime("%Y-%m-%d")
    seen_locs: set[str] = set()
    url_count = 0

    for url in list(root.findall("sm:url", ns)):
        loc = url.find("sm:loc", ns)
        if loc is None or not loc.text:
            root.remove(url)
            continue

        url_path = loc.text.strip()
        if url_path in seen_locs:
            root.remove(url)
            continue
        seen_locs.add(url_path)
        url_count += 1

        if url_path.rstrip("/") == site_url.rstrip("/"):
            priority = "1.0"
            changefreq = "weekly"
        elif "/getting-started/" in url_path:
            priority = "0.9"
            changefreq = "weekly"
        elif "/user-guide/" in url_path:
            priority = "0.8"
            changefreq = "weekly"
        elif "/examples/" in url_path:
            priority = "0.8"
            changefreq = "monthly"
        elif "/api/" in url_path:
            priority = "0.7"
            changefreq = "monthly"
        elif "/troubleshooting/" in url_path:
            priority = "0.7"
            changefreq = "monthly"
        else:
            priority = "0.6"
            changefreq = "monthly"

        source_doc = resolve_doc_source(url_path, site_url, docs_dir)
        lastmod_date = (
            get_git_lastmod(source_doc, project_root) if source_doc else None
        ) or fallback_date

        lastmod = url.find("sm:lastmod", ns)
        if lastmod is None:
            lastmod = ET.SubElement(url, f"{{{SITEMAP_NS}}}lastmod")
        lastmod.text = lastmod_date

        changefreq_elem = url.find("sm:changefreq", ns)
        if changefreq_elem is None:
            changefreq_elem = ET.SubElement(url, f"{{{SITEMAP_NS}}}changefreq")
        changefreq_elem.text = changefreq

        priority_elem = url.find("sm:priority", ns)
        if priority_elem is None:
            priority_elem = ET.SubElement(url, f"{{{SITEMAP_NS}}}priority")
        priority_elem.text = priority

    ET.indent(tree, space="  ")
    tree.write(sitemap_path, encoding="UTF-8", xml_declaration=True)

    # Keep compressed sitemap.xml.gz in sync if present
    gz_path = sitemap_path.with_suffix(".xml.gz")
    if gz_path.exists():
        with sitemap_path.open("rb") as src, gzip.open(gz_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    # Remove any leftover backup files so they are never published
    bak_path = sitemap_path.with_suffix(".xml.bak")
    if bak_path.exists():
        bak_path.unlink()

    print(f"Enhanced sitemap with {url_count} unique URLs: {sitemap_path}")
    return url_count


def copy_robots_txt(project_root: Path, site_url: str = DEFAULT_SITE_URL) -> None:
    """Copy robots.txt to site directory and verify its sitemap reference."""
    source = project_root / "docs" / "robots.txt"
    dest = project_root / "site" / "robots.txt"

    if not source.exists():
        print(f"Warning: robots.txt not found at {source}")
        return

    content = source.read_text(encoding="utf-8")
    sitemap_ref = f"Sitemap: {site_url.rstrip('/')}/sitemap.xml"

    if sitemap_ref not in content:
        print("Warning: robots.txt doesn't reference sitemap correctly")
        print(f"  Expected: {sitemap_ref}")

    shutil.copy(source, dest)
    print(f"Copied robots.txt to {dest}")


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent if script_dir.name == "scripts" else script_dir
    sitemap_path = project_root / "site" / "sitemap.xml"

    if not sitemap_path.exists():
        print(f"Error: Sitemap not found at {sitemap_path}")
        sys.exit(1)

    enhance_sitemap(sitemap_path, project_root, DEFAULT_SITE_URL)
    copy_robots_txt(project_root, DEFAULT_SITE_URL)
