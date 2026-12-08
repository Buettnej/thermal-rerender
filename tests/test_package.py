"""
Tests for the package metadata.
"""
import thermal_rerender


def test_version_matches_installed_metadata():
    from importlib.metadata import version
    assert thermal_rerender.__version__ == version('thermal-rerender')


def test_build_system_supports_pep639_license():
    """license = "MIT" with license-files needs setuptools 77 or newer (PEP 639)."""
    import re
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text(encoding='utf-8')
    assert 'license-files' in text
    m = re.search(r'requires\s*=\s*\[\s*"setuptools>=(\d+)', text)
    assert m and int(m.group(1)) >= 77
