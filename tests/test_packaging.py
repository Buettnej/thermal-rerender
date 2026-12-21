"""The built wheel and sdist hold the package, LICENSE and README, and nothing else.

The release workflow runs the same checks on the files it publishes:

    python tests/test_packaging.py dist 0.2.0
"""
import importlib.util
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec('build') is None,
                                reason='the "build" package is not installed')

FORBIDDEN_DIRS = ('tests/', 'data/', 'out/', 'build/', 'dist/', 'docs/', 'scripts/', 'experiments/',
                  'plots/', '.github/', '.superpowers/')
FORBIDDEN_SUFFIXES = ('.raw', '.jpg', '.jpeg', '.npz')
SDIST_TOP = {'src', 'LICENSE', 'README.md', 'pyproject.toml', 'PKG-INFO', 'setup.cfg', 'MANIFEST.in'}
WHEEL_MODULES = {'__init__', 'agc', 'api', 'cli', 'compare', 'dataset', 'detail', 'fit', 'kernel',
                 'irb', 'measures', 'profiles', 'render', 'rjpeg', 'sdk', 'tone'}
WHEEL_PARAMS = {'h20t_640', 'm3t_640', 'm3t_sr'}


def _names(wheel_path, sdist_path):
    with zipfile.ZipFile(wheel_path) as z:
        wheel = z.namelist()
    with tarfile.open(sdist_path) as t:
        sdist = t.getnames()
    return wheel, sdist


def check_dist(wheel_path, sdist_path, version=None):
    """Assert that a wheel and an sdist hold only what the package needs."""
    wheel_path, sdist_path = Path(wheel_path), Path(sdist_path)
    if version is not None:
        assert wheel_path.name == f'thermal_rerender-{version}-py3-none-any.whl', wheel_path.name
        assert sdist_path.name == f'thermal_rerender-{version}.tar.gz', sdist_path.name
    wheel, sdist = _names(wheel_path, sdist_path)
    for label, names in (('wheel', wheel), ('sdist', sdist)):
        for n in names:
            rel = n.split('/', 1)[-1] if label == 'sdist' else n
            assert not any(rel.startswith(d) for d in FORBIDDEN_DIRS), (label, n)
            assert not rel.lower().endswith(FORBIDDEN_SUFFIXES), (label, n)
    # Wheel: the package modules and parameters plus the dist-info, nothing else.
    for n in wheel:
        assert n.startswith('thermal_rerender/') or n.split('/')[0].endswith('.dist-info'), n
    pkg = [n[len('thermal_rerender/'):] for n in wheel if n.startswith('thermal_rerender/')]
    modules = {n[:-3] for n in pkg if '/' not in n and n.endswith('.py')}
    params = {n[len('params/'):-5] for n in pkg if n.startswith('params/') and n.endswith('.json')}
    other = [n for n in pkg if not (('/' not in n and n.endswith('.py'))
                                    or (n.startswith('params/') and n.endswith('.json')))]
    assert modules == WHEEL_MODULES, modules ^ WHEEL_MODULES
    assert params == WHEEL_PARAMS, params ^ WHEEL_PARAMS
    assert not other, other
    assert any(n.endswith('licenses/LICENSE') or n.endswith('/LICENSE') for n in wheel)
    assert any(n.endswith('/METADATA') for n in wheel)
    assert any(n.endswith('/entry_points.txt') for n in wheel)
    # Sdist: one root folder with the sources, LICENSE, README and the build files.
    for n in sdist[1:]:                      # the first entry is the root folder itself
        assert n.split('/')[1] in SDIST_TOP, n
    assert any(n.endswith('/src/thermal_rerender/params/m3t_640.json') for n in sdist)
    assert any(n.endswith('/LICENSE') for n in sdist)
    assert any(n.endswith('/README.md') for n in sdist)
    assert not any(n.endswith('/hotspot.py') for n in wheel + sdist)


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp('dist')
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-m', 'build', '--wheel', '--sdist', '--outdir', str(out), str(root)],
                   check=True, capture_output=True, text=True)
    wheels = list(out.glob('*.whl'))
    sdists = list(out.glob('*.tar.gz'))
    assert len(wheels) == 1 and len(sdists) == 1
    return wheels[0], sdists[0]


def test_built_files_are_on_the_allowlist(built):
    import thermal_rerender
    check_dist(*built, version=thermal_rerender.__version__)


def test_allowlist_rejects_a_stray_module(built, tmp_path):
    wheel, sdist = built
    bad = tmp_path / wheel.name
    with zipfile.ZipFile(wheel) as src, zipfile.ZipFile(bad, 'w') as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item))
        dst.writestr('thermal_rerender/hotspot.py', '')
    with pytest.raises(AssertionError):
        check_dist(bad, sdist)


def main(argv=None) -> int:
    """Check the single wheel and sdist in a folder (default: dist), optionally against a version."""
    argv = sys.argv[1:] if argv is None else argv
    folder = Path(argv[0] if argv else 'dist')
    wheels = sorted(folder.glob('*.whl'))
    sdists = sorted(folder.glob('*.tar.gz'))
    if len(wheels) != 1 or len(sdists) != 1:
        print(f'{folder}: expected one wheel and one sdist, found {len(wheels)} and {len(sdists)}')
        return 1
    check_dist(wheels[0], sdists[0], version=argv[1] if len(argv) > 1 else None)
    print(f'{wheels[0].name} and {sdists[0].name}: contents OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
