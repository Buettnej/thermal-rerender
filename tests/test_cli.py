import cv2
import numpy as np
import pytest

import thermal_rerender.cli as cli
from rjpeg_factory import make_rjpeg
from thermal_rerender.cli import info_main, main


def _ramp(shape=(512, 640)):
    h, w = shape
    return np.tile(np.linspace(15000, 20000, w), (h, 1)).astype(np.uint16)


def _grey(shape=(512, 640)):
    h, w = shape
    g = np.tile(np.linspace(20, 230, w), (h, 1)).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _file(d, name, model='M3T', **kw):
    return make_rjpeg(d / name, _ramp(), _grey(), model=model, **kw)


def _four(tmp_path):
    d = tmp_path / 'in'
    return [_file(d, 'a.JPG'), _file(d, 'b.JPG'), _file(d, 'c.JPG', model='M30T'),
            _file(d, 'd.JPG', app3=False)]


def test_batch_mixed_cameras_skips_unknown_with_reason(tmp_path, capsys):
    files = _four(tmp_path)
    out = tmp_path / 'out'
    assert main([*map(str, files), '--out', str(out)]) == 0
    text = capsys.readouterr().out
    assert '2 rendered, 2 skipped (source: raw×2' in text
    assert 'profiles: m3t_640×2' in text
    assert 'params:' in text
    assert 'c.JPG' in text and 'M30T' in text and 'thermal-rerender-fit' in text
    assert 'd.JPG' in text
    assert sorted(p.name for p in out.iterdir()) == ['a_whitehot.png', 'b_whitehot.png']
    assert cv2.imread(str(out / 'a_whitehot.png'), cv2.IMREAD_UNCHANGED).shape == (512, 640)


def test_existing_output_skipped_without_overwrite(tmp_path, capsys):
    f = _file(tmp_path, 'a.JPG')
    out = tmp_path / 'out'
    assert main([str(f), '--out', str(out)]) == 0
    capsys.readouterr()
    assert main([str(f), '--out', str(out)]) == 1
    assert 'exists' in capsys.readouterr().out
    assert main([str(f), '--out', str(out), '--overwrite']) == 0


def test_glob_expansion(tmp_path, capsys):
    _file(tmp_path, 'a.JPG')
    _file(tmp_path, 'b.JPG')
    out = tmp_path / 'out'
    assert main([str(tmp_path / '*.JPG'), '--out', str(out)]) == 0
    assert '2 rendered' in capsys.readouterr().out
    assert main([str(tmp_path / '*.TIF'), '--out', str(out)]) == 1
    assert 'no files match' in capsys.readouterr().out


def test_info_prints_fields(tmp_path, capsys):
    f = _file(tmp_path, 'a.JPG')
    g = _file(tmp_path, 'b.JPG', model='M30T')
    h = _file(tmp_path, 'c.JPG', app3=False)
    assert info_main([str(f), str(g), str(h)]) == 0
    text = capsys.readouterr().out
    parts = {}
    cur = None
    for line in text.splitlines():
        if not line.startswith(' '):
            cur = line
            parts[cur] = []
        else:
            parts[cur].append(line.strip())
    a, b, c = (parts[str(x)] for x in (f, g, h))
    for want in ('camera: M3T', 'image size: 640x512', 'profile: m3t_640', 'raw: OK', 'whitehot: yes'):
        assert want in a
    assert 'camera: M30T' in b and 'profile: unknown' in b and 'raw: OK' in b
    assert 'camera: M3T' in c and 'raw: OK' not in c and any(x.startswith('raw: ') for x in c)
    assert all(any(x.startswith('sdk:') for x in blk) for blk in (a, b, c))


def test_all_skipped_exit_1(tmp_path, capsys):
    f = _file(tmp_path, 'a.JPG', app3=False)
    assert main([str(f), '--out', str(tmp_path / 'o')]) == 1
    text = capsys.readouterr().out
    assert '0 rendered, 1 skipped' in text
    assert 'skipped' in text and 'a.JPG' in text and ': ' in text.split('skipped', 2)[-1]


def test_unexpected_exception_fails_file_and_exit_1(tmp_path, capsys, monkeypatch):
    a, b = _file(tmp_path, 'a.JPG'), _file(tmp_path, 'b.JPG')
    real = cli.rerender

    def fake(src, **kw):
        if str(src).endswith('b.JPG'):
            raise RuntimeError('boom')
        return real(src, **kw)

    monkeypatch.setattr(cli, 'rerender', fake)
    assert main([str(a), str(b), '--out', str(tmp_path / 'o')]) == 1
    text = capsys.readouterr().out
    assert '1 rendered' in text and '1 failed' in text
    assert 'RuntimeError: boom' in text and 'Traceback' not in text


def test_usage_error_exit_2(tmp_path):
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path / 'a.JPG')])        # --out missing
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        main(['a', '--out', 'o', '--format', 'bmp'])
    assert e.value.code == 2


def test_format_jpg(tmp_path, capsys):
    f = _file(tmp_path, 'a.JPG')
    out = tmp_path / 'out'
    assert main([str(f), '--out', str(out), '--format', 'jpg']) == 0
    assert (out / 'a_whitehot.jpg').exists()


def test_sdk_dir_configures(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli.sdk, 'configure', lambda p: seen.append(p))
    f = _file(tmp_path, 'a.JPG')
    assert main([str(f), '--out', str(tmp_path / 'o'), '--sdk-dir', 'SDKDIR']) == 0
    assert seen == ['SDKDIR']
    assert (tmp_path / 'o' / 'a_whitehot.png').exists()


def test_missing_input_is_skipped(tmp_path, capsys):
    f = _file(tmp_path, 'a.JPG')
    out = tmp_path / 'o'
    assert main([str(tmp_path / 'nope.JPG'), str(f), '--out', str(out)]) == 0
    text = capsys.readouterr().out
    assert '1 rendered, 1 skipped' in text and 'nope.JPG' in text and 'failed' not in text


def test_bad_params_path_exit_2(tmp_path, capsys):
    f = _file(tmp_path, 'a.JPG')
    assert main([str(f), '--out', str(tmp_path / 'o'), '--params', str(tmp_path / 'x.json')]) == 2
    assert 'x.json' in capsys.readouterr().out
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    assert main([str(f), '--out', str(tmp_path / 'o'), '--params', str(bad)]) == 2
    assert not (tmp_path / 'o' / 'a_whitehot.png').exists()


def test_valid_params_renders(tmp_path, capsys):
    import os
    from thermal_rerender.render import PARAMS_DIR
    f = _file(tmp_path, 'a.JPG')
    p = os.path.join(PARAMS_DIR, 'm3t_640.json')
    assert main([str(f), '--out', str(tmp_path / 'o'), '--params', p]) == 0
    assert (tmp_path / 'o' / 'a_whitehot.png').exists()


def test_info_missing_file_reported(tmp_path, capsys):
    f = _file(tmp_path, 'a.JPG')
    assert info_main([str(tmp_path / 'nope.JPG'), str(f)]) == 0
    text = capsys.readouterr().out
    assert 'nope.JPG' in text and 'raw: OK' in text


def test_sdk_fallback_reported_with_count(tmp_path, capsys):
    d = tmp_path / 'in'
    files = [str(_file(d, 'a.JPG')), str(_file(d, 'b.JPG'))]
    try:
        assert main(files + ['--out', str(tmp_path / 'o'), '--sdk-dir', str(tmp_path / 'nosdk')]) == 0
        out = capsys.readouterr().out
    finally:
        cli.sdk.configure(None)
    assert '2 rendered' in out and 'source: raw×2' in out
    lines = [ln for ln in out.splitlines() if ln.startswith('SDK fallback')]
    assert len(lines) == 1
    assert lines[0].startswith('SDK fallback (2 files): ')
    assert len(lines[0]) > len('SDK fallback (2 files): ')


def test_same_stem_inputs_second_skipped(tmp_path, capsys):
    a = _file(tmp_path / 'a', 'DJI_0001_T.JPG')
    b = _file(tmp_path / 'b', 'DJI_0001_T.JPG')
    for extra in ([], ['--overwrite']):
        out = tmp_path / ('o' + ''.join(extra))
        assert main([str(a), str(b), '--out', str(out), *extra]) == 0
        text = capsys.readouterr().out
        assert '1 rendered, 1 skipped' in text
        assert f'skipped {b}: same output name as {a}' in text
        assert [p.name for p in out.iterdir()] == ['DJI_0001_T_whitehot.png']


def test_source_sdk_without_sdk_exit_2(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli.sdk, 'available', lambda: (False, 'SDK missing here'))
    files = [str(_file(tmp_path, 'a.JPG')), str(_file(tmp_path, 'b.JPG'))]
    assert main(files + ['--out', str(tmp_path / 'o'), '--source', 'sdk']) == 2
    text = capsys.readouterr().out
    assert text.count('SDK missing here') == 1 and '--source' in text
    assert not (tmp_path / 'o').exists() or not any((tmp_path / 'o').iterdir())


def test_camera_jpg_without_pillow_exit_2(tmp_path, capsys, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'PIL', None)
    files = [str(_file(tmp_path, 'a.JPG')), str(_file(tmp_path, 'b.JPG'))]
    assert main(files + ['--out', str(tmp_path / 'o'), '--format', 'camera-jpg']) == 2
    text = capsys.readouterr().out
    assert text.count("pip install 'thermal-rerender[jpeg]'") == 1
    assert not (tmp_path / 'o').exists() or not any((tmp_path / 'o').iterdir())


def test_params_mismatch_skipped_other_value_error_failed(tmp_path, capsys, monkeypatch):
    import os
    from thermal_rerender.render import PARAMS_DIR
    f = _file(tmp_path, 'a.JPG')
    h20t = os.path.join(PARAMS_DIR, 'h20t_640.json')
    assert main([str(f), '--out', str(tmp_path / 'o'), '--params', h20t]) == 1
    text = capsys.readouterr().out
    assert '0 rendered, 1 skipped' in text and 'h20t_640' in text and 'failed' not in text

    def fake(src, **kw):
        raise ValueError('not ours')

    monkeypatch.setattr(cli, 'rerender', fake)
    assert main([str(f), '--out', str(tmp_path / 'o2')]) == 1
    text = capsys.readouterr().out
    assert '0 rendered, 0 skipped, 1 failed' in text and 'ValueError: not ours' in text


def test_literal_path_with_bracket_used_as_is(tmp_path, capsys):
    f = _file(tmp_path / '[2024]', 'x.JPG')
    assert main([str(f), '--out', str(tmp_path / 'o')]) == 0
    assert '1 rendered, 0 skipped' in capsys.readouterr().out
    assert info_main([str(f)]) == 0
    assert 'raw: OK' in capsys.readouterr().out


def test_cli_renders_irb_with_mode_name(tmp_path, capsys):
    from irb_factory import make_irb, ramp_ck
    p = make_irb(tmp_path / 'in' / 'a.IRB', [ramp_ck((48, 64))] * 4)
    assert main([str(p), '--out', str(tmp_path / 'o'), '--params', 'h20t_640']) == 0
    img = cv2.imread(str(tmp_path / 'o' / 'a_whitehot.png'), cv2.IMREAD_UNCHANGED)
    assert img.shape == (48, 64)
    assert 'source: irb×1' in capsys.readouterr().out


def test_cli_irb_without_params_skipped_with_hint(tmp_path, capsys):
    from irb_factory import make_irb, ramp_ck
    p = make_irb(tmp_path / 'a.irb', [ramp_ck()])
    assert main([str(p), '--out', str(tmp_path / 'o')]) == 1
    assert "params" in capsys.readouterr().out


def test_cli_bad_irb_is_skipped(tmp_path, capsys):
    from irb_factory import make_irb, ramp_ck
    p = make_irb(tmp_path / 'a.irb', [ramp_ck()], eps=0.9)
    assert main([str(p), '--out', str(tmp_path / 'o'), '--params', 'h20t_640']) == 1
    out = capsys.readouterr().out
    assert 'skipped' in out and 'emissivity' in out and 'failed' not in out


def test_info_on_irb(tmp_path, capsys):
    from irb_factory import make_irb, ramp_ck
    p = make_irb(tmp_path / 'a.irb', [ramp_ck((48, 64))] * 4)
    assert info_main([str(p)]) == 0
    out = capsys.readouterr().out
    for want in ('format: InfraTec IRB', 'image size: 64x48', 'frames: 4', 'raw: OK'):
        assert want in out
