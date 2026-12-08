"""
Tests fuer den Datensatzaufbau der DJI-WhiteHot-Nachbildung.

Die heikle Stelle ist die Trennung nach Flug: zwei Bilder desselben Fluges
sehen fast gleich aus, und ein Modell, das auf dem einen angepasst und auf dem
anderen geprueft wird, misst sich selbst.
"""
import os

import cv2
import numpy as np
import pytest

from thermal_rerender import dataset as ds


@pytest.mark.parametrize('model,w,h,expected', [
    ('M3T', 640, 512, 'm3t_640'),
    ('M3T', 1280, 1024, 'm3t_sr'),
    ('ZH20T', 640, 512, 'h20t_640'),
    ('MAVIC2-ENTERPRISE-ADVANCED', 640, 512, None),
    ('M3T', 800, 600, None),
])
def test_mode_of(model, w, h, expected):
    assert ds.mode_of(model, w, h) == expected


def test_flight_key():
    assert ds.flight_key('DJI_20240612213930_0009_T') == '20240612'
    assert ds.flight_key('DJI_20240612213930_0009_T.JPG') == '20240612'
    assert ds.flight_key('DJI_0805_T') == 'unknown'


def test_split_by_flight_never_shares_a_flight():
    names = [f'DJI_202406{d:02d}1200{i:02d}_{i:04d}_T'
             for d in range(1, 7) for i in range(5)]
    fit, hold = ds.split_by_flight(names, holdout_frac=0.35, seed=0)
    assert fit and hold
    assert sorted(fit + hold) == sorted(names)
    assert not {ds.flight_key(n) for n in fit} & {ds.flight_key(n) for n in hold}


def test_segments_split_on_time_gaps():
    names = ['DJI_20240528140100_0001_T', 'DJI_20240528140200_0002_T',
             'DJI_20240528141000_0003_T',               # 8 min Pause
             'DJI_20240529090000_0004_T', 'DJI_0805_T']
    seg = ds.segments(names, gap_s=180)
    assert seg['DJI_20240528140100_0001_T'] == seg['DJI_20240528140200_0002_T']
    assert len({seg[n] for n in names}) == 4


def test_split_within_one_day_keeps_segments_whole():
    names = [f'DJI_20240528{h:02d}{m:02d}00_{i:04d}_T'
             for i, (h, m) in enumerate((h, m) for h in (14, 15, 16, 17) for m in (0, 1, 2))]
    fit, hold = ds.split_by_flight(names, holdout_frac=0.35, seed=0)
    assert fit and hold
    seg = ds.segments(names)
    assert not {seg[n] for n in fit} & {seg[n] for n in hold}


def test_holdout_share_follows_image_count_not_segment_count():
    """Ein Abschnitt mit 1 Bild und einer mit 30 duerfen nicht gleich zaehlen."""
    names = ([f'DJI_20240528100000_{i:04d}_T' for i in range(1)] +
             [f'DJI_202405281100{i:02d}_{i:04d}_T' for i in range(30)] +
             [f'DJI_202405281200{i:02d}_{i:04d}_T' for i in range(15)] +
             [f'DJI_202405281300{i:02d}_{i:04d}_T' for i in range(14)])
    for seed in range(5):
        fit, hold = ds.split_by_flight(names, holdout_frac=0.35, seed=seed)
        assert 0.2 <= len(hold) / len(names) <= 0.55


def _write_pair(root, stem, jpeg_bgr):
    cv2.imwrite(str(root / f'{stem}.JPG'), jpeg_bgr)
    np.zeros((512, 640), np.float32).tofile(root / f'{stem}_temp.raw')
    (root / 'index.csv').write_text(f'stem,model,width,height\n{stem},M3T,640,512\n')


def test_load_pair_flags_colour_jpeg(tmp_path):
    colour = np.zeros((512, 640, 3), np.uint8)
    colour[..., 2] = 200                                    # rot
    _write_pair(tmp_path, 'DJI_20240101120000_0001_T', colour)
    p = ds.load_pair('DJI_20240101120000_0001_T', str(tmp_path))
    assert p.whitehot is False
    assert p.mode == 'm3t_640'


def _gradient_pair(root, stem, invert):
    """Temperatur steigt nach rechts; das JPEG ist grau, steigend oder fallend."""
    t = np.tile(np.linspace(0, 20, 640, dtype=np.float32), (512, 1))
    g = np.round(t / 20 * 200 + 20).astype(np.uint8)
    if invert:
        g = 255 - g
    cv2.imwrite(str(root / f'{stem}.JPG'), np.dstack([g, g, g]))
    t.tofile(root / f'{stem}_temp.raw')
    (root / 'index.csv').write_text(f'stem,model,width,height\n{stem},M3T,640,512\n')


def test_blackhot_is_not_taken_for_whitehot(tmp_path):
    """BlackHot ist ebenso grau; erkennbar nur an der fallenden Kennlinie."""
    _gradient_pair(tmp_path, 'DJI_20240101120000_0001_T', invert=True)
    assert ds.load_pair('DJI_20240101120000_0001_T', str(tmp_path)).whitehot is False


def test_rising_grey_is_whitehot(tmp_path):
    _gradient_pair(tmp_path, 'DJI_20240101120000_0001_T', invert=False)
    assert ds.load_pair('DJI_20240101120000_0001_T', str(tmp_path)).whitehot is True


def test_load_pairs_keeps_only_whitehot_of_mode(tmp_path):
    grey = np.full((512, 640, 3), 90, np.uint8)
    _write_pair(tmp_path, 'DJI_20240101120000_0001_T', grey)
    pairs = ds.load_pairs(str(tmp_path), 'm3t_640')
    assert len(pairs) == 1
    assert pairs[0].temp.shape == (512, 640) and pairs[0].temp.dtype == np.float32
    assert pairs[0].jpeg.shape == (512, 640) and pairs[0].jpeg.dtype == np.float64   # --root unchanged
    assert ds.load_pairs(str(tmp_path), 'h20t_640') == []


# --------------------------------------------------------------------------
# R-JPEG folder loader for the fit
# --------------------------------------------------------------------------

def _rjpeg_pair_folder(root):
    from rjpeg_factory import make_rjpeg
    counts = np.tile(np.linspace(17900, 19300, 640), (512, 1)).astype(np.uint16)
    g = np.tile(np.linspace(20, 230, 640), (512, 1)).astype(np.uint8)
    grey = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    ironbow = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    make_rjpeg(root / 'DJI_20240528100000_0001_T.JPG', counts, grey, model='M3T')
    make_rjpeg(root / 'DJI_20240528110000_0002_T.JPG', counts, ironbow, model='M3T')
    make_rjpeg(root / 'DJI_20240528120000_0003_T.jpg', counts, grey, model='M30T')
    make_rjpeg(root / 'DJI_20240528130000_0004_T.JPG', counts, grey, model='M3T', app3=False)
    make_rjpeg(root / 'DJI_20240528140000_0005_T.JPG', counts, grey, model='M3T', truncate=True)
    (root / 'notes.txt').write_text('not an image')


def test_load_rjpeg_pairs_groups_by_profile_and_reports_skips(tmp_path):
    from thermal_rerender.rjpeg import read_rjpeg
    _rjpeg_pair_folder(tmp_path)
    groups, skipped = ds.load_rjpeg_pairs(tmp_path)
    assert set(groups) == {'m3t_640', 'm30t_640x512'}
    m3t = groups['m3t_640']
    assert [p.stem for p in m3t] == ['DJI_20240528100000_0001_T', 'DJI_20240528110000_0002_T']
    assert [p.whitehot for p in m3t] == [True, False]
    assert m3t[1].temp is None and m3t[1].jpeg is None    # only counted, no image arrays
    assert m3t[1].unit == 'approx_celsius' and m3t[1].profile.name == 'm3t_640'
    frame = read_rjpeg(tmp_path / 'DJI_20240528100000_0001_T.JPG', 'raw')
    p = m3t[0]
    np.testing.assert_array_equal(p.temp, frame.data)
    assert p.jpeg.dtype == np.float32 and p.jpeg.shape == (512, 640)   # half the memory of float64
    np.testing.assert_array_equal(p.jpeg, frame.image.astype(np.float32))
    assert p.sdk is None and p.mode == 'm3t_640'
    assert p.unit == 'approx_celsius' and p.profile.name == 'm3t_640'
    (u,) = groups['m30t_640x512']
    assert u.unit == 'counts' and u.profile.model == 'M30T' and u.profile.count_line is None
    assert sorted(os.path.basename(f) for f, _ in skipped) == [
        'DJI_20240528130000_0004_T.JPG', 'DJI_20240528140000_0005_T.JPG']
    assert all('no radiometric raw data' in reason for _, reason in skipped)


def test_load_rjpeg_pairs_rejects_bad_source(tmp_path):
    with pytest.raises(ValueError, match='source'):
        ds.load_rjpeg_pairs(tmp_path, source='auto')
