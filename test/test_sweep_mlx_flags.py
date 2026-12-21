import json
import sys
import pytest

import sweep_mlx_flags as sweep


def test_clean_matrix(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'plan'
    monkeypatch.setattr(sys, 'argv', ['sweep', '--out', str(root), '--dry-run'])
    monkeypatch.setenv('BASICMODEL_DEVICE', 'cpu')
    sweep.main()
    plan = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert not root.exists()
    assert len({tuple(sorted(row['flags'].items())) for row in plan}) == len(plan) == 288
    for key in ('BASICMODEL_MLX_KEEP_CACHES', 'BASICMODEL_MPS_KEEP_CACHE',
                'BASICMODEL_MLX_WIRED_LIMIT_MIB', 'MLX_MAX_FUSE_DISTANCE'):
        monkeypatch.setenv(key, '8')
        assert key not in sweep.environment(plan[0]['flags'])
    monkeypatch.setattr(sys, 'argv', sys.argv[:-1])
    with pytest.raises(SystemExit) as error:
        sweep.main()
    assert error.value.code == 2 and not root.exists()


def test_summary_rejects_failed_cold_or_incomplete():
    row = dict(bricks=9, words_s=201., graphs=0, mlx_rebuilds=0, program_rebuilds=0)
    lines = ['REHEARSAL {}', 'STEADY ' + json.dumps(row)]
    assert sweep.receipt(lines, 0)['above_target']
    assert not sweep.receipt(lines, 1)['valid']
    for bad in ([], ['STEADY {'], lines * 2,
                ['STEADY ' + json.dumps(dict(row, mlx_rebuilds=1))],
                ['STEADY ' + json.dumps(dict(row, bricks=8))]):
        assert not sweep.receipt(bad, 0)['valid']
