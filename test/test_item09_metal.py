import xml.etree.ElementTree as ET


def test_property_benchmark_overrides_one_flag_only():
    from bench_tree_pump import property_config
    for original in ('', '<propertySpace>true</propertySpace>', '<propertySpace>false</propertySpace>'):
        xml = f'<model><architecture>{original}<fourCortices>true</fourCortices></architecture></model>'
        assert property_config(xml, None) == xml
        for enabled in (True, False):
            arch = ET.fromstring(property_config(xml, enabled)).find('architecture')
            assert [node.text for node in arch.findall('propertySpace')] == [str(enabled).lower()]
            assert arch.findtext('fourCortices') == 'true'


def test_disabled_benchmark_uses_same_device_cut(monkeypatch):
    from types import SimpleNamespace
    import torch
    import Meronomy
    from Spaces import PropertySpace
    from test_item10_sentence_bricks import _install_space_cut

    def arm(space):
        model = SimpleNamespace(wholeSpace=space, inputSpace=SimpleNamespace(_unit_span_fn=None),
                                _install_unit_span_fn=None)
        _install_space_cut(monkeypatch, model)
        model._install_unit_span_fn()
        return model.inputSpace._unit_span_fn

    enabled = SimpleNamespace(delimiter_values=None)
    original = arm(enabled)
    disabled = arm(None)
    assert original(b'a b.') == disabled(b'a b.')
    raw = torch.tensor([[97, 32, 98, 46, 0], [32, 99, 32, 32, 100]])
    expected = PropertySpace._device_unit_tiling(enabled, raw, padded=True)
    torch.testing.assert_close(Meronomy.percept_span_table(raw), expected, rtol=0, atol=0)


def test_hardware_cases_share_the_run_trial(tmp_path):
    import secrets
    from item10_graduation import cases
    from learning_factorial import cells

    trial = str(secrets.randbits(32))
    jobs = {name: command for name, _, command in cases(tmp_path, trial)}
    assert {'hubs', 'placement', 'factorial', 'baseline', 'candidate'} <= jobs.keys()
    for command in jobs.values():
        for flag in ('--seed', '--trial'):
            if flag in command:
                assert command[command.index(flag) + 1] == trial
    assert {key for key, _ in cells()} == {'1100', '1101', '1110', '1111'}


def test_single_pump_stage_matrix():
    from verify_opt_in_stages import commands
    import secrets
    trial = secrets.randbits(32)
    jobs = dict(commands(trial, [4], 2, False))
    stages = {name: argv for name, argv in jobs.items() if argv[0] == 'test/bench_tree_pump.py'}
    assert set(stages) == {f'{name}-b4' for name in ('base', 'placement', 'sensory', 'combined')}
    for name, argv in stages.items():
        assert argv[argv.index('--seed') + 1] == str(trial)
        assert '--sigma-pi-cost-critic' in argv
        assert not {'--project-on-demand', '--issue-mode'}.intersection(argv)
        assert ('--sensory-field' in argv) == (name in ('sensory-b4', 'combined-b4'))
        assert ('--activation-placement' in argv) == (name in ('placement-b4', 'combined-b4'))


def test_tree_flags_are_read_before_recording_and_refresh_between_bricks(monkeypatch):
    from types import SimpleNamespace as NS
    import torch
    import MLXTraining
    import ModelAttention
    from Language import OperatorControl

    packet = NS(eager=False, mlx_page=None)
    monkeypatch.setattr(ModelAttention, 'prepare_symbol_bank', lambda owner, device: None)
    reads = []

    class Language:
        TREE_OPERATORS = ('act',)
        rule_names = ('act',)
        tree_available = torch.tensor([False])
        parts_of_speech = NS(prepare_values=lambda: None)
        enabled_tree_operators = OperatorControl.enabled_tree_operators

        def sync_enabled_tree_ops(self):
            # MPS tolist() needs a real device copy, never a Page placeholder.
            assert packet.mlx_page is None
            OperatorControl.sync_enabled_tree_ops(self)
            reads.append(self._enabled_tree_ops)

    language = Language()
    def batch(**kwargs):
        assert packet.mlx_page is not None
        packet.mlx_page.materialized = True
        return language.enabled_tree_operators()

    rates = torch.zeros(1)
    model = NS(environment=NS(packet=packet), no_backprop=True, _packed_replay=True,
               attention=NS(network=NS(sigma_pi_critic=True), control=language), _mlx_runtime=NS(backend='mlx-brick'),
               omission=NS(rates=rates, _next_draw=()),
               _concept_owner=lambda: None, present=lambda: None, _run_batch_once=batch)
    call = dict(batch_override=(rates,))
    assert not MLXTraining.run(model, call)
    assert not MLXTraining.run(model, call)
    language.tree_available.fill_(True)
    assert MLXTraining.run(model, call) == {'act'}
    assert reads == [set(), {'act'}]


def test_pi_journal_separates_sample_changes_from_sum_rounding():
    import torch
    from check_ring_parity import parameter_errors

    key = 'precommit.pi.2.y'
    samples = key + '_steps'
    left = torch.tensor([[1., 2.], [1., 2.], [1., 2.]])
    right = left.clone()
    right[1, 0] += .25
    right[2, 0] -= .25
    ref = {samples: left, key: left.sum(0)}
    actual = {samples: right, key: right.sum(0) + torch.tensor([0., .125])}
    error = parameter_errors(ref, actual, [samples, key])
    assert error[samples]['first_change'] == [1, 0]
    assert error[key]['peak_index'] == [1]
    assert error[key]['sum_of_sample_deltas'] == 0.
    assert error[key]['accumulation_delta'] == .125


def test_invalid_pi_and_contender_audits_fail_before_starting_workers(tmp_path, monkeypatch, capsys):
    import sys
    import pytest
    from check_ring_parity import main

    for options, diagnostic in [
        (['--audit-pi-order', '2'], 'requires --audit-sigma-steps'),
        (['--audit-contenders', '12', '15'], 'and --audit-coverage'),
        (['--audit-coverage', '--audit-contenders', '1', '1'], 'distinct nonnegative'),
        (['--audit-coverage', '--audit-contenders', '-1', '0'], 'distinct nonnegative'),
    ]:
        out = tmp_path / 'audit'
        monkeypatch.setattr(sys, 'argv', ['check_ring_parity', '--out', str(out), *options])
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2 and diagnostic in capsys.readouterr().err
        assert not out.exists()
