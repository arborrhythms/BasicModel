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
    assert {key for key, _ in cells()} == {f'1{i:03b}' for i in range(8)}
