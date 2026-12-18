"""Regressions for the rejected shared-chunk source's review findings."""
import json

import pytest
import torch


@pytest.mark.slow
def test_recorded_two_stream_readings(tmp_path, monkeypatch, eager_reading):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    import util
    from Models import BasicModel
    from test_math_chain_decomposition import test_forced_native_decomposition_through_training_driver
    root = Path(__file__).resolve().parent
    fixture = root/'fixtures/2026-10-25-stm-repair'
    # Reuse the original zero-arm length-1 seed and immutable parameter
    # snapshot. The adapter retains every surviving parameter/column.
    monkeypatch.setenv('IDENTITY_GATE_DIR', str(fixture))
    monkeypatch.setenv('LAYOUT_GATE_DIR', str(tmp_path/'initialization/rng'))
    monkeypatch.setenv('BIND_GAIN_ARM', 'zero')
    monkeypatch.setattr(util.XMLConfig, '_parse_xml', staticmethod(util.XMLConfig._parse_xml))
    monkeypatch.setattr(BasicModel, '_create_per_stage', BasicModel._create_per_stage)
    spec = importlib.util.spec_from_file_location('recorded_chunk_initialization', fixture/'recorded_initialization.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.pytest_runtest_setup(SimpleNamespace(nodeid=
        'test/test_math_chain_decomposition.py::test_forced_native_decomposition_through_training_driver[1]'))
    # The inherited proof still asserts its original existence criteria.
    test_forced_native_decomposition_through_training_driver(tmp_path, 1, eager_reading)
    progress = json.loads((tmp_path/'decomposition-1/progress.json').read_text())
    certificate_path = tmp_path/'decomposition-1/certificate.json'
    certificate = json.loads(certificate_path.read_text())
    certificate['source_readings'] = progress['source_readings']
    certificate_path.write_text(json.dumps(certificate, indent=2)+'\n')
    for stream in (0,1):
        for sentence in (0,1,2):
            refs = progress['source_readings'][str((stream,sentence))]
            assert refs != [None, None, None], (stream,sentence,refs)
        refs = progress['source_readings'][str((stream,0))]
        assert (all(ref is not None for ref in refs)
                and refs[0][0]=='ltm' and refs[1][0]=='sym'), (stream,0,refs)


def test_word_read_uses_current_time_without_changing_chunks(tmp_path):
    from Layers import SymbolExpectation
    from Memory import LTM0
    from RowTime import encoder
    from Memory import STMChunks as chunks
    from architecture import WHERE_WIRES, WHEN_WIRES
    # Four wires of what, the percept band, and four of content past it;
    # the .when is the band's last WHEN_WIRES wires, [when, percept).
    percept = 4 + WHERE_WIRES + WHEN_WIRES
    when = percept - WHEN_WIRES
    width = percept + 4
    predictor = SymbolExpectation(n_symbols=4, max_depth=8, n_dim=width,
                                  concept_dim=width, batch=1)
    store = LTM0(width, capacity=8, percept_width=percept)
    predictor._ltm_store = store
    predictor.set_symbol_bank(torch.eye(width)[:4])
    state = chunks.empty(1, 8, width)
    value = torch.arange(1, width+1).float().div(width)
    value[when:percept] = encoder().encode(2)
    state, _ = chunks.deposit(state, value[None], torch.tensor([True]))
    before = tuple(v.clone() for v in state)
    roles = torch.cat((state[chunks.BUFFER][0,:1], torch.zeros(2,width)))
    present = [2]
    store._model_present = lambda: present[0]
    row = store.append_idea(value, trust=1., referent=('sym', 1))
    predictor.include_occurrence(0, store.occurrence_of(row))
    contexts = []
    # The context as the predictor reads it, before either predictor mode
    # maps it (a Sigma/Pi stack reads it as two lanes).
    reader = predictor._inter_predictor
    run_context = reader._run_context
    def recorded(ctx_in):
        contexts.append(ctx_in[:, 0].detach().clone())
        return run_context(ctx_in)
    reader._run_context = recorded
    try:
        for tick in (7, 19):
            present[0] = tick
            names = int(store.names_issued)
            from WordExpectation import word_distribution
            keys = torch.eye(width)[:4][None]
            word_distribution(predictor, keys[:, :1], keys, torch.ones(1, 4, dtype=torch.bool), torch.tensor([[0]]))
            assert int(store.names_issued) == names
    finally:
        del reader._run_context
    assert len(contexts)==2 and contexts[0].shape==(1,4*width)
    # The context and the field are the whole intensions at either tick:
    # no age is made of the time they hold, and no time is given beside
    # them.
    torch.testing.assert_close(contexts[0],contexts[1],rtol=0,atol=0)
    torch.testing.assert_close(contexts[0][0,width+when:width+percept],encoder().encode(2).float(),rtol=0,atol=0)
    assert all(torch.equal(old,new) for old,new in zip(before,state))
    # The forecast consumes no tick, and a later write stores the idea it
    # is given: the time the idea holds, not the tick of the write.
    from Meaning import ConceptualMeaning
    source = store.append_meaning(ConceptualMeaning.from_description(value))
    torch.testing.assert_close(store.slots[source],value,rtol=0,atol=0)
    present[0] = 31
    observed = store.append_meaning(ConceptualMeaning.from_description(value*.5))
    torch.testing.assert_close(store.slots[observed],value*.5,rtol=0,atol=0)
    assert int(store.names_issued) == 3
    (tmp_path/'certificate.json').write_text(json.dumps(dict(ticks=[7,19],
        contexts=[v.tolist() for v in contexts],
        chunks_unchanged=True,
        stored_times={name:store.time[row].tolist() for name,row in
                       (('source',source),('observation',observed))}),indent=2)+'\n')
