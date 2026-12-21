"""Item 1.4: the round reads the state of the parse, the whole STM tree
(plan §9.6, 1: "just pass the whole stack"). The tree is read once a
round in the shared encoding (``LookNetwork.SharedEncoding.stm``); ``look``
reads that readout through its own weight, which starts at zero."""
import pytest
import torch

from Memory import STMChunks


def recorded(model, monkeypatch):
    """Each round of the sentences read after this: the STM state the
    round's choice held, the graph Attention was given, and what
    each ``look`` was handed and returned."""
    from SentenceAttends import Attends
    rounds, looks = [], []
    choose, attention, reader = Attends._choose_round, model.attention_network, model.inputSpace.look_network
    forward, look = attention.forward, reader.look

    def chosen(self, state, rounds_, inputs, held_stack, *slots, **kwargs):
        rounds.append(dict(stack=held_stack))
        return choose(self, state, rounds_, inputs, held_stack, *slots, **kwargs)

    def attended(cognitive_state):
        stm = cognitive_state.tree.graph
        out = forward(cognitive_state)
        rounds[-1].update(stm=stm, encoded=out.encoded, again=model.shared_encoding.stm(stm, out.encoded.stm))
        return out

    def looked(encoded, rows=None):
        request = look(encoded, rows)
        looks.append(dict(encoded=encoded, rows=rows, request=request.detach().clone(),
                          amp=torch.is_autocast_enabled(request.device.type),
                          dtype=torch.get_autocast_dtype(request.device.type)))
        return request

    monkeypatch.setattr(Attends, '_choose_round', chosen)
    monkeypatch.setattr(attention, 'forward', attended)
    monkeypatch.setattr(reader, 'look', looked)
    return rounds, looks


def built_stack(values, orders):
    """A stack of one stream built by shifts, the first value deepest. An
    entry's order is its seat's (eaeed6868d): four seats at each order."""
    width = values.shape[-1]
    state = STMChunks.empty(1, 8, width, order_caps=(4, 4))
    for i, (value, order) in enumerate(zip(values, orders)):
        state, _ = STMChunks.deposit(state, value[None], torch.ones(1, dtype=torch.bool),
                                     row=torch.tensor([4 * order + i]), activation=1.)
    return state


def test_b_the_read_is_the_whole_stack():
    """(b) An entry below the top changes the request's units: a stack of
    three that differs from another only in its bottom entry's value, or
    only in the order of the entry under the top, gives different units
    once look's weight of the stack is not zero."""
    from CognitiveState import CognitiveState
    from LookNetwork import LookNetwork
    read = LookNetwork(6, 16, stack=(8, 5), sigma_pi=False)
    values = torch.rand(3, 5)
    base = built_stack(values, (0, 0, 0))
    bottom = built_stack(torch.cat((values[:1] + 1., values[1:])), (0, 0, 0))
    under = built_stack(values, (0, 1, 0))
    state = CognitiveState.from_open(torch.rand(1, 6, 2))
    with torch.no_grad():
        start = read.units(read.encoding(state, base))
        assert torch.equal(read.units(read.encoding(state, bottom)), start)
        read.stm_proj.weight.normal_(0., 1.)
        read.first.bias.fill_(8.)              # off the rectifier's floor
        first = read.units(read.encoding(state, base))
        for name, other in (('bottom value', bottom), ('order under the top', under)):
            change = float((read.units(read.encoding(state, other)) - first).abs().max())
            print(name, 'changes the units by', change)
            assert change > 0
