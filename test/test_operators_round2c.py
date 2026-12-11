"""Unsigned form interpretation."""
from types import SimpleNamespace
import torch


def test_interpret_both_directions_preserve_form_presence_and_both_lanes():
    from Interpret import InterpretLayer
    owner=SimpleNamespace(similarity_codebook=SimpleNamespace(mereology=SimpleNamespace(percept_event_width=2)))
    layer=InterpretLayer(conceptualSpace=owner)
    atoms=torch.tensor([[.8,.4,.6,0.]],requires_grad=True)
    presence=torch.tensor([.5],requires_grad=True)
    evidence=torch.tensor([[.2,.5]])
    event=torch.tensor([[0.,0.,0.,0.,7.,9.]])
    expected=torch.tensor([[.4,.2,.12,.3,7.,9.]])
    torch.testing.assert_close(layer(event,object_atoms=atoms,presence=presence,evidence=evidence),expected)
    torch.testing.assert_close(layer.reverse(event,word_atoms=atoms,presence=presence,evidence=evidence),expected)
    owner.similarity_codebook.mereology.percept_event_width=4
    torch.testing.assert_close(layer(event,object_atoms=atoms,presence=presence,evidence=evidence),
                              layer(event,object_atoms=atoms,presence=presence,evidence=evidence.flip(-1)),rtol=0,atol=0)
