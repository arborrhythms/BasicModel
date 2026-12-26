import torch


def test_expected_option_conditions_on_individual_links():
    from types import SimpleNamespace
    from compare_option_credit import expected_cost
    links = SimpleNamespace(_scorer=True, link_pending=torch.tensor([[[True, True]], [[False, False]]]),
                            link_episode=torch.zeros((2, 1, 2), dtype=torch.long),
                            link_dispute=torch.tensor([[[.75, 0.]], [[0., 0.]]]),
                            sigma_weight=torch.tensor([[[.25, .75]], [[1., 1.]]]))
    inner = torch.tensor([.375, .25])
    result = expected_cost(inner, torch.tensor([.125, .5]), .125, links)
    assert torch.equal(result, torch.tensor([0., .25]))
