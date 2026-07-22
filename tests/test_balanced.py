import numpy as np
import pytest
import torch
from torch import nn

from src.models.attribution import explain_views
from src.models.balanced import BalancedFusion, balance, measures
from src.models.fusion import combine
from src.models.views import view_logits


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(nn.Identity(), nn.Identity())
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, 768, 1, stride=70)

    def forward_features(self, x):
        patches = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        return self.blocks(torch.cat([patches.mean(1, keepdim=True), patches], 1))


def test_combined_score_and_maps_use_all_three_backbones():
    nets = [
        nn.Sequential(nn.Conv2d(3, 7, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        for _ in range(2)
    ]
    model = BalancedFusion(nets, Encoder()).eval()
    model.tta = True
    model.scales.copy_(torch.tensor([0.2, 0.3, 0.5]))
    model.offsets.copy_(torch.arange(7) * 0.1)
    x = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        first, second, third = model.components(x).unbind(1)
        expected = first * 0.2 + second * 0.3 + third * 0.5 + model.offsets
        torch.testing.assert_close(expected, model(x))
        views = view_logits(model, x)
    scores, maps = explain_views(model, x, all_classes=True)
    torch.testing.assert_close(scores, views)
    assert maps.shape == (7, 16, 16)
    assert torch.isfinite(maps).all()


def test_balance_checks_all_classes():
    y = np.repeat(np.arange(7), 10)
    scores = np.stack([np.eye(7)[y]] * 3, axis=1)
    scores[0, :2, 1] = 1.5
    scores[20, :2, 3] = 1.5
    result = combine(scores, balance(scores, y))
    acc, recall, f1 = measures(y, result)
    assert acc == f1 == recall.min() == 1
    with pytest.raises(ValueError, match="every class"):
        balance(scores[:-10], y[:-10])


def test_saved_fusion_loads_without_network(tmp_path, monkeypatch):
    from src.models import runtime
    import sys
    from types import SimpleNamespace
    from src.labels import CLASS_NAMES

    def make_net(*args):
        return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 7))

    def make_encoder(name, *, pretrained, num_classes, img_size):
        assert not pretrained
        return Encoder()

    monkeypatch.setitem(sys.modules, "timm", SimpleNamespace(create_model=make_encoder))
    monkeypatch.setattr(runtime, "build_model", make_net)
    model = BalancedFusion([make_net(), make_net()], Encoder()).eval()
    model.offsets.copy_(torch.arange(7) * 0.25)
    path = tmp_path / "balanced.pth"
    torch.save(
        dict(
            architecture=model.architecture,
            class_names=CLASS_NAMES,
            tta=True,
            members=[
                {"architecture": name} for name in ("resnet50", "resnet18", "DINOv2")
            ],
            model_state_dict=model.state_dict(),
        ),
        path,
    )
    loaded = runtime.load_checkpoint(path, "cpu")
    x = torch.randn(2, 3, 16, 16)
    torch.testing.assert_close(model(x), loaded(x))


def test_validation_component_order_matches_deployed_views():
    from scripts.balance import validation_components
    from torch.utils.data import DataLoader, TensorDataset

    nets = [
        nn.Sequential(nn.Conv2d(3, 7, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        for _ in range(2)
    ]
    model = BalancedFusion(nets, Encoder()).eval()
    model.tta = True
    model.scales.copy_(torch.tensor([0.1, 0.2, 0.35]))
    model.offsets.copy_(torch.arange(7) * 0.15)
    x = torch.randn(3, 3, 16, 16)
    loader = DataLoader(TensorDataset(x, torch.arange(3)), batch_size=2)
    components = torch.from_numpy(validation_components(model, loader, "cpu"))
    expected = (components * model.scales[None, None, :, None]).sum(2) + model.offsets
    torch.testing.assert_close(view_logits(model, x), expected)
