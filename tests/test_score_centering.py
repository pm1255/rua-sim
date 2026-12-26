import pytest


torch = pytest.importorskip("torch")

from rua_sim.score_centering import score_centering_loss, token_mean_loss


def test_score_centering_zero_drift_has_finite_loss():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 11, dtype=torch.float32)
    train_logp = logits.log_softmax(-1)
    sampled = torch.tensor([[1, 4, 7], [2, 5, 8]], dtype=torch.long)
    topk_ids = torch.topk(train_logp, k=4, dim=-1).indices
    samp_logp = train_logp.gather(-1, topk_ids)
    samp_token_logp = train_logp.gather(-1, sampled[..., None])[..., 0]
    advantage = torch.tensor([1.0, -0.5])[:, None]
    loss = score_centering_loss(
        train_logp,
        samp_logp,
        topk_ids,
        sampled,
        samp_token_logp,
        advantage,
    )
    assert loss.shape == sampled.shape
    assert torch.isfinite(loss).all()
    assert torch.isfinite(token_mean_loss(loss, torch.ones_like(loss))).item()

