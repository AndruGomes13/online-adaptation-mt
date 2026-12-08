"""Bootstrap intervals over episodes and over training seeds."""

from oamt.stats import Records, bootstrap_interval


def _share(records: Records) -> dict[str, float]:
    return {"fell": sum(r["fell"] for r in records) / len(records)}  # ty: ignore[no-matching-overload]


def test_one_seed_gives_the_binomial_interval() -> None:
    episodes: Records = [{"fell": i < 30} for i in range(100)]
    lo, hi = bootstrap_interval(_share, [episodes])["fell"]
    # normal approximation: 0.3 +- 1.96 * sqrt(0.3 * 0.7 / 100) = [0.21, 0.39]
    assert 0.18 < lo < 0.24 and 0.36 < hi < 0.42


def test_seeds_that_disagree_widen_the_interval() -> None:
    a: Records = [{"fell": False}] * 50
    b: Records = [{"fell": True}] * 50
    assert bootstrap_interval(_share, [a + b])["fell"][1] < 0.7  # as if one seed
    assert bootstrap_interval(_share, [a, b])["fell"] == (0.0, 1.0)  # either seed alone
