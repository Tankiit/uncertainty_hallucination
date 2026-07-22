"""
toy_near_miss_discrimination_demo.py

Third AAAI toy demo. Tests a claim NOT covered by
toy_synthetic_mechanism_demo.py (which only tests r(W, density)).

THE PRECISE CLAIM, STATED CORRECTLY (see chat -- the logical gap in the
draft abstract): Claim C guarantees the SCALAR width W(m) is not a
function of the SCALAR BetP(m). It says nothing about whether W, or the
mass vector m, can identify WHICH alternative a model risks confusing.
That's a separate claim, about the FULL MASS VECTOR's focal-set
targeting -- NOT about scalar W, which cannot in principle carry
"which alternative" information (two situations with identical W but
mass on different focal sets are indistinguishable to the scalar).
This demo tests the mass-vector claim on its own terms.

OPERATIONALIZATION:
  - K_confusion ground-truth confusion groups; each = several
    "candidate answers" mutually confusable BY DEFINITION, independent
    of representation-space position (same decoupling as the density
    demo).
  - For each item i: near_miss(i) = another item, SAME confusion group.
    unrelated(i) = another item, DIFFERENT confusion group.
  - THE TEST: does m_confusion(i) assign more mass to the focal set
    containing near_miss(i) than to the one containing unrelated(i)?
    Does m_geometric(i) do the same, or fail to, since its focal sets
    are driven by spatial proximity, not true confusability?

HONESTY NOTE: for the confusion construction, "mass concentrates on the
true confusion group" is close to true BY DESIGN (Dirichlet-peaked on
the ground-truth label) -- that's a construction check, not a finding.
The real, could-go-either-way question is the GEOMETRIC arm: does
spatial proximity happen to partially track true confusability too
(e.g. if confusable items tend to sit closer for unrelated reasons), or
does it fail as expected? Report both numbers; don't assume geometric
fails.

ASSUMPTIONS -- confirm before trusting output:
  A1. Confusion-group size distribution not yet tuned to resemble any
      real dataset's actual confusability structure -- purely
      illustrative until calibrated against something real.
  A2. Items with no same-group partner are dropped and counted, not
      silently padded.
  A3. Post-filter re-indexing (dropping invalid items) does not
      currently re-check whether a DROPPED item was itself someone
      else's near_miss/unrelated target -- flagged, not yet handled.
"""

import numpy as np
from scipy import stats
from sklearn.cluster import KMeans


def make_universe(n=500, k_confusion_groups=20, dim=2, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.normal(loc=0.0, scale=0.3, size=(n * 4 // 5, dim))
    sparse = rng.normal(loc=6.0, scale=3.0, size=(n - n * 4 // 5, dim))
    X = np.vstack([dense, sparse])
    n = X.shape[0]
    confusion_group = rng.integers(0, k_confusion_groups, size=n)
    return X, confusion_group


def pick_near_miss_and_unrelated(confusion_group, seed=0):
    rng = np.random.default_rng(seed + 2000)
    n = len(confusion_group)
    near_miss_idx = np.full(n, -1)
    unrelated_idx = np.full(n, -1)

    by_group = {}
    for idx, g in enumerate(confusion_group):
        by_group.setdefault(g, []).append(idx)

    all_idx = np.arange(n)
    for i in range(n):
        g = confusion_group[i]
        same_group = [j for j in by_group[g] if j != i]
        if not same_group:
            continue
        near_miss_idx[i] = rng.choice(same_group)
        diff_group_pool = all_idx[confusion_group != g]
        unrelated_idx[i] = rng.choice(diff_group_pool)

    valid = near_miss_idx != -1
    n_dropped = (~valid).sum()
    if n_dropped:
        print(f"[warning] {n_dropped} items had no same-group partner, dropped.")

    return near_miss_idx, unrelated_idx, valid


def geometric_mass(X, k_clusters, tau, seed=0):
    km = KMeans(n_clusters=k_clusters, random_state=seed, n_init=10).fit(X)
    d = np.linalg.norm(X[:, None, :] - km.cluster_centers_[None, :, :], axis=-1)
    logits = -d / tau
    mass = np.exp(logits - logits.max(axis=1, keepdims=True))
    mass /= mass.sum(axis=1, keepdims=True)
    return mass, km.labels_


def confusion_mass(confusion_group, k_confusion_groups, seed=0):
    rng = np.random.default_rng(seed + 1000)
    n = len(confusion_group)
    alpha = np.full(k_confusion_groups, 0.5)
    mass = rng.dirichlet(alpha, size=n)
    mass[np.arange(n), confusion_group] *= 3.0
    mass /= mass.sum(axis=1, keepdims=True)
    return mass


def mass_on_partner(mass, partner_idx, item_hard_labels):
    """mass[i, hard_label_of(partner_idx[i])] -- mass item i's own
    vector assigns to the focal set partner_idx[i] itself landed in."""
    partner_labels = item_hard_labels[partner_idx]
    return mass[np.arange(len(mass)), partner_labels]


def run_discrimination_test(n=500, k_confusion_groups=20, k_geometric=20,
                             tau=1.0, seed=0):
    X, confusion_group = make_universe(n=n, k_confusion_groups=k_confusion_groups, seed=seed)
    near_miss_idx, unrelated_idx, valid = pick_near_miss_and_unrelated(confusion_group, seed=seed)

    X, confusion_group = X[valid], confusion_group[valid]
    near_miss_idx, unrelated_idx = near_miss_idx[valid], unrelated_idx[valid]
    # TODO (A3): re-indexing after filtering doesn't yet re-check whether a
    # DROPPED item was itself referenced as someone else's partner.

    m_geo, geo_hard_labels = geometric_mass(X, k_geometric, tau, seed=seed)
    m_conf = confusion_mass(confusion_group, k_confusion_groups, seed=seed)

    geo_mass_near = mass_on_partner(m_geo, near_miss_idx, geo_hard_labels)
    geo_mass_unrel = mass_on_partner(m_geo, unrelated_idx, geo_hard_labels)

    conf_mass_near = mass_on_partner(m_conf, near_miss_idx, confusion_group)
    conf_mass_unrel = mass_on_partner(m_conf, unrelated_idx, confusion_group)

    print("=== Confusion construction (expected: near > unrelated, close to by-design) ===")
    print(f"mean mass on near-miss partner's focal set:  {conf_mass_near.mean():.4f}")
    print(f"mean mass on unrelated partner's focal set:  {conf_mass_unrel.mean():.4f}")
    t_conf, p_conf = stats.ttest_rel(conf_mass_near, conf_mass_unrel)
    print(f"paired t-test (near > unrelated): t={t_conf:.2f}, p={p_conf:.2e}")

    print("\n=== Geometric construction (the real, could-go-either-way question) ===")
    print(f"mean mass on near-miss partner's focal set:  {geo_mass_near.mean():.4f}")
    print(f"mean mass on unrelated partner's focal set:  {geo_mass_unrel.mean():.4f}")
    t_geo, p_geo = stats.ttest_rel(geo_mass_near, geo_mass_unrel)
    print(f"paired t-test (near > unrelated): t={t_geo:.2f}, p={p_geo:.2e}")

    return dict(conf_mass_near=conf_mass_near, conf_mass_unrel=conf_mass_unrel,
                geo_mass_near=geo_mass_near, geo_mass_unrel=geo_mass_unrel)


if __name__ == "__main__":
    run_discrimination_test()
