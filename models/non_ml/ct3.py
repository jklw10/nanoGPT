import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_rand_score
import models.non_ml.triton_utils as tu

import models.non_ml.cluster_test as dr  # reuses edge functions from earlier test
import models.non_ml.ct2 as dr2  # reuses edge functions from earlier test

# ---------------------------------------------------------------------
# Adversarial Generators
# ---------------------------------------------------------------------
def make_distant_needle(dev="cuda", seed=42):
    """Stress 1: Giant hub (10k pts) + sharp distant needle (30 pts at +6 sigma). K*=2."""
    g = torch.Generator(device=dev).manual_seed(seed)
    x_hub = torch.randn((10000, 32), generator=g, device=dev)
    v = F.normalize(torch.randn(32, generator=g, device=dev), dim=0)
    x_needle = (v * 6.0) + torch.randn((30, 32), generator=g, device=dev) * 0.25
    X = torch.cat([x_hub, x_needle], dim=0)
    y = torch.cat([torch.zeros(10000, device=dev), torch.ones(30, device=dev)]).long()
    return X, y, 2


def make_twin_satellites(dev="cuda", seed=42):
    """Stress 2: Giant hub (8k pts) + 2 small satellite clones at +5s and +8s. K*=3."""
    g = torch.Generator(device=dev).manual_seed(seed)
    x_hub = torch.randn((8000, 32), generator=g, device=dev)
    v = F.normalize(torch.randn(32, generator=g, device=dev), dim=0)
    x_sat1 = (v * 5.0) + torch.randn((40, 32), generator=g, device=dev) * 0.3
    x_sat2 = (v * 8.0) + torch.randn((40, 32), generator=g, device=dev) * 0.3
    X = torch.cat([x_hub, x_sat1, x_sat2], dim=0)
    y = torch.cat([
        torch.zeros(8000, device=dev),
        torch.ones(40, device=dev),
        torch.full((40,), 2, device=dev),
    ]).long()
    return X, y, 3


def make_multiscale_diffuse(dev="cuda", seed=42):
    """Stress 3: Broad diffuse bulk (sigma=8) + 2 tight compact subclusters (sigma=0.4). K*=3."""
    g = torch.Generator(device=dev).manual_seed(seed)
    x_bulk = torch.randn((6000, 32), generator=g, device=dev) * 8.0
    v = F.normalize(torch.randn(32, generator=g, device=dev), dim=0)
    x_sub1 = (v * 3.0) + torch.randn((300, 32), generator=g, device=dev) * 0.4
    x_sub2 = (v * 6.5) + torch.randn((300, 32), generator=g, device=dev) * 0.4
    X = torch.cat([x_bulk, x_sub1, x_sub2], dim=0)
    y = torch.cat([
        torch.zeros(6000, device=dev),
        torch.ones(300, device=dev),
        torch.full((300,), 2, device=dev),
    ]).long()
    return X, y, 3


def make_cauchy_outliers(dev="cuda", seed=42):
    """Stress 4: 8 normal Gaussian clusters + 5% extreme Cauchy heavy-tail noise (up to 500 sigma). K*=8."""
    g = torch.Generator(device=dev).manual_seed(seed)
    centers = torch.randn((8, 32), generator=g, device=dev) * 5.0
    y_core = torch.arange(8000, device=dev) % 8
    X_core = centers[y_core] + torch.randn((8000, 32), generator=g, device=dev)
    # Standard Cauchy = Gaussian / Gaussian (produces extreme tail values in 100..1000 range)
    u1 = torch.randn((400, 32), generator=g, device=dev)
    u2 = torch.randn((400, 32), generator=g, device=dev).clamp(min=1e-3)
    X_cauchy = u1 / u2
    X = torch.cat([X_core, X_cauchy], dim=0)
    y = torch.cat([y_core, torch.full((400,), -1, device=dev)]).long()
    return X, y, 8


def make_anisotropic_pancakes(dev="cuda", seed=42):
    """Adversary 1: Anisotropic Pancakes (Aspect Ratio 100:1). K*=3.
    Three parallel flat hyper-disks stacked along axis 0.
    ATTACKS: Isotropic KDE bandwidth estimation. An isotropic kernel either
    oversmooths across the thin axis (merging them) or severely undersmooths
    along the wide planar dimensions (causing spurious fragment splits).
    """
    g = torch.Generator(device=dev).manual_seed(seed)
    N_each = 2000
    D = 32
    
    # Offsets along the thin 0-th dimension
    offsets = [-3.0, 0.0, 3.0]
    Xs, ys = [], []
    for idx, off in enumerate(offsets):
        # Thin along dim 0 (sigma=0.08), broad along remaining 31 dims (sigma=8.0)
        x = torch.randn((N_each, D), generator=g, device=dev) * 8.0
        x[:, 0] = off + torch.randn(N_each, generator=g, device=dev) * 0.08
        Xs.append(x)
        ys.append(torch.full((N_each,), idx, device=dev))
        
    X = torch.cat(Xs, dim=0)
    y = torch.cat(ys, dim=0).long()
    return X, y, 3


def make_density_bridge(dev="cuda", seed=42):
    """Adversary 2: Dumbbell with a Density Bridge / Saddle. K*=2.
    Two dense spherical clusters (4000 pts each at -4.0 and +4.0) connected
    by a thin uniform 1D 'filament' / bridge (300 pts) stretching between them.
    ATTACKS: Edge valley depth and unimodality test. The connecting bridge points
    artificially elevate the density along the 1D inter-centroid probe ray,
    tricking the valley detector into thinking the distribution is unimodal.
    """
    g = torch.Generator(device=dev).manual_seed(seed)
    D = 32
    v = F.normalize(torch.randn(D, generator=g, device=dev), dim=0)

    # Core blobs at -4v and +4v
    x_left = (-v * 4.0) + torch.randn((4000, D), generator=g, device=dev) * 0.9
    x_right = (v * 4.0) + torch.randn((4000, D), generator=g, device=dev) * 0.9

    # Bridge: linearly interpolated between -4v and +4v with tiny orthogonal noise
    t = torch.rand((300, 1), generator=g, device=dev) * 8.0 - 4.0
    x_bridge = (t * v) + torch.randn((300, D), generator=g, device=dev) * 0.15

    X = torch.cat([x_left, x_right, x_bridge], dim=0)
    # Bridge points can be labeled to their nearest pole for ARI evaluation
    y_bridge = (t[:, 0] >= 0).long()
    y = torch.cat([
        torch.zeros(4000, device=dev),
        torch.ones(4000, device=dev),
        y_bridge,
    ]).long()
    return X, y, 2


def make_pearl_necklace(dev="cuda", seed=42):
    """Adversary 3: Collinear Chain of Beads with Progressive Spacings. K*=5.
    5 Gaussian clusters arranged in a straight 1D line with decaying inter-cluster
    separation: gap steps = [5.0, 3.8, 2.8, 2.0] sigmas.
    ATTACKS: Boundary resolution limits of the valley relative threshold.
    Tests whether the detector splits the easily separable outer beads while
    consistently identifying or failing at the critical borderline valley (2.0 sigma).
    """
    g = torch.Generator(device=dev).manual_seed(seed)
    D = 32
    v = F.normalize(torch.randn(D, generator=g, device=dev), dim=0)
    
    # Cumulative centroid positions along v
    steps = [0.0, 5.0, 8.8, 11.6, 13.6]
    Xs, ys = [], []
    for k, pos in enumerate(steps):
        x = (v * pos) + torch.randn((1500, D), generator=g, device=dev) * 0.8
        Xs.append(x)
        ys.append(torch.full((1500,), k, device=dev))

    X = torch.cat(Xs, dim=0)
    y = torch.cat(ys, dim=0).long()
    return X, y, 5


def make_concentric_hypershell(dev="cuda", seed=42):
    """Adversary 4: Dense Core inside a Hollow Hyperspherical Shell. K*=2.
    Core: 3000 pts Gaussian (sigma=0.6).
    Shell: 5000 pts distributed on a hollow hypersphere surface (R=4.0, thickness=0.3).
    ATTACKS: Centroid-based divisive probing and Lloyd refinement.
    The center of mass of the outer shell is the origin (which coincides with the core!).
    Any linear probe passing through the center cuts through the shell twice and the core once,
    creating symmetric false peaks and misleading line integrals.
    """
    g = torch.Generator(device=dev).manual_seed(seed)
    D = 32
    # Dense central core
    x_core = torch.randn((3000, D), generator=g, device=dev) * 0.6
    
    # Hollow shell: normalized directions * radius + noise
    dirs = F.normalize(torch.randn((5000, D), generator=g, device=dev), dim=1)
    radii = 4.0 + torch.randn((5000, 1), generator=g, device=dev) * 0.3
    x_shell = dirs * radii

    X = torch.cat([x_core, x_shell], dim=0)
    y = torch.cat([torch.zeros(3000, device=dev), torch.ones(5000, device=dev)]).long()
    return X, y, 2


def make_orthogonal_satellites(dev="cuda", seed=42):
    """Adversary 5: Central Hub + 8 Orthogonal Satellites. K*=9.
    1 massive central hub (6000 pts) with 8 small satellites (80 pts each),
    each satellite placed at +6.0 along one of 8 mutually orthogonal coordinate axes.
    ATTACKS: 1D probe direction finding (SVD / PCA / randomized projections).
    In isotropic high-D space, 8 orthogonal satellites have vanishingly small individual
    variance contributions, masking them from leading principal components.
    """
    g = torch.Generator(device=dev).manual_seed(seed)
    D = 32
    x_hub = torch.randn((6000, D), generator=g, device=dev) * 1.0
    
    sat_Xs, sat_ys = [x_hub], [torch.zeros(6000, device=dev)]
    for i in range(8):
        # Satellite centered at +6 along dimension i
        x_sat = torch.randn((80, D), generator=g, device=dev) * 0.3
        x_sat[:, i] += 6.0
        sat_Xs.append(x_sat)
        sat_ys.append(torch.full((80,), i + 1, device=dev))

    X = torch.cat(sat_Xs, dim=0)
    y = torch.cat(sat_ys, dim=0).long()
    return X, y, 9


def make_extreme_asymmetry_chasm(dev="cuda", seed=42):
    """Adversary 6: Extreme Mass Asymmetry across a Narrow Chasm. K*=2.
    Cluster A has 10,000 points (sigma=1.0).
    Cluster B has only 15 points (sigma=0.15) at +2.8 sigma distance.
    ATTACKS: KDE spillover and Lloyd re-centering.
    Because cluster A outnumbers B by ~667:1, the tail density of cluster A spills
    into cluster B's position. In edge valley evaluation, the small cluster's peak
    can be completely swallowed into a monotonic descent of the giant cluster's tail.
    """
    g = torch.Generator(device=dev).manual_seed(seed)
    D = 32
    v = F.normalize(torch.randn(D, generator=g, device=dev), dim=0)

    x_giant = torch.randn((10000, D), generator=g, device=dev)
    x_tiny = (v * 2.8) + torch.randn((15, D), generator=g, device=dev) * 0.15

    X = torch.cat([x_giant, x_tiny], dim=0)
    y = torch.cat([torch.zeros(10000, device=dev), torch.ones(15, device=dev)]).long()
    return X, y, 2

# ---------------------------------------------------------------------
# Test Harness
# ---------------------------------------------------------------------
@torch.no_grad()
def run_stress_test(X, y, k_true, metric="euclidean", robust_cap_q=None):
    X_w, x_sq, is_B, _, _ = tu.prepare_workspace(X, sub_n=16384, metric=metric, deterministic=True)
    C_sp, _ = tu.divisive_kde_loop(
        X_w, x_sq, is_B, k_limit=max(16, k_true * 4), metric=metric,
        bw_scale=0.85, min_child_w=12.0, valley_rel_thresh=0.08, agree_thresh=0.30,
        num_probes=2, probe_mode="deterministic", robust_cap_q=robust_cap_q,
    )
    C_mg = tu.merge_unimodal_pairs(
        X_w, x_sq, is_B, C_sp, bw_scale=0.85, min_valley_w=6.0,
        valley_rel_thresh=0.08, agree_thresh=0.30, metric=metric, min_keep_w=3.0,
        robust_cap_q=robust_cap_q,
    )
    _, _, _, a_end, _ = tu.lloyd_refine(X_w, x_sq, C_mg, steps=5, metric=metric, return_assign=True, robust_cap_q=robust_cap_q)
    
    # Evaluate core accuracy (excluding outlier label -1 if present)
    core_mask = (y >= 0).cpu().numpy()
    ari = adjusted_rand_score(y.cpu().numpy()[core_mask], a_end.cpu().numpy()[core_mask])
    return C_sp.shape[0], C_mg.shape[0], ari


def main():
    
    stress_cases = [
        ("Stress 1: Distant Needle (K*=2)", make_distant_needle, None),
        ("Stress 2: Twin Satellites (K*=3)", make_twin_satellites, None),
        ("Stress 3: Multi-Scale Diffuse (K*=3)", make_multiscale_diffuse, None),
        ("Stress 4: Cauchy Tail Noise (K*=8, cap=None)", make_cauchy_outliers, None),
        ("Stress 4b: Cauchy Tail Noise (K*=8, cap=0.95)", make_cauchy_outliers, 0.95),
        
        # New Adversarial Challenges
        ("Adversary 1: Anisotropic Pancakes (K*=3)", make_anisotropic_pancakes, None),
        ("Adversary 2: Density Bridge (K*=2)", make_density_bridge, None),
        ("Adversary 3: Pearl Necklace Decay (K*=5)", make_pearl_necklace, None),
        ("Adversary 4: Concentric Hypershell (K*=2)", make_concentric_hypershell, None),
        ("Adversary 5: Orthogonal Satellites (K*=9)", make_orthogonal_satellites, None),
        ("Adversary 6: Asymmetric Chasm (K*=2)", make_extreme_asymmetry_chasm, None),
    ]

    orig_edge = tu._eval_edge_valleys_cent
    edge_variants = {
        "0_current": orig_edge,
        "1_OLD_clamp3p5": dr.eval_edge_OLD_3p5sigma,
        "6_SOFTSIGN_3p5":   dr2.make_edge_variant("6_SOFTSIGN_3p5"),
        "7_SOFTSIGN_NC":  dr2.eval_edge_softsign_noclamp,
    }

    try:
        for tname, gen_fn, cap in stress_cases:
            print(f"\n=== {tname} ===")
            print(f"{'Variant':<20} | {'K_split -> K_end':>16} | {'Core ARI':>9}")
            print("-" * 52)
            for vname, efn in edge_variants.items():
                tu._eval_edge_valleys_cent = efn
                ks_list, ke_list, ari_list = [], [], []
                for s in (42, 43, 44):
                    X, y, k_exp = gen_fn(dev="cuda", seed=s)
                    ks, ke, ari = run_stress_test(X, y, k_exp, robust_cap_q=cap)
                    ks_list.append(ks)
                    ke_list.append(ke)
                    ari_list.append(ari)
                print(f"{vname:<20} | {np.mean(ks_list):5.1f} -> {np.mean(ke_list):<5.1f}     | {np.mean(ari_list):8.4f}")
    finally:
        tu._eval_edge_valleys_cent = orig_edge


if __name__ == "__main__":
    main()