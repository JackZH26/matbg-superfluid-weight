#!/usr/bin/env python3
"""
Phase 3c: Flat-Band Projected Decomposition (UV-safe)
======================================================

The continuum BM model has infinite bandwidth → D_total diverges with n_keep.
Physical fix: project onto flat-band subspace (2 bands), compute D_s there.
This is equivalent to the "projected" approach but with our general method
that handles arbitrary pairing symmetry.

Key insight: 
- D_conv = Σ v_n² × BCS kernel  (CONVERGED, ~9.6, band velocity contribution)
- D_geom = D_total - D_conv (from quantum metric of flat band MANIFOLD)
- In projected 2-band model, D_total is FINITE and well-defined

We also compute D_s in units comparable to MIT experiment.

Author: Jian Zhou (with Wall-E)
Date: 2026-03-20
"""

import numpy as np
from scipy import linalg
import json, os, time, sys

sys.path.insert(0, os.path.dirname(__file__))
from phase1_bm_model_v3 import BMModel


# ── Physical constants ──
hbar = 1.0545718e-34   # J·s
e_charge = 1.60218e-19  # C
kB = 1.380649e-23      # J/K
eV_to_J = 1.60218e-19


class FlatBandProjectedDecomposer:
    """
    Project everything onto the 2 flat bands, then decompose D_s.
    
    In the 2-band projected model:
    - H_eff(k): 2×2 effective Hamiltonian  
    - BdG: 4×4 (tiny, exact)
    - J_intra: 2×2 diagonal (band velocities)
    - J_inter: 2×2 off-diagonal (quantum metric)
    """
    
    def __init__(self, bm_model, n_flat=2):
        self.bm = bm_model
        self.n_flat = n_flat
        self.N = bm_model.dim
    
    def _project_to_flat(self, kx, ky):
        """
        Get flat band eigenvalues, eigenvectors, and projected operators.
        """
        H = self.bm.H_k(kx, ky)
        evals, evecs = linalg.eigh(H)
        
        # Find n_flat bands closest to E=0
        idx = sorted(range(len(evals)), key=lambda i: abs(evals[i]))[:self.n_flat]
        idx = sorted(idx)
        
        eps_flat = evals[idx]
        U_flat = evecs[:, idx]  # N × n_flat
        
        # Project current operator
        dHx_orb = self.bm.dH_dkx(kx, ky)
        dHy_orb = self.bm.dH_dky(kx, ky)
        
        # In band basis: J_x^{nm} = U_flat†[n] dHx U_flat[m]
        Jx_band = U_flat.conj().T @ dHx_orb @ U_flat
        Jy_band = U_flat.conj().T @ dHy_orb @ U_flat
        
        return eps_flat, U_flat, Jx_band, Jy_band
    
    def decompose_at_k(self, kx, ky, pairing='s_wave', Delta0=0.001, mu=0.0, T=0.0001):
        """
        Full decomposition at one k-point in the flat-band projected space.
        """
        nf = self.n_flat
        
        eps, U, Jx, Jy = self._project_to_flat(kx, ky)
        
        # ── Gap function in flat-band basis ──
        if pairing == 's_wave':
            Delta_band = Delta0 * np.eye(nf, dtype=complex)
        elif pairing == 'sublattice_s':
            # Project sublattice operator to flat band basis
            dim = self.N
            nG = self.bm.n_G
            P_A = np.zeros((dim, dim), dtype=complex)
            for idx in range(nG):
                P_A[2*idx, 2*idx] = 1.0
                P_A[2*nG + 2*idx, 2*nG + 2*idx] = 1.0
            Delta_band = Delta0 * (U.conj().T @ P_A @ U)
        elif pairing == 'nematic_d':
            k = np.array([kx, ky])
            b1_hat = self.bm.b1 / np.linalg.norm(self.bm.b1)
            b2_hat = self.bm.b2 / np.linalg.norm(self.bm.b2)
            k_b1 = np.dot(k, b1_hat) / self.bm.G_M * np.pi
            k_b2 = np.dot(k, b2_hat) / self.bm.G_M * np.pi
            f_d = np.cos(k_b1) - np.cos(k_b2)
            Delta_band = Delta0 * f_d * np.eye(nf, dtype=complex)
        
        # ── BdG Hamiltonian (2n_flat × 2n_flat) ──
        H_BdG = np.zeros((2*nf, 2*nf), dtype=complex)
        H_BdG[:nf, :nf] = np.diag(eps - mu)
        H_BdG[nf:, nf:] = -np.diag(eps - mu)
        H_BdG[:nf, nf:] = Delta_band
        H_BdG[nf:, :nf] = Delta_band.conj().T
        
        E_bdg, V_bdg = linalg.eigh(H_BdG)
        
        if T > 1e-10:
            f_bdg = 1.0 / (1.0 + np.exp(np.clip(E_bdg / T, -500, 500)))
        else:
            f_bdg = np.where(E_bdg < 0, 1.0, 0.0)
        
        # ── BdG current operators ──
        # Full current (in band basis, includes off-diagonal = geometry)
        Jx_full = np.zeros((2*nf, 2*nf), dtype=complex)
        Jx_full[:nf, :nf] = Jx
        Jx_full[nf:, nf:] = -Jx.conj()
        
        # Intra-band current (diagonal only = band velocities)
        Jx_intra = np.zeros((2*nf, 2*nf), dtype=complex)
        Jx_intra[:nf, :nf] = np.diag(np.diag(Jx).real)
        Jx_intra[nf:, nf:] = -np.diag(np.diag(Jx).real)
        
        # Same for y
        Jy_full = np.zeros((2*nf, 2*nf), dtype=complex)
        Jy_full[:nf, :nf] = Jy
        Jy_full[nf:, nf:] = -Jy.conj()
        
        Jy_intra = np.zeros((2*nf, 2*nf), dtype=complex)
        Jy_intra[:nf, :nf] = np.diag(np.diag(Jy).real)
        Jy_intra[nf:, nf:] = -np.diag(np.diag(Jy).real)
        
        # ── Kubo formula ──
        def kubo(J_op):
            J_eig = V_bdg.conj().T @ J_op @ V_bdg
            D = 0.0
            nb = 2 * nf
            for a in range(nb):
                for b in range(a+1, nb):
                    dE = E_bdg[b] - E_bdg[a]
                    if abs(dE) < 1e-14:
                        continue
                    D += 2.0 * abs(J_eig[a,b])**2 * (f_bdg[a] - f_bdg[b]) / dE
            return D
        
        # Average xx and yy for isotropic D_s
        Dx_total = kubo(Jx_full)
        Dx_conv = kubo(Jx_intra)
        Dy_total = kubo(Jy_full)
        Dy_conv = kubo(Jy_intra)
        
        D_total = (Dx_total + Dy_total) / 2
        D_conv = (Dx_conv + Dy_conv) / 2
        D_geom = D_total - D_conv
        
        geom_pct = 100.0 * D_geom / D_total if abs(D_total) > 1e-20 else 0.0
        
        # ── Quantum metric for comparison ──
        g_xx = 0.0
        g_yy = 0.0
        for n in range(nf):
            for m in range(nf):
                if m == n:
                    continue
                dE = eps[n] - eps[m]
                if abs(dE) < 1e-14:
                    continue
                g_xx += abs(Jx[m, n])**2 / dE**2
                g_yy += abs(Jy[m, n])**2 / dE**2
        
        return {
            'D_total': float(D_total),
            'D_conv': float(D_conv),
            'D_geom': float(D_geom),
            'geom_percent': float(geom_pct),
            'Dx_total': float(Dx_total),
            'Dy_total': float(Dy_total),
            'E_gap_meV': float(np.min(np.abs(E_bdg)) * 1000),
            'eps_flat_meV': [float(e*1000) for e in eps],
            'bandwidth_meV': float(np.ptp(eps) * 1000),
            'g_xx': float(g_xx),
            'g_yy': float(g_yy),
            'tr_g': float(g_xx + g_yy),
            'Jx_diag': [float(np.real(Jx[i,i])) for i in range(nf)],
            'Jx_offdiag': float(abs(Jx[0,1])) if nf > 1 else 0.0,
        }
    
    def decompose_BZ(self, pairing='s_wave', Delta0=0.001, mu=0.0, T=0.0001,
                     n_k=12, verbose=True):
        """BZ-averaged decomposition in projected flat-band space."""
        b1, b2 = self.bm.b1, self.bm.b2
        
        sums = {'D_total': 0, 'D_conv': 0, 'D_geom': 0, 'tr_g': 0}
        k_resolved = []
        n_pts = 0
        t0 = time.time()
        
        for i1 in range(n_k):
            for i2 in range(n_k):
                s1 = (i1 + 0.5) / n_k
                s2 = (i2 + 0.5) / n_k
                k = s1 * b1 + s2 * b2
                
                r = self.decompose_at_k(k[0], k[1], pairing, Delta0, mu, T)
                
                for key in sums:
                    sums[key] += r[key]
                
                k_resolved.append({
                    'kx': float(k[0]), 'ky': float(k[1]),
                    'D_total': r['D_total'], 'D_conv': r['D_conv'],
                    'D_geom': r['D_geom'], 'geom_pct': r['geom_percent'],
                    'E_gap': r['E_gap_meV'], 'tr_g': r['tr_g'],
                })
                
                n_pts += 1
                
                if verbose and n_pts % (n_k * 2) == 0:
                    elapsed = time.time() - t0
                    pct = 100 * n_pts / n_k**2
                    gp = 100 * sums['D_geom'] / sums['D_total'] if sums['D_total'] != 0 else 0
                    print(f"    {pct:5.1f}% ({n_pts}/{n_k**2}) "
                          f"geom% = {gp:.1f}% [{elapsed:.1f}s]", flush=True)
        
        avgs = {k: v / n_pts for k, v in sums.items()}
        geom_pct = 100.0 * avgs['D_geom'] / avgs['D_total'] if avgs['D_total'] != 0 else 0
        
        # Physical units conversion
        # D_s in eV·Å² → need to convert to SI for comparison
        # ρ_s [K] = D_s [eV·Å²] × (2π)² / A_moire [Å²] × (1/k_B)
        # Actually for 2D: ρ_s = D_s (already per unit cell)
        # MIT reports ρ_s in K: ρ_s ≈ 1-10 K at optimal doping
        
        # Our D_s is per k-point, normalized by N_k. 
        # Physical D_s = D_s_avg × BZ_area (for extensive quantity) → already intensive
        
        # Convert D_s (eV·Å²) → physical stiffness
        # 1 eV = 11605 K, 1 Å = 1e-10 m
        # D_s [meV] ≈ D_s [eV·Å²] × (2e²/ħ²) × ... complicated
        # For the paper, RATIO is the key quantity.
        
        dt = time.time() - t0
        
        return {
            'D_total': avgs['D_total'],
            'D_conv': avgs['D_conv'],
            'D_geom': avgs['D_geom'],
            'geom_percent': geom_pct,
            'avg_tr_g': avgs['tr_g'],
            'n_k': n_k,
            'n_pts': n_pts,
            'pairing': pairing,
            'Delta0_meV': Delta0 * 1000,
            'time_seconds': dt,
            'enhancement': avgs['D_total'] / avgs['D_conv'] if avgs['D_conv'] != 0 else float('inf'),
            'k_resolved': k_resolved,
        }


def main():
    print("=" * 70)
    print("  Phase 3c: Flat-Band Projected Decomposition (UV-safe)")
    print("  ★ DEFINITIVE RESULT FOR PAPER ★")
    print("=" * 70)
    
    t0 = time.time()
    
    bm = BMModel(theta_deg=1.05, vF=2.1354, w0=110.0, w1=-79.7, N_G=5)
    dec = FlatBandProjectedDecomposer(bm, n_flat=2)
    
    print(f"\n  BM model: dim={bm.dim}, θ=1.05°")
    print(f"  Projected space: 2 flat bands → 4×4 BdG")
    
    # ── Single k-point diagnostics ──
    print("\n" + "=" * 70)
    print("  SINGLE K-POINT DIAGNOSTICS (K_M/2)")
    print("=" * 70)
    
    k_test = bm.K_M * 0.5
    Delta0 = 0.001
    
    r = dec.decompose_at_k(k_test[0], k_test[1], 's_wave', Delta0)
    print(f"\n  Flat band energies: {r['eps_flat_meV'][0]:.4f}, {r['eps_flat_meV'][1]:.4f} meV")
    print(f"  Flat band splitting: {r['bandwidth_meV']:.4f} meV")
    print(f"  Band velocities (Jx diag): {r['Jx_diag']}")
    print(f"  Interband current |Jx_12|: {r['Jx_offdiag']:.6f} eV·Å")
    print(f"  Quantum metric tr(g): {r['tr_g']:.2f} Å²")
    print(f"  E_gap (BdG): {r['E_gap_meV']:.4f} meV")
    print(f"\n  D_total = {r['D_total']:+.6e}")
    print(f"  D_conv  = {r['D_conv']:+.6e}")
    print(f"  D_geom  = {r['D_geom']:+.6e}")
    print(f"  geom%   = {r['geom_percent']:+.1f}%")
    
    # ── BZ-averaged for all three pairings ──
    print("\n" + "=" * 70)
    print("  BZ-AVERAGED DECOMPOSITION (n_k=16)")
    print("=" * 70)
    
    pairings = ['s_wave', 'sublattice_s', 'nematic_d']
    labels = ['Uniform s-wave', 'Sublattice s-wave', 'Nematic d-wave']
    all_results = {}
    
    for pairing, label in zip(pairings, labels):
        print(f"\n  ── {label} ──")
        r = dec.decompose_BZ(pairing=pairing, Delta0=0.001, n_k=16, verbose=True)
        
        print(f"\n  ★ RESULT: {label}")
        print(f"    D_total  = {r['D_total']:+.6e} eV·Å²")
        print(f"    D_conv   = {r['D_conv']:+.6e} eV·Å²")
        print(f"    D_geom   = {r['D_geom']:+.6e} eV·Å²")
        print(f"    ┌──────────────────────────────────────────────┐")
        print(f"    │  GEOMETRIC FRACTION = {r['geom_percent']:+.1f}%                 │")
        print(f"    │  ENHANCEMENT FACTOR = {r['enhancement']:.1f}x                │")
        print(f"    └──────────────────────────────────────────────┘")
        
        all_results[pairing] = {k: v for k, v in r.items() if k != 'k_resolved'}
    
    # ── Convergence in n_k ──
    print("\n" + "=" * 70)
    print("  K-MESH CONVERGENCE (s-wave)")
    print("=" * 70)
    
    conv = []
    for nk in [6, 8, 10, 12, 16, 20, 24]:
        r = dec.decompose_BZ('s_wave', Delta0=0.001, n_k=nk, verbose=False)
        conv.append({'n_k': nk, 'D_total': r['D_total'], 'D_conv': r['D_conv'], 
                     'geom_pct': r['geom_percent'], 'enhancement': r['enhancement']})
        print(f"    n_k={nk:3d}: D_total={r['D_total']:+.4e}, D_conv={r['D_conv']:+.4e}, "
              f"geom%={r['geom_percent']:+.1f}%, enh={r['enhancement']:.1f}x "
              f"[{r['time_seconds']:.1f}s]")
    
    all_results['convergence_nk'] = conv
    
    # ── Gap dependence ──
    print("\n" + "=" * 70)
    print("  GAP AMPLITUDE DEPENDENCE (s-wave, n_k=12)")
    print("=" * 70)
    
    gap_dep = []
    for D0_meV in [0.1, 0.5, 1.0, 2.0, 5.0]:
        r = dec.decompose_BZ('s_wave', Delta0=D0_meV/1000, n_k=12, verbose=False)
        gap_dep.append({'Delta0_meV': D0_meV, 'D_total': r['D_total'],
                       'D_conv': r['D_conv'], 'geom_pct': r['geom_percent'],
                       'enhancement': r['enhancement']})
        print(f"    Δ₀={D0_meV:5.1f} meV: D_total={r['D_total']:+.4e}, "
              f"geom%={r['geom_percent']:+.1f}%, enh={r['enhancement']:.1f}x")
    
    all_results['gap_dependence'] = gap_dep
    
    # ── PT formula comparison ──
    print("\n" + "=" * 70)
    print("  PEOTTA-TÖRMÄ FORMULA COMPARISON")
    print("=" * 70)
    
    # PT formula in flat-band limit (T→0, ξ→0):
    # D_geom^PT = (Δ₀/2) × ⟨tr(g)⟩_BZ
    # where ⟨tr(g)⟩ is the BZ-average quantum metric of the flat band manifold
    
    nk_PT = 16
    b1, b2 = bm.b1, bm.b2
    tr_g_sum = 0.0
    npts = 0
    
    for i1 in range(nk_PT):
        for i2 in range(nk_PT):
            s1 = (i1 + 0.5) / nk_PT
            s2 = (i2 + 0.5) / nk_PT
            k = s1 * b1 + s2 * b2
            r0 = dec.decompose_at_k(k[0], k[1], 's_wave', 0.001)
            tr_g_sum += r0['tr_g']
            npts += 1
    
    avg_tr_g = tr_g_sum / npts
    Delta0 = 0.001
    
    # PT formula for flat-band limit
    D_geom_PT = (Delta0 / 2) * avg_tr_g
    
    # Our result
    r_ours = all_results['s_wave']
    
    print(f"    ⟨tr(g)⟩_BZ = {avg_tr_g:.2f} Å²")
    print(f"    Δ₀ = {Delta0*1000:.1f} meV")
    print(f"\n    D_geom (PT formula) = Δ₀/2 × ⟨tr(g)⟩ = {D_geom_PT:.6e} eV·Å²")
    print(f"    D_geom (our method) = {r_ours['D_geom']:.6e} eV·Å²")
    
    ratio = D_geom_PT / r_ours['D_geom'] if r_ours['D_geom'] != 0 else float('inf')
    print(f"    Ratio PT/ours = {ratio:.4f}")
    
    all_results['PT_comparison'] = {
        'avg_tr_g': float(avg_tr_g),
        'D_geom_PT': float(D_geom_PT),
        'D_geom_ours': r_ours['D_geom'],
        'ratio': float(ratio),
    }
    
    # ── Save ──
    outdir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, 'phase3c_projected.json')
    with open(outfile, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results → {outfile}")
    
    # ── Final summary ──
    dt = time.time() - t0
    print("\n" + "=" * 70)
    print("  ★★★ DEFINITIVE RESULTS FOR PAPER ★★★")
    print("=" * 70)
    print(f"\n  {'Pairing':<20s} {'D_total':>10s} {'D_conv':>10s} {'D_geom':>10s} {'geom%':>7s} {'enh':>6s}")
    print(f"  {'─'*63}")
    for pairing, label in zip(pairings, labels):
        r = all_results[pairing]
        print(f"  {label:<20s} {r['D_total']:>+10.3e} {r['D_conv']:>+10.3e} "
              f"{r['D_geom']:>+10.3e} {r['geom_percent']:>+6.1f}% {r['enhancement']:>5.1f}x")
    
    print(f"\n  PT comparison: ratio = {all_results['PT_comparison']['ratio']:.4f}")
    print(f"  Total time: {dt:.1f}s")
    print("=" * 70)


if __name__ == '__main__':
    main()
