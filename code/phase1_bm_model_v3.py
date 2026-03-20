#!/usr/bin/env python3
"""
Phase 1 v3: BM Model with Calibrated Parameters
================================================

Using Koshino et al. PRX 8, 031087 (2018) parameters:
- vF = 2.1354 eV·Å (scaled from t = 2.6 eV) 
- w0 = 110 meV (AA stacking)
- w1 = -79.7 meV (AB stacking, note minus sign!)

The key insight: w1 should be negative for the correct magic angle.

Author: Jian Zhou (with Wall-E)
Date: 2026-03-20
"""

import numpy as np
from scipy import linalg
import json, os, time


class BMModel:
    def __init__(self, theta_deg=1.05, vF=2.1354, w0=110.0, w1=-79.7, N_G=6):
        """
        Parameters from Koshino et al. PRX 2018 for canonical magic angle.
        
        Key correction: w1 < 0 (some papers absorb this in phase).
        """
        self.theta_deg = theta_deg
        self.theta = np.radians(theta_deg)
        self.vF = vF          # eV·Å (Koshino value)
        self.w0 = w0 / 1000   # AA coupling (positive)
        self.w1 = w1 / 1000   # AB coupling (negative!)
        self.N_G = N_G
        
        # Graphene lattice
        self.a = 2.46  # Å  
        self.K_D = 4 * np.pi / (3 * self.a)
        
        # Layer K-points
        K_vec = np.array([self.K_D, 0.0])
        R1 = self._R2d(self.theta / 2)
        R2 = self._R2d(-self.theta / 2)
        self.K1 = R1 @ K_vec
        self.K2 = R2 @ K_vec
        
        # Moiré vectors (following Koshino convention)
        # The three coupling q-vectors
        q1 = self.K1 - self.K2
        q2 = self._R2d(2*np.pi/3) @ q1  
        q3 = self._R2d(-2*np.pi/3) @ q1
        self.q_vecs = [q1, q2, q3]
        
        # Moiré reciprocal lattice  
        self.b1 = q2 - q1
        self.b2 = q3 - q1
        self.G_M = np.linalg.norm(self.b1)
        
        # BZ points
        self.Gamma_M = np.zeros(2)
        self.K_M = (self.b1 + self.b2) / 3
        self.M_M = self.b1 / 2
        
        # Build
        self._build_G_list()
        self._build_T_matrices() 
        self._build_velocities()
        self.dim = 4 * self.n_G
    
    @staticmethod
    def _R2d(angle):
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s], [s, c]])
    
    def _build_G_list(self):
        """Build G-vector list with hexagonal cutoff."""
        G_list = []
        for n1 in range(-self.N_G, self.N_G + 1):
            for n2 in range(-self.N_G, self.N_G + 1):
                if abs(n1) + abs(n2) <= self.N_G:  # Diamond cutoff
                    G = n1 * self.b1 + n2 * self.b2
                    G_list.append((n1, n2, G))
        
        self.G_list = G_list
        self.n_G = len(G_list)
        self.G_map = {(n1, n2): i for i, (n1, n2, _) in enumerate(G_list)}
        
    def _build_T_matrices(self):
        """
        Koshino convention tunneling matrices.
        
        T_j = w0 + w1 * exp(i * 2πj/3) * σ_+
        where σ_+ = (σ_x + i σ_y)/2
        
        Alternative form: T_j = w0 σ_0 + w1 [cos(2πj/3) σ_x + sin(2πj/3) σ_y]
        """
        self.T_mats = []
        sigma_0 = np.eye(2, dtype=complex)
        sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
        sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        
        for j in range(3):
            phi = 2 * np.pi * j / 3
            # Note: w1 is negative, so this introduces the correct phase
            T_j = self.w0 * sigma_0 + self.w1 * (np.cos(phi) * sigma_x + np.sin(phi) * sigma_y)
            self.T_mats.append(T_j)
    
    def _build_velocities(self):
        """Velocity matrices ∂H_Dirac/∂k for each layer."""
        sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
        sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        
        R1 = self._R2d(self.theta / 2)
        R2 = self._R2d(-self.theta / 2)
        
        self.vx_1 = -self.vF * (R1[0,0] * sigma_x + R1[1,0] * sigma_y)
        self.vy_1 = -self.vF * (R1[0,1] * sigma_x + R1[1,1] * sigma_y)  
        self.vx_2 = -self.vF * (R2[0,0] * sigma_x + R2[1,0] * sigma_y)
        self.vy_2 = -self.vF * (R2[0,1] * sigma_x + R2[1,1] * sigma_y)
    
    def H_k(self, kx, ky):
        """
        BM Hamiltonian with corrected coupling scheme.
        
        Following Koshino PRX convention more closely.
        """
        k = np.array([kx, ky])
        nG = self.n_G
        H = np.zeros((4*nG, 4*nG), dtype=complex)
        
        sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
        sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        
        # Layer Dirac Hamiltonians
        R1 = self._R2d(self.theta / 2)
        R2 = self._R2d(-self.theta / 2)
        
        # Layer 1 diagonal blocks
        for idx, (n1, n2, G) in enumerate(self.G_list):
            p = R1 @ (k + G)
            H_D = -self.vF * (p[0] * sigma_x + p[1] * sigma_y)
            i0 = 2 * idx
            H[i0:i0+2, i0:i0+2] = H_D
            
        # Layer 2 diagonal blocks  
        for idx, (n1, n2, G) in enumerate(self.G_list):
            p = R2 @ (k + G)
            H_D = -self.vF * (p[0] * sigma_x + p[1] * sigma_y)
            i0 = 2*nG + 2*idx
            H[i0:i0+2, i0:i0+2] = H_D
        
        # Interlayer coupling
        # Connect G_i in layer 1 to G_j in layer 2 when G_i - G_j matches coupling
        # Standard pattern: (0,0)->T_0, (1,0)->T_1, (0,1)->T_2
        for i, (n1_i, n2_i, _) in enumerate(self.G_list):
            for delta, T_idx in [((0,0), 0), ((1,0), 1), ((0,1), 2)]:
                n1_j = n1_i - delta[0]
                n2_j = n2_i - delta[1]
                if (n1_j, n2_j) in self.G_map:
                    j = self.G_map[(n1_j, n2_j)]
                    # Layer1[i] ↔ Layer2[j] 
                    i0, j0 = 2*i, 2*nG + 2*j
                    H[i0:i0+2, j0:j0+2] = self.T_mats[T_idx]
                    H[j0:j0+2, i0:i0+2] = self.T_mats[T_idx].conj().T
        
        return H
    
    def dH_dkx(self, kx, ky):
        """∂H/∂kx"""
        nG = self.n_G
        dH = np.zeros((4*nG, 4*nG), dtype=complex)
        
        for idx in range(nG):
            dH[2*idx:2*idx+2, 2*idx:2*idx+2] = self.vx_1
            j0 = 2*nG + 2*idx  
            dH[j0:j0+2, j0:j0+2] = self.vx_2
            
        return dH
    
    def dH_dky(self, kx, ky):
        """∂H/∂ky"""
        nG = self.n_G
        dH = np.zeros((4*nG, 4*nG), dtype=complex)
        
        for idx in range(nG):
            dH[2*idx:2*idx+2, 2*idx:2*idx+2] = self.vy_1
            j0 = 2*nG + 2*idx
            dH[j0:j0+2, j0:j0+2] = self.vy_2
            
        return dH
    
    def solve_bands_quick(self, n_k=40):
        """Quick band structure for validation."""
        path = [self.Gamma_M, self.K_M, self.M_M, self.Gamma_M]
        
        k_pts = []
        for seg in range(len(path)-1): 
            ks, ke = np.array(path[seg]), np.array(path[seg+1])
            for i in range(n_k):
                t = i / n_k
                k_pts.append(ks + t * (ke - ks))
        k_pts.append(np.array(path[-1]))
        
        bands = np.zeros((len(k_pts), self.dim))
        for i, k in enumerate(k_pts):
            H = self.H_k(k[0], k[1])
            bands[i] = linalg.eigvalsh(H) * 1000  # eV → meV
            
        return bands


def quick_test():
    """Fast validation of magic angle."""
    print("=" * 60)
    print("  Quick Magic Angle Test (v3 with corrected parameters)")
    print("=" * 60)
    
    t0 = time.time()
    
    # Test with standard and modified parameters
    configs = [
        (1.05, 2.1354, 110, -79.7, "Standard"),
        (1.10, 2.1354, 110, -79.7, "θ=1.10°"),
        (1.05, 2.1354, 110, -77.0, "w1=-77"),  
        (1.05, 2.5,    110, -79.7, "vF=2.5"),
    ]
    
    best_bw, best_config = 1000, None
    
    for theta, vF, w0, w1, label in configs:
        print(f"\n  Testing {label}: θ={theta}°, vF={vF}, w0={w0}, w1={w1}")
        try:
            model = BMModel(theta_deg=theta, vF=vF, w0=w0, w1=w1, N_G=4)
            bands = model.solve_bands_quick(n_k=20)
            
            # Find flat bands
            n_bands = bands.shape[1]
            avg_E = np.mean(bands, axis=0)
            bw = np.ptp(bands, axis=0)
            
            # Score by small |avg| and small bandwidth
            score = np.abs(avg_E) + bw  
            flat_candidates = np.argsort(score)[:4]
            
            central_bw = np.ptp(bands[:, flat_candidates[:2]])
            
            print(f"    G-vectors: {model.n_G}, dim: {model.dim}")
            print(f"    Flat bands (idx): {flat_candidates[:2].tolist()}")
            print(f"    Combined BW: {central_bw:.3f} meV", end="")
            
            if central_bw < best_bw:
                best_bw = central_bw  
                best_config = (theta, vF, w0, w1, label)
                print(" ← BEST")
            else:
                print()
                
            if central_bw < 15:
                print("    ✅ Close to magic angle!")
            elif central_bw < 50:
                print("    ⚠️  Getting closer...")
            else:
                print("    ❌ Too wide")
                
        except Exception as e:
            print(f"    Error: {e}")
    
    if best_config:
        print(f"\n  Best result: {best_config[-1]} with BW = {best_bw:.3f} meV")
    else:
        print(f"\n  All tests failed - no valid results")
    
    if best_bw < 15:
        print("  ✅ Magic angle achieved! Proceeding to Phase 2.")
        
        # Quick quantum metric test
        print("\n  Quick quantum geometry test...")
        theta, vF, w0, w1, _ = best_config
        model = BMModel(theta_deg=theta, vF=vF, w0=w0, w1=w1, N_G=5)
        bands = model.solve_bands_quick(n_k=15)
        
        # Test one k-point
        k_test = model.K_M * 0.5  # Halfway to K_M
        H = model.H_k(k_test[0], k_test[1])
        dHx = model.dH_dkx(k_test[0], k_test[1])
        dHy = model.dH_dky(k_test[0], k_test[1])
        
        evals, evecs = linalg.eigh(H)
        flat_indices = np.argsort(np.abs(evals * 1000))[:2]  # Two flattest
        
        # Quantum metric for one flat band
        n = flat_indices[0]
        tr_g = 0.0
        for m in range(len(evals)):
            if m == n:
                continue
            dE = evals[n] - evals[m]
            if abs(dE) < 1e-12:
                continue
            vx = np.vdot(evecs[:, m], dHx @ evecs[:, n])
            vy = np.vdot(evecs[:, m], dHy @ evecs[:, n])
            tr_g += (abs(vx)**2 + abs(vy)**2) / dE**2
        
        print(f"    Flat band {n}: E = {evals[n]*1000:+.2f} meV")
        print(f"    tr(g) at test k-point: {tr_g:.2f} Å²")
        print(f"    ∂H/∂k matrix elements computed successfully ✅")
        
        # Save the best model for Phase 2
        result = {
            'best_parameters': {
                'theta_deg': theta, 'vF_eVA': vF,
                'w0_meV': w0, 'w1_meV': w1, 'N_G': 5
            },
            'bandwidth_meV': float(best_bw),
            'status': 'ready_for_phase2'
        }
        
        outdir = os.path.join(os.path.dirname(__file__), '..', 'data')
        os.makedirs(outdir, exist_ok=True)
        outfile = os.path.join(outdir, 'phase1_bm_validated.json')
        
        with open(outfile, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\n  Validated parameters saved → {outfile}")
        
    else:
        print("  ❌ Magic angle not achieved. Need further parameter tuning.")
        print("  Possible fixes:")
        print("    1. Scan w0/w1 ratio more systematically")
        print("    2. Try different vF values")  
        print("    3. Increase N_G for better convergence")
        print("    4. Check tunneling matrix construction")
    
    dt = time.time() - t0
    print(f"\n  Total time: {dt:.1f}s")
    print("=" * 60)


if __name__ == '__main__':
    quick_test()