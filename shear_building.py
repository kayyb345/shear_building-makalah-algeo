"""
Analisis getaran bebas shear building n lantai
K a = w^2 M a  ->  diagonalisasi  ->  dekopling modal
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_matrices(m, k):
    """m: massa tiap lantai (n,), k: kekakuan tiap tingkat (n,), dari bawah ke atas."""
    n = len(m)
    M = np.diag(m)
    K = np.zeros((n, n))
    for i in range(n):
        K[i, i] += k[i]
        if i + 1 < n:
            K[i, i] += k[i + 1]
            K[i, i + 1] -= k[i + 1]
            K[i + 1, i] -= k[i + 1]
    return M, K


def modal_analysis(M, K):
    """Ubah masalah eigen umum jadi standar: A = M^-1/2 K M^-1/2 (M diagonal)."""
    Minv_half = np.diag(1.0 / np.sqrt(np.diag(M)))
    A = Minv_half @ K @ Minv_half
    lam, Q = np.linalg.eigh(A)          # A simetrik -> A = Q diag(lam) Q^T
    omega = np.sqrt(lam)
    Phi = Minv_half @ Q                 # mode shape, massa-ortonormal
    return omega, Phi, A, Q, lam


# ---------- Contoh: gedung 3 lantai ----------
m = np.array([2.0e5, 2.0e5, 1.5e5])         # kg
k = np.array([8.0e7, 6.0e7, 4.0e7])         # N/m
M, K = build_matrices(m, k)
omega, Phi, A, Q, lam = modal_analysis(M, K)

print("M =\n", M)
print("K =\n", K)
print("\nFrekuensi alami (rad/s):", np.round(omega, 3))
print("Frekuensi (Hz):         ", np.round(omega / (2 * np.pi), 3))
print("Periode (s):            ", np.round(2 * np.pi / omega, 4))

# Verifikasi: diagonalisasi dan ortogonalitas
print("\nPhi^T M Phi =\n", np.round(Phi.T @ M @ Phi, 6))
print("Phi^T K Phi =\n", np.round(Phi.T @ K @ Phi, 3))
print("diag(omega^2) =", np.round(omega**2, 3))

# Verifikasi dengan solver eigen umum SciPy
from scipy.linalg import eigh
lam_scipy, _ = eigh(K, M)
print("\nSelisih vs scipy.linalg.eigh(K, M):", np.max(np.abs(lam - lam_scipy)))

# ---------- Respons bebas dari simpangan awal ----------
u0 = np.array([0.01, 0.02, 0.03])           # m
v0 = np.zeros(3)
q0 = Phi.T @ M @ u0                          # koordinat modal awal
qd0 = Phi.T @ M @ v0
t = np.linspace(0, 3, 1500)
q = np.array([q0[i] * np.cos(omega[i] * t) + qd0[i] / omega[i] * np.sin(omega[i] * t)
              for i in range(3)])
u = Phi @ q                                  # kembali ke koordinat lantai

# Cek terhadap integrasi langsung M u'' + K u = 0
from scipy.integrate import solve_ivp
def rhs(_, y):
    return np.concatenate([y[3:], -np.linalg.solve(M, K @ y[:3])])
sol = solve_ivp(rhs, (0, 3), np.concatenate([u0, v0]), t_eval=t, rtol=1e-10, atol=1e-12)
print("Selisih solusi modal vs integrasi numerik:", np.max(np.abs(u - sol.y[:3])))

# ---------- Plot ----------
fig, ax = plt.subplots(1, 4, figsize=(14, 4))
floors = np.arange(0, 4)
for i in range(3):
    shape = np.concatenate([[0], Phi[:, i]])
    shape = shape / np.max(np.abs(shape))
    ax[i].plot(shape, floors, "o-")
    ax[i].axvline(0, color="gray", lw=0.5)
    ax[i].set_title(f"Mode {i+1}\nT = {2*np.pi/omega[i]:.3f} s")
    ax[i].set_ylabel("Lantai")
ax[3].plot(t, u.T)
ax[3].set_title("Respons bebas")
ax[3].set_xlabel("t (s)")
ax[3].legend(["Lt 1", "Lt 2", "Lt 3"])
plt.tight_layout()
plt.savefig("shear_building_modes.png", dpi=150)
plt.show()
print("\nGambar disimpan.")
