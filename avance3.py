"""
AVANCE 3 - Newton-Raphson resolviendo el sistema lineal J H = -F (sin J^-1)
Informe:   "Tercer avance 1.pdf"
Guiones:   "Guion_Tercer_Avance-1.pdf", "Guion_Tercer_Avance-2.pdf",
           "Guion_Exposicion_Avance3.pdf"

  1. Por que replantear: J es dispersa (1.27 %) y J^-1 es densa (73.3 %).
  2. Richardson, Jacobi y Gauss-Seidel directamente sobre J divergen (rho > 1).
  3. Ecuaciones normales  J^T J H = -J^T F  (M x = c, M simetrica def. positiva).
  4. Ciclo interno: Gauss-Seidel y gradiente descendente con paso optimo.
  5. Comparacion con la solucion por inversa del Avance 2.

  La eliminacion gaussiana (LU) no aparece en el informe; se deja como
  referencia directa para verificar que el paso H es el mismo.

Uso:  python avance3.py      (ejecuta tambien los Avances 1 y 2 para comparar)
"""
import numpy as np
from scipy.linalg import solve_triangular, lu_factor, lu_solve

from avance2 import F, newton


# ----------------------------------------------------------------------
# Solvers lineales del ciclo interno
# ----------------------------------------------------------------------
def gauss_seidel_normal(M, c, tol=1e-12, max_iter=100000, historial=None):
    """Gauss-Seidel sobre M x = c: (D+L) x_new = c - U x_old.
    historial (lista opcional): guarda ||c - M x||_inf por iteracion."""
    DL = np.tril(M)
    U = np.triu(M, 1)
    x = np.zeros_like(c)
    for m in range(1, max_iter + 1):
        x_new = solve_triangular(DL, c - U @ x, lower=True)
        if historial is not None:
            historial.append(np.max(np.abs(c - M @ x_new)))
        if np.max(np.abs(x_new - x)) < tol:
            return x_new, m
        x = x_new
    return x, max_iter


def gradiente_descendente(M, c, tol=1e-12, max_iter=100000, historial=None):
    """Descenso por gradiente con paso optimo, ec. (21).
    historial (lista opcional): guarda ||c - M x||_inf por iteracion."""
    x = np.zeros_like(c)
    r = c - M @ x
    for m in range(1, max_iter + 1):
        Mr = M @ r
        alpha = (r @ r) / (r @ Mr)
        dx = alpha * r
        x = x + dx
        r = r - alpha * Mr
        if historial is not None:
            historial.append(np.max(np.abs(r)))
        if np.max(np.abs(dx)) < tol:
            return x, m
    return x, max_iter


# ----------------------------------------------------------------------
# Resolvedores del paso de Newton (se pasan a avance2.newton)
# ----------------------------------------------------------------------
TOL_INTERNA = 1e-12   # debe ser menor que la externa (1e-10), ver informe


def paso_lu(J, Fk):
    """Eliminacion gaussiana directa sobre J H = -F."""
    return lu_solve(lu_factor(J), -Fk), 0


def paso_gauss_seidel(J, Fk):
    """Gauss-Seidel sobre las ecuaciones normales J^T J H = -J^T F."""
    M, cc = J.T @ J, -J.T @ Fk
    return gauss_seidel_normal(M, cc, TOL_INTERNA)


def paso_gradiente(J, Fk):
    """Gradiente descendente sobre las ecuaciones normales J^T J H = -J^T F."""
    M, cc = J.T @ J, -J.T @ Fk
    return gradiente_descendente(M, cc, TOL_INTERNA)


# ----------------------------------------------------------------------
# Analisis del informe: dispersion y radios espectrales
# ----------------------------------------------------------------------
def radio_espectral(A):
    return np.max(np.abs(np.linalg.eigvals(A)))


def analisis_convergencia(J0):
    """Radios espectrales de los metodos clasicos sobre J y sobre M = J^T J."""
    I = np.eye(J0.shape[0])
    D = np.diag(np.diag(J0))
    DL = np.tril(J0)
    M0 = J0.T @ J0
    print("  Radio espectral de la matriz de iteracion:")
    print(f"    Richardson sobre J (Q=I)      rho = {radio_espectral(I - J0):.2f}")
    print(f"    Jacobi sobre J     (Q=D)      rho = {radio_espectral(I - np.linalg.solve(D, J0)):.2f}")
    print(f"    Gauss-Seidel sobre J (Q=D+L)  rho = {radio_espectral(I - np.linalg.solve(DL, J0)):.2f}")
    print(f"    Gauss-Seidel sobre M=J^T J    rho = "
          f"{radio_espectral(I - np.linalg.solve(np.tril(M0), M0)):.4f}")


# ----------------------------------------------------------------------
# Ejecucion del Avance 3
# ----------------------------------------------------------------------
def ejecutar(X0, J0, X_inv, h_inv, figuras=True):
    print("\n=== Avance 3: por que no usar J^-1 ===")
    nnz = np.count_nonzero(J0)
    Jinv = np.linalg.inv(J0)
    print(f"J no nulos: {100*nnz/J0.size:.2f}%   J^-1 no nulos: "
          f"{100*np.count_nonzero(np.abs(Jinv) > 1e-12)/Jinv.size:.1f}%")
    print(f"cond(J)={np.linalg.cond(J0):.1f}   max|A-A^T|={np.max(np.abs(J0-J0.T)):.2f}")
    M0 = J0.T @ J0
    ev = np.linalg.eigvalsh(M0)
    print(f"M=J^T J: autovalores en [{ev.min():.4f}, {ev.max():.2f}], cond={ev.max()/ev.min():.0f}")
    analisis_convergencia(J0)

    print("\n=== Avance 3: Newton con J H = -F ===")
    resultados = {"inversa": (X_inv, h_inv)}
    for clave, resolver, nombre in [
            ("lu", paso_lu, "Eliminacion gaussiana (LU)"),
            ("gauss_seidel", paso_gauss_seidel, "Gauss-Seidel sobre J^T J H = -J^T F"),
            ("gradiente", paso_gradiente, "Gradiente descendente sobre J^T J H = -J^T F")]:
        print(f" {nombre}")
        Xm, hm = newton(resolver)
        resultados[clave] = (Xm, hm)
        print(f"  max|X - X_Avance2| = {np.max(np.abs(Xm - X_inv)):.2e}, "
              f"||F|| final = {np.max(np.abs(F(Xm))):.2e}")

    if figuras:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
        ax[0].spy(J0, markersize=1); ax[0].set_title(f"J ({100*nnz/J0.size:.2f} % no nulos)")
        ax[1].spy(np.abs(Jinv) > 1e-12, markersize=1); ax[1].set_title("J$^{-1}$")
        plt.savefig("fig_dispersion.png", dpi=130, bbox_inches="tight"); plt.close()

        # Residuo del ciclo interno en la primera iteracion de Newton (Fig. 3)
        c0 = -J0.T @ F(X0)
        r_gs, r_gd = [], []
        gauss_seidel_normal(M0, c0, TOL_INTERNA, historial=r_gs)
        gradiente_descendente(M0, c0, TOL_INTERNA, historial=r_gd)
        plt.figure(figsize=(5.5, 4))
        plt.semilogy(r_gs, label=f"Gauss–Seidel ({len(r_gs)} it.)")
        plt.semilogy(r_gd, label=f"Gradiente descendente ({len(r_gd)} it.)")
        plt.xlabel("Iteración interna"); plt.ylabel("||c − Mx||$_\\infty$")
        plt.legend(); plt.grid(alpha=.3); plt.title("Ciclo interno, 1.ª iteración de Newton")
        plt.savefig("fig_residuo_interno.png", dpi=130, bbox_inches="tight"); plt.close()
        print("  Figuras: fig_dispersion.png, fig_residuo_interno.png")

    return resultados


if __name__ == "__main__":
    import avance1, avance2
    X_sor = avance1.ejecutar()
    X0, J0, X_inv, h_inv = avance2.ejecutar(X_sor)
    ejecutar(X0, J0, X_inv, h_inv)
