"""
AVANCE 2 - Newton-Raphson con Jacobiano analitico e inversa J^-1
Informe: "Informe_SegundoAvance_NavierStokes2D_preview (4).pdf"
         (incluye el Primer Avance y la seccion "Segundo Avance")

  1. Sistema no lineal F(X) = 0, ecs. (9)-(10), en los 196 nodos interiores.
  2. Jacobiano analitico 392 x 392, ecs. (11)-(14), verificado contra
     diferencias finitas.
  3. Newton-Raphson: X(k+1) = X(k) - J^-1 F, desde el estado inicial (15)-(16).
  4. Figuras: convergencia de Newton y mapas de calor de vx y vy.

Uso:  python avance2.py      (ejecuta tambien el Avance 1 para comparar con SOR)
"""
import numpy as np

from comun import NX, NY, LX, LY, H, N_UNK, idx, campos_desde_X, estado_inicial


# ----------------------------------------------------------------------
# F(X) y Jacobiano analitico
# ----------------------------------------------------------------------
def F(X, h=H):
    """Ecs. (9)-(10) en los 196 nodos interiores."""
    vx, vy = campos_desde_X(X)
    out = np.zeros(N_UNK)
    for i in range(1, NX):
        for j in range(1, NY):
            Sx = vx[i + 1, j] + vx[i - 1, j] + vx[i, j + 1] + vx[i, j - 1]
            Sy = vy[i + 1, j] + vy[i - 1, j] + vy[i, j + 1] + vy[i, j - 1]
            k = idx(i, j)
            out[k] = vx[i, j] - 0.25 * (Sx - h / 2 * vx[i, j] * (vx[i + 1, j] - vx[i - 1, j])
                                        - h / 2 * vy[i, j] * (vx[i, j + 1] - vx[i, j - 1]))
            out[k + 1] = vy[i, j] - 0.25 * (Sy - h / 2 * vx[i, j] * (vy[i + 1, j] - vy[i - 1, j])
                                            - h / 2 * vy[i, j] * (vy[i, j + 1] - vy[i, j - 1]))
    return out


def jacobiano(X, h=H):
    """Jacobiano analitico, ecs. (11)-(14). Los vecinos de frontera con valor
    fijo no aportan; la salida (vx[NX]=vx[NX-1]) se acumula sobre la columna NX-1."""
    vx, vy = campos_desde_X(X)
    J = np.zeros((N_UNK, N_UNK))
    c = h / 8
    for i in range(1, NX):
        for j in range(1, NY):
            k = idx(i, j)
            vxc, vyc = vx[i, j], vy[i, j]
            # --- derivadas respecto a las variables propias ---
            J[k, k] += 1 + c * (vx[i + 1, j] - vx[i - 1, j])
            J[k, k + 1] += c * (vx[i, j + 1] - vx[i, j - 1])
            J[k + 1, k] += c * (vy[i + 1, j] - vy[i - 1, j])
            J[k + 1, k + 1] += 1 + c * (vy[i, j + 1] - vy[i, j - 1])
            # --- derivadas respecto a los vecinos (si son incognitas) ---
            vecinos = [((i + 1, j), -0.25 + c * vxc, -0.25 + c * vxc),   # R
                       ((i - 1, j), -0.25 - c * vxc, -0.25 - c * vxc),   # L
                       ((i, j + 1), -0.25 + c * vyc, -0.25 + c * vyc),   # U
                       ((i, j - 1), -0.25 - c * vyc, -0.25 - c * vyc)]   # D
            for (ni, nj), dFx, dFy in vecinos:
                if nj < 1 or nj > NY - 1 or ni < 0:
                    continue                      # pared (Dirichlet)
                if ni == 0:
                    continue                      # entrada (Dirichlet)
                if ni == NX:
                    ni = NX - 1                   # salida: copia de la columna NX-1
                m = idx(ni, nj)
                J[k, m] += dFx
                J[k + 1, m + 1] += dFy
    return J


# ----------------------------------------------------------------------
# Newton-Raphson
# ----------------------------------------------------------------------
def paso_inversa(J, Fk):
    """Paso del Avance 2: H = -J^-1 F (inversa explicita)."""
    return -np.linalg.inv(J) @ Fk, 0


def newton(resolver=paso_inversa, tol=1e-10, max_iter=50, verbose=True):
    """Newton-Raphson generico.
    resolver(J, F) -> (H, iteraciones_internas) calcula el paso de Newton.
    Avance 2 usa paso_inversa; el Avance 3 pasa sus propios resolvedores
    (LU, Gauss-Seidel, gradiente descendente) sin cambiar este ciclo externo."""
    X = estado_inicial()
    hist = []
    for k in range(1, max_iter + 1):
        Fk = F(X)
        J = jacobiano(X)
        Hk, n_int = resolver(J, Fk)
        nF, nH = np.max(np.abs(Fk)), np.max(np.abs(Hk))
        hist.append((k, nF, nH, n_int))
        if verbose:
            print(f"  k={k}  ||F||={nF:.3e}  ||H||={nH:.3e}  iter_int={n_int}")
        X = X + Hk
        if nH < tol:
            break
    return X, hist


# ----------------------------------------------------------------------
# Ejecucion del Avance 2
# ----------------------------------------------------------------------
def ejecutar(X_sor=None, figuras=True):
    """Verifica el Jacobiano, corre Newton con J^-1 y guarda las figuras.
    Devuelve (X0, J0, X_inv, h_inv) para el Avance 3."""
    X0 = estado_inicial()
    J0 = jacobiano(X0)
    nnz = np.count_nonzero(J0)
    print("\n=== Avance 2: Jacobiano en X0 ===")
    print(f"No nulos: {nnz} de {J0.size} ({100*nnz/J0.size:.2f}%)")
    # verificacion contra diferencias finitas
    Jfd = np.zeros_like(J0)
    for l in range(N_UNK):
        d = np.zeros(N_UNK); d[l] = 1e-6
        Jfd[:, l] = (F(X0 + d) - F(X0 - d)) / 2e-6
    print(f"max|J_analitico - J_dif.finitas| = {np.max(np.abs(J0 - Jfd)):.2e}")
    a, b = idx(1, 1), idx(1, 2)
    sel = [a, a + 1, b, b + 1]
    print("Fragmento J[{A,B}] (A=(1,1), B=(1,2)):\n", np.round(J0[np.ix_(sel, sel)], 4))
    print("F(X0)[{A,B}]:", np.round(F(X0)[sel], 4))

    print("\n=== Avance 2: Newton-Raphson con J^-1 ===")
    X_inv, h_inv = newton(paso_inversa)
    print(f"  ||F(X_final)|| = {np.max(np.abs(F(X_inv))):.3e}")
    if X_sor is not None:
        print(f"  max|X_SOR - X_Newton| = {np.max(np.abs(X_sor - X_inv)):.2e}")

    if figuras:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        k = [t[0] for t in h_inv]
        plt.figure(figsize=(5.5, 4))
        plt.semilogy(k, [t[1] for t in h_inv], "o-", label="||F||$_\\infty$")
        plt.semilogy(k, [t[2] for t in h_inv], "s--", label="||H||$_\\infty$")
        plt.xlabel("Iteración k"); plt.ylabel("Error"); plt.legend(); plt.grid(alpha=.3)
        plt.title("Convergencia de Newton–Raphson")
        plt.savefig("fig_convergencia_newton.png", dpi=130, bbox_inches="tight"); plt.close()

        vx0, vy0 = campos_desde_X(X0)
        vxf, vyf = campos_desde_X(X_inv)

        fig, ax = plt.subplots(2, 1, figsize=(9, 5))
        for a_, campo, t in [(ax[0], vx0, "$v_x$: estado inicial"),
                             (ax[1], vxf, "$v_x$: solución final")]:
            im = a_.imshow(campo.T, origin="lower", aspect="auto", vmin=0, vmax=1,
                           extent=[0, LX, 0, LY]); a_.set_title(t); plt.colorbar(im, ax=a_)
        plt.tight_layout(); plt.savefig("fig_vx.png", dpi=130); plt.close()

        vmax_y = max(np.max(np.abs(vy0)), np.max(np.abs(vyf)), 1e-12)
        fig, ax = plt.subplots(2, 1, figsize=(9, 5))
        for a_, campo, t in [(ax[0], vy0, "$v_y$: estado inicial"),
                             (ax[1], vyf, "$v_y$: solución final")]:
            im = a_.imshow(campo.T, origin="lower", aspect="auto",
                           vmin=-vmax_y, vmax=vmax_y, cmap="RdBu_r",
                           extent=[0, LX, 0, LY])
            a_.set_title(t); a_.set_xlabel("x"); a_.set_ylabel("y")
            plt.colorbar(im, ax=a_, label="$v_y$")
        plt.tight_layout(); plt.savefig("fig_vy.png", dpi=130); plt.close()
        print("  Figuras: fig_convergencia_newton.png, fig_vx.png, fig_vy.png")

    return X0, J0, X_inv, h_inv


if __name__ == "__main__":
    import avance1
    X_sor = avance1.ejecutar()
    ejecutar(X_sor)