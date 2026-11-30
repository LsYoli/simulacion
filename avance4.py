"""
AVANCE 4 - Interpolacion de la solucion

La solucion de Newton (Avances 2 y 3) solo da vx, vy en los nodos de la malla
reducida 50 x 5 (h = 8). Aqui se interpola para obtener la velocidad en
cualquier punto (x, y) del canal y para llevar la solucion a la malla
original 400 x 40 (h = 1).

  1. Interpolacion de Lagrange (polinomio por todos los nodos).
  2. Spline cubico natural (por tramos, segunda derivada 0 en los extremos).
  3. Interpolacion bilineal 2D sobre la malla (vx(x, y) en cualquier punto).

Las tres funciones estan implementadas a mano y se verifican contra scipy.

Uso:  python avance4.py
"""
import numpy as np

from comun import NX, NY, H, LX, LY, campos_desde_X


# ----------------------------------------------------------------------
# 1. Lagrange
# ----------------------------------------------------------------------
def lagrange(xs, ys, x):
    """Polinomio interpolante de Lagrange por los puntos (xs, ys), evaluado en x.
    P(x) = sum_k ys[k] * L_k(x),  L_k(x) = prod_{m != k} (x - xs[m]) / (xs[k] - xs[m])"""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    x = np.asarray(x, float)
    P = np.zeros_like(x)
    for k in range(len(xs)):
        Lk = np.ones_like(x)
        for m in range(len(xs)):
            if m != k:
                Lk *= (x - xs[m]) / (xs[k] - xs[m])
        P += ys[k] * Lk
    return P


# ----------------------------------------------------------------------
# 2. Spline cubico natural
# ----------------------------------------------------------------------
def spline_cubico_natural(xs, ys):
    """Calcula las segundas derivadas M_k del spline cubico natural (M_0 = M_n = 0)
    resolviendo el sistema tridiagonal con el algoritmo de Thomas."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    n = len(xs) - 1
    h = np.diff(xs)
    M = np.zeros(n + 1)
    if n < 2:
        return M
    # sistema para M_1 .. M_{n-1}
    a = h[:-1].copy()                        # subdiagonal
    b = 2 * (h[:-1] + h[1:])                 # diagonal
    c = h[1:].copy()                         # superdiagonal
    d = 6 * ((ys[2:] - ys[1:-1]) / h[1:] - (ys[1:-1] - ys[:-2]) / h[:-1])
    for k in range(1, n - 1):                # eliminacion hacia adelante
        w = a[k] / b[k - 1]
        b[k] -= w * c[k - 1]
        d[k] -= w * d[k - 1]
    sol = np.zeros(n - 1)
    sol[-1] = d[-1] / b[-1]
    for k in range(n - 3, -1, -1):           # sustitucion hacia atras
        sol[k] = (d[k] - c[k] * sol[k + 1]) / b[k]
    M[1:n] = sol
    return M


def evaluar_spline(xs, ys, M, x):
    """Evalua el spline cubico con segundas derivadas M en x."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    x = np.asarray(x, float)
    k = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    h = xs[k + 1] - xs[k]
    t0, t1 = xs[k + 1] - x, x - xs[k]
    return (M[k] * t0**3 / (6 * h) + M[k + 1] * t1**3 / (6 * h)
            + (ys[k] / h - M[k] * h / 6) * t0
            + (ys[k + 1] / h - M[k + 1] * h / 6) * t1)


# ----------------------------------------------------------------------
# 3. Bilineal 2D sobre la malla
# ----------------------------------------------------------------------
def bilineal(campo, x, y, h=H):
    """Valor de un campo de forma (NX+1, NY+1) en el punto fisico (x, y),
    con 0 <= x <= LX, 0 <= y <= LY. Interpola entre los 4 nodos de la celda."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    i = np.clip((x // h).astype(int), 0, campo.shape[0] - 2)
    j = np.clip((y // h).astype(int), 0, campo.shape[1] - 2)
    s = x / h - i                            # coordenadas locales en [0, 1]
    t = y / h - j
    return ((1 - s) * (1 - t) * campo[i, j] + s * (1 - t) * campo[i + 1, j]
            + (1 - s) * t * campo[i, j + 1] + s * t * campo[i + 1, j + 1])


def refinar(campo, nx_fino=400, ny_fino=40):
    """Lleva un campo de la malla reducida a una malla de nx_fino x ny_fino celdas."""
    xf = np.linspace(0, LX, nx_fino + 1)
    yf = np.linspace(0, LY, ny_fino + 1)
    XX, YY = np.meshgrid(xf, yf, indexing="ij")
    return bilineal(campo, XX, YY)


# ----------------------------------------------------------------------
# Ejecucion del Avance 4
# ----------------------------------------------------------------------
def ejecutar(X_sol, figuras=True):
    from scipy.interpolate import CubicSpline, RegularGridInterpolator

    vx, vy = campos_desde_X(X_sol)
    xs = np.arange(NX + 1) * H               # 0, 8, ..., 400
    ys = np.arange(NY + 1) * H               # 0, 8, ..., 40

    print("\n=== Avance 4: Interpolacion ===")
    # Perfil transversal vx(y) en x = 200 (columna i = 25)
    i0 = NX // 2
    perfil = vx[i0, :]
    yy = np.linspace(0, LY, 81)
    p_lag = lagrange(ys, perfil, yy)
    M = spline_cubico_natural(ys, perfil)
    p_spl = evaluar_spline(ys, perfil, M, yy)
    print(f" Perfil vx(y) en x = {xs[i0]:.0f}:")
    print(f"  Lagrange: reproduce los nodos, max error = {np.max(np.abs(lagrange(ys, perfil, ys) - perfil)):.1e}")
    print(f"  Spline:   reproduce los nodos, max error = {np.max(np.abs(evaluar_spline(ys, perfil, M, ys) - perfil)):.1e}")
    print(f"  Spline vs scipy CubicSpline(natural): "
          f"{np.max(np.abs(p_spl - CubicSpline(ys, perfil, bc_type='natural')(yy))):.1e}")
    print(f"  vx(200, 20) -> Lagrange {lagrange(ys, perfil, 20.0):.6f}, "
          f"spline {evaluar_spline(ys, perfil, M, 20.0):.6f}")

    # Perfil longitudinal vx(x) en la linea central y = 20 (entre nodos: bilineal)
    print(f" Bilineal: vx(x, 20) en x = 4, 100, 300 -> "
          + ", ".join(f"{v:.6f}" for v in bilineal(vx, np.array([4.0, 100.0, 300.0]), 20.0)))
    vx_fino = refinar(vx)
    ref = RegularGridInterpolator((xs, ys), vx)
    xf, yf = np.meshgrid(np.linspace(0, LX, 401), np.linspace(0, LY, 41), indexing="ij")
    err = np.max(np.abs(vx_fino - ref(np.stack([xf, yf], axis=-1))))
    print(f"  Malla refinada 400x40: {vx_fino.shape}, vs scipy RegularGridInterpolator: {err:.1e}")

    if figuras:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(5.5, 4))
        plt.plot(ys, perfil, "ko", label="Nodos (Newton)")
        plt.plot(yy, p_lag, "-", label="Lagrange")
        plt.plot(yy, p_spl, "--", label="Spline cúbico natural")
        plt.xlabel("y"); plt.ylabel(f"$v_x$(x={xs[i0]:.0f}, y)"); plt.legend(); plt.grid(alpha=.3)
        plt.title("Perfil transversal interpolado")
        plt.savefig("fig_interpolacion_perfil.png", dpi=130, bbox_inches="tight"); plt.close()

        fig, ax = plt.subplots(2, 1, figsize=(9, 5))
        for a_, campo, t in [(ax[0], vx, "$v_x$: malla 50×5 (nodos)"),
                             (ax[1], vx_fino, "$v_x$: interpolación bilineal a 400×40")]:
            im = a_.imshow(campo.T, origin="lower", aspect="auto", vmin=0, vmax=1,
                           extent=[0, LX, 0, LY]); a_.set_title(t); plt.colorbar(im, ax=a_)
        plt.tight_layout(); plt.savefig("fig_interpolacion_vx.png", dpi=130); plt.close()
        print("  Figuras: fig_interpolacion_perfil.png, fig_interpolacion_vx.png")

    return vx_fino


if __name__ == "__main__":
    from avance2 import newton
    X_sol, _ = newton(verbose=False)
    ejecutar(X_sol)
