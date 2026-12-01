"""
AVANCE 4 - Interpolacion, reconstruccion 2D y validacion en malla 400x40

Extiende la interpolacion sobre la malla reducida (50 x 5, h = 8) con:
  1. Lagrange y spline cubico natural 1D (algoritmo de Thomas).
  2. Interpolacion bilineal 2D y spline cubico natural 2D (pasada en x y en y).
  3. Recorte al rango fisico [0, V0] y reimposicion de condiciones de frontera.
  4. Validacion en la malla original 400 x 40: residuo ||F||_inf, refinamiento
     con Newton-Raphson disperso y graficas comparativas.

Uso:  python avance4.py
"""
import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from comun import NX, NY, H, LX, LY, V0, campos_desde_X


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
# 2. Spline cubico natural (1D y 2D tensorial con algoritmo de Thomas)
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


def spline_2d(campo, xs, ys, xf, yf):
    """Spline cubico natural 2D tensorial: primero a lo largo de x (eje 0)
    y luego a lo largo de y (eje 1) usando el algoritmo de Thomas."""
    intermedio = np.zeros((len(xf), campo.shape[1]))
    for j in range(campo.shape[1]):
        Mj = spline_cubico_natural(xs, campo[:, j])
        intermedio[:, j] = evaluar_spline(xs, campo[:, j], Mj, xf)

    salida = np.zeros((len(xf), len(yf)))
    for i in range(len(xf)):
        Mi = spline_cubico_natural(ys, intermedio[i, :])
        salida[i, :] = evaluar_spline(ys, intermedio[i, :], Mi, yf)
    return salida


# ----------------------------------------------------------------------
# 3. Bilineal 2D, post-proceso y validacion en la malla original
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


def aplicar_fronteras(vx, vy, v0=V0):
    """Impone las condiciones de frontera del canal en una malla (nx+1, ny+1)."""
    nx, ny = vx.shape[0] - 1, vx.shape[1] - 1
    vx_out = vx.copy()
    vy_out = vy.copy()
    vx_out[0, 1:ny] = v0
    vx_out[0, 0] = vx_out[0, ny] = 0.0
    vy_out[0, :] = 0.0
    vx_out[:, 0] = vx_out[:, ny] = 0.0
    vy_out[:, 0] = vy_out[:, ny] = 0.0
    vx_out[nx, 1:ny] = vx_out[nx - 1, 1:ny]
    vy_out[nx, 1:ny] = vy_out[nx - 1, 1:ny]
    vx_out[nx, 0] = vx_out[nx, ny] = 0.0
    vy_out[nx, 0] = vy_out[nx, ny] = 0.0
    return vx_out, vy_out


def postprocesar_campo(vx, vy, recortar=True, reimponer_fronteras=True, v0=V0):
    """Recorta vx a [0, v0] (si recortar=True) y reimpone fronteras."""
    vx_p = np.clip(vx, 0.0, v0) if recortar else vx.copy()
    vy_p = vy.copy()
    if reimponer_fronteras:
        vx_p, vy_p = aplicar_fronteras(vx_p, vy_p, v0=v0)
    return vx_p, vy_p


def refinar(campo, nx_fino=400, ny_fino=40, metodo="bilineal",
            recortar=False, reimponer_fronteras=False):
    """Lleva un campo de la malla reducida a una malla de nx_fino x ny_fino celdas."""
    xs = np.arange(NX + 1) * H
    ys = np.arange(NY + 1) * H
    xf = np.linspace(0, LX, nx_fino + 1)
    yf = np.linspace(0, LY, ny_fino + 1)
    if metodo == "bilineal":
        XX, YY = np.meshgrid(xf, yf, indexing="ij")
        out = bilineal(campo, XX, YY)
    elif metodo == "spline":
        out = spline_2d(campo, xs, ys, xf, yf)
    else:
        raise ValueError(f"Metodo no soportado: {metodo}")
    if recortar:
        out = np.clip(out, 0.0, V0)
    if reimponer_fronteras:
        nx, ny = out.shape[0] - 1, out.shape[1] - 1
        out[0, 1:ny] = V0
        out[0, 0] = out[0, ny] = 0.0
        out[:, 0] = out[:, ny] = 0.0
        out[nx, 1:ny] = out[nx - 1, 1:ny]
        out[nx, 0] = out[nx, ny] = 0.0
    return out


def _residuo_y_jacobiano_malla(vx, vy, h=1.0):
    """Evalua F(X) y el Jacobiano disperso J en una malla arbitraria (nx+1, ny+1)."""
    nx, ny = vx.shape[0] - 1, vx.shape[1] - 1
    ni, nj = nx - 1, ny - 1
    n_unk = 2 * ni * nj

    def k_idx(i, j):
        return 2 * ((i - 1) * nj + (j - 1))

    Fk = np.zeros(n_unk)
    rows, cols, vals = [], [], []
    c = h / 8.0

    for i in range(1, nx):
        for j in range(1, ny):
            k = k_idx(i, j)
            vxc, vyc = vx[i, j], vy[i, j]
            Sx = vx[i + 1, j] + vx[i - 1, j] + vx[i, j + 1] + vx[i, j - 1]
            Sy = vy[i + 1, j] + vy[i - 1, j] + vy[i, j + 1] + vy[i, j - 1]

            Fk[k] = vxc - 0.25 * (
                Sx - 0.5 * h * vxc * (vx[i + 1, j] - vx[i - 1, j])
                - 0.5 * h * vyc * (vx[i, j + 1] - vx[i, j - 1])
            )
            Fk[k + 1] = vyc - 0.25 * (
                Sy - 0.5 * h * vxc * (vy[i + 1, j] - vy[i - 1, j])
                - 0.5 * h * vyc * (vy[i, j + 1] - vy[i, j - 1])
            )

            # Derivadas respecto a variables propias
            rows.extend([k, k, k + 1, k + 1])
            cols.extend([k, k + 1, k, k + 1])
            vals.extend([
                1.0 + c * (vx[i + 1, j] - vx[i - 1, j]),
                c * (vx[i, j + 1] - vx[i, j - 1]),
                c * (vy[i + 1, j] - vy[i - 1, j]),
                1.0 + c * (vy[i, j + 1] - vy[i, j - 1]),
            ])

            # Derivadas respecto a vecinos interiores (salida copia columna nx - 1)
            vecinos = [
                ((i + 1, j), -0.25 + c * vxc, -0.25 + c * vxc),
                ((i - 1, j), -0.25 - c * vxc, -0.25 - c * vxc),
                ((i, j + 1), -0.25 + c * vyc, -0.25 + c * vyc),
                ((i, j - 1), -0.25 - c * vyc, -0.25 - c * vyc),
            ]
            for (ni_vec, nj_vec), dFx, dFy in vecinos:
                if nj_vec < 1 or nj_vec > ny - 1 or ni_vec <= 0:
                    continue
                if ni_vec == nx:
                    ni_vec = nx - 1
                m = k_idx(ni_vec, nj_vec)
                rows.extend([k, k + 1])
                cols.extend([m, m + 1])
                vals.extend([dFx, dFy])

    J = sp.coo_matrix((vals, (rows, cols)), shape=(n_unk, n_unk)).tocsr()
    return Fk, J


def validar_malla_fina(vx_interp, vy_interp, nx_fino=400, ny_fino=40,
                       h=1.0, tol=1e-10, max_iter=25):
    """Evalua residuo en la malla fina y refina con Newton-Raphson disperso."""
    ni, nj = nx_fino - 1, ny_fino - 1

    def empaquetar(vx_m, vy_m):
        vec = np.zeros(2 * ni * nj)
        for i in range(1, nx_fino):
            for j in range(1, ny_fino):
                base = 2 * ((i - 1) * nj + (j - 1))
                vec[base] = vx_m[i, j]
                vec[base + 1] = vy_m[i, j]
        return vec

    def desempaquetar(vec):
        vx_m = np.zeros((nx_fino + 1, ny_fino + 1))
        vy_m = np.zeros((nx_fino + 1, ny_fino + 1))
        for i in range(1, nx_fino):
            for j in range(1, ny_fino):
                base = 2 * ((i - 1) * nj + (j - 1))
                vx_m[i, j] = vec[base]
                vy_m[i, j] = vec[base + 1]
        return aplicar_fronteras(vx_m, vy_m)

    vx_curr, vy_curr = aplicar_fronteras(vx_interp, vy_interp)
    F0, _ = _residuo_y_jacobiano_malla(vx_curr, vy_curr, h=h)
    residuo_inicial = float(np.max(np.abs(F0)))

    X = empaquetar(vx_curr, vy_curr)
    hist = []
    for k in range(1, max_iter + 1):
        vx_c, vy_c = desempaquetar(X)
        Fk, Jk = _residuo_y_jacobiano_malla(vx_c, vy_c, h=h)
        Hk = spla.spsolve(Jk, -Fk)
        nF = float(np.max(np.abs(Fk)))
        nH = float(np.max(np.abs(Hk)))
        hist.append((k, nF, nH))
        X = X + Hk
        if nH < tol:
            break

    vx_ref, vy_ref = desempaquetar(X)
    F_fin, _ = _residuo_y_jacobiano_malla(vx_ref, vy_ref, h=h)
    return {
        "residuo_inicial": residuo_inicial,
        "residuo_final": float(np.max(np.abs(F_fin))),
        "iteraciones": len(hist),
        "hist": hist,
        "vx_ref": vx_ref,
        "vy_ref": vy_ref,
    }


# ----------------------------------------------------------------------
# Ejecucion del Avance 4
# ----------------------------------------------------------------------
def ejecutar(X_sol, figuras=True):
    vx, vy = campos_desde_X(X_sol)
    xs = np.arange(NX + 1) * H               # 0, 8, ..., 400
    ys = np.arange(NY + 1) * H               # 0, 8, ..., 40
    xf = np.linspace(0, LX, 401)
    yf = np.linspace(0, LY, 41)

    print("\n=== Avance 4: Interpolacion ===")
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

    print(f" Bilineal: vx(x, 20) en x = 4, 100, 300 -> "
          + ", ".join(f"{v:.6f}" for v in bilineal(vx, np.array([4.0, 100.0, 300.0]), 20.0)))
    vx_bil = refinar(vx, metodo="bilineal")
    ref = RegularGridInterpolator((xs, ys), vx)
    XX, YY = np.meshgrid(xf, yf, indexing="ij")
    err_bil = np.max(np.abs(vx_bil - ref(np.stack([XX, YY], axis=-1))))
    print(f"  Malla bilineal 400x40: {vx_bil.shape}, vs scipy RegularGridInterpolator: {err_bil:.1e}")

    vx_spl_raw = spline_2d(vx, xs, ys, xf, yf)
    vy_spl_raw = spline_2d(vy, xs, ys, xf, yf)
    print(f"  Spline 2D crudo: max(vx) = {np.max(vx_spl_raw):.4f}, "
          f"nodos > V0: {np.sum(vx_spl_raw > V0)}")
    vx_spl, vy_spl = postprocesar_campo(vx_spl_raw, vy_spl_raw, recortar=True, reimponer_fronteras=True)
    print(f"  Spline 2D post-procesado: rango vx = [{np.min(vx_spl):.4f}, {np.max(vx_spl):.4f}]")

    print("\n=== Avance 4: Validacion en malla 400x40 ===")
    val = validar_malla_fina(vx_spl, vy_spl, nx_fino=400, ny_fino=40, h=1.0)
    vx_ref = val["vx_ref"]
    err_l2_rel = np.linalg.norm(vx_spl - vx_ref) / max(np.linalg.norm(vx_ref), 1e-16)
    err_medio = np.mean(np.abs(vx_spl - vx_ref))
    print(f"  Residuo ||F||_inf inicial: {val['residuo_inicial']:.3e}")
    print(f"  Error medio |vx_spl - vx_ref|: {err_medio:.4e}")
    print(f"  Error relativo L2 (spline post-procesado vs ref): {100 * err_l2_rel:.2f}%")
    print(f"  Newton en malla 400x40: {val['iteraciones']} iteraciones, "
          f"||F||_inf final = {val['residuo_final']:.3e}")

    if figuras:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Perfil transversal en el centro del canal
        plt.figure(figsize=(5.5, 4))
        plt.plot(ys, perfil, "ko", label="Nodos (Newton)")
        plt.plot(yy, p_lag, "-", label="Lagrange")
        plt.plot(yy, p_spl, "--", label="Spline cúbico natural")
        plt.xlabel("y"); plt.ylabel(f"$v_x$(x={xs[i0]:.0f}, y)"); plt.legend(); plt.grid(alpha=.3)
        plt.title("Perfil transversal interpolado")
        plt.savefig("fig_interpolacion_perfil.png", dpi=130, bbox_inches="tight"); plt.close()

        # Malla reducida vs spline 2D post-procesado
        fig, ax = plt.subplots(2, 1, figsize=(9, 5))
        for a_, campo, t in [(ax[0], vx, "$v_x$: malla 50×5 (nodos)"),
                             (ax[1], vx_spl, "$v_x$: spline cúbico 2D post-procesado (400×40)")]:
            im = a_.imshow(campo.T, origin="lower", aspect="auto", vmin=0, vmax=1,
                           extent=[0, LX, 0, LY]); a_.set_title(t); plt.colorbar(im, ax=a_)
        plt.tight_layout(); plt.savefig("fig_interpolacion_vx.png", dpi=130); plt.close()

        # Comparacion en 400x40: reducida, spline 2D y referencia fina
        vx_bil_fino = refinar(vx, nx_fino=400, ny_fino=40, metodo="bilineal",
                              recortar=True, reimponer_fronteras=True)
        fig, ax = plt.subplots(3, 1, figsize=(9, 7))
        paneles_400 = [
            (ax[0], vx, "Solución en la malla reducida (50×5, h = 8)"),
            (ax[1], vx_spl, "Interpolada a la malla original (400×40, h = 1): spline cúbico natural"),
            (ax[2], vx_ref, "Referencia: solución directa en la malla original"),
        ]
        for a_, campo, t in paneles_400:
            im = a_.imshow(campo.T, origin="lower", aspect="auto", vmin=0, vmax=1,
                           extent=[0, LX, 0, LY])
            a_.set_title(t); a_.set_xlabel("x"); a_.set_ylabel("y")
            plt.colorbar(im, ax=a_, label="$v_x$")
        plt.tight_layout(); plt.savefig("fig_comparacion_400x40.png", dpi=130); plt.close()

        # Perfiles transversales en x = 8, 40, 96
        x_cortes = [8, 40, 96]
        fig, axes_p = plt.subplots(1, len(x_cortes), figsize=(12, 4), sharey=True)
        for ax_p, xc in zip(axes_p, x_cortes):
            idx_f = int(round(xc))
            ax_p.plot(yf, vx_ref[idx_f, :], "k-", lw=1.8, label="Referencia fina")
            ax_p.plot(yf, vx_bil_fino[idx_f, :], "--", lw=1.4, label="Bilineal")
            ax_p.plot(yf, vx_spl[idx_f, :], "-.", lw=1.4, label="Cúbico natural")
            if xc % H == 0:
                idx_r = int(round(xc / H))
                ax_p.plot(ys, vx[idx_r, :], "o", color="0.35", ms=5,
                          label="Nodos malla reducida")
            ax_p.set_title(f"x = {xc}"); ax_p.set_xlabel("$v_x$"); ax_p.grid(alpha=.3)
        axes_p[0].set_ylabel("y")
        axes_p[0].legend(fontsize=8)
        plt.tight_layout(); plt.savefig("fig_perfiles_x.png", dpi=130, bbox_inches="tight"); plt.close()

        # Mapa de diferencia vx_spl - vx_ref
        dif = vx_spl - vx_ref
        dmax = max(float(np.max(np.abs(dif))), 1e-12)
        plt.figure(figsize=(9, 3.2))
        im_d = plt.imshow(dif.T, origin="lower", aspect="auto",
                          vmin=-dmax, vmax=dmax, cmap="RdBu_r",
                          extent=[0, LX, 0, LY])
        plt.title("Diferencia entre la interpolada (cúbico) y la solución directa en la malla original")
        plt.xlabel("x"); plt.ylabel("y")
        plt.colorbar(im_d, label="$v_x^{\\mathrm{interp}} - v_x^{\\mathrm{ref}}$")
        plt.tight_layout(); plt.savefig("fig_diferencia_ref.png", dpi=130, bbox_inches="tight"); plt.close()

        print("  Figuras: fig_interpolacion_perfil.png, fig_interpolacion_vx.png, "
              "fig_comparacion_400x40.png, fig_perfiles_x.png, fig_diferencia_ref.png")

    return vx_spl, vy_spl, val


if __name__ == "__main__":
    from avance2 import newton
    X_sol, _ = newton(verbose=False)
    ejecutar(X_sol)