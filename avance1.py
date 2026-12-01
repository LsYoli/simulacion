"""
AVANCE 1 - Malla, clasificacion de nodos y sobrerrelajacion sucesiva (SOR)
Informe: "informe___simulación.pdf" (Primer Avance del Proyecto)

  1. Creacion de la malla: original 400x40 y reducida 50x5 con h = 8.
  2. Clasificacion de los nodos en 9 casos segun su posicion.
  3. Metodo iterativo SOR sobre las ecuaciones discretizadas (6)-(7).

Uso:  python avance1.py
"""
import warnings
from collections import Counter

import numpy as np

from comun import NX, NY, H, N_UNK, campos_desde_X, X_desde_campos, estado_inicial


# ----------------------------------------------------------------------
# Clasificacion de nodos (9 casos)
# ----------------------------------------------------------------------
def tipo_nodo(i, j):
    """Clasifica un nodo de la malla (0..NX, 0..NY) en uno de los 9 casos."""
    izq, der = (i == 0), (i == NX)
    inf, sup = (j == 0), (j == NY)
    if not (izq or der or inf or sup):
        return 1                       # interior
    if inf and not (izq or der):
        return 2                       # borde inferior
    if sup and not (izq or der):
        return 3                       # borde superior
    if izq and not (inf or sup):
        return 4                       # borde izquierdo
    if der and not (inf or sup):
        return 5                       # borde derecho
    if izq and inf:
        return 6
    if der and inf:
        return 7
    if izq and sup:
        return 8
    return 9


def actualizacion_truncada(v, w, i, j, h=H):
    """Ecuaciones (3)-(4) con vecinos fuera del dominio = 0 (9 casos).
    v, w: campos vx, vy de forma (NX+1, NY+1). Devuelve (vx_nuevo, vy_nuevo).
    (Forma general por casos del informe; el SOR de abajo usa la version
    con condiciones de frontera ya impuestas en los campos.)"""
    def g(a, ii, jj):
        if 0 <= ii <= NX and 0 <= jj <= NY:
            return a[ii, jj]
        return 0.0
    vR, vL, vU, vD = (g(v, i + 1, j), g(v, i - 1, j), g(v, i, j + 1), g(v, i, j - 1))
    wR, wL, wU, wD = (g(w, i + 1, j), g(w, i - 1, j), g(w, i, j + 1), g(w, i, j - 1))
    vx_new = (vR + vL + vU + vD - h / 2 * w[i, j] * (vU - vD)) / (4 + h / 2 * (vR - vL))
    vy_new = (wR + wL + wU + wD - h / 2 * v[i, j] * (wR - wL)) / (4 + h / 2 * (wU - wD))
    return vx_new, vy_new


# ----------------------------------------------------------------------
# SOR
# ----------------------------------------------------------------------
def residuo_nodo(vx, vy, i, j, h=H):
    """Residuos rx, ry de las ecs. (6)-(7) en un nodo interior."""
    Sx = vx[i + 1, j] + vx[i - 1, j] + vx[i, j + 1] + vx[i, j - 1]
    Sy = vy[i + 1, j] + vy[i - 1, j] + vy[i, j + 1] + vy[i, j - 1]
    rx = 0.25 * (Sx - h / 2 * vx[i, j] * (vx[i + 1, j] - vx[i - 1, j])
                 - h / 2 * vy[i, j] * (vx[i, j + 1] - vx[i, j - 1])) - vx[i, j]
    ry = 0.25 * (Sy - h / 2 * vx[i, j] * (vy[i + 1, j] - vy[i - 1, j])
                 - h / 2 * vy[i, j] * (vy[i, j + 1] - vy[i, j - 1])) - vy[i, j]
    return rx, ry


def sor(omega=1.0, tol=1e-4, max_iter=50000, X0=None):
    """Sobrerrelajacion sucesiva (Gauss-Seidel con factor omega)."""
    X = estado_inicial() if X0 is None else X0.copy()
    vx, vy = campos_desde_X(X)
    for it in range(1, max_iter + 1):
        rmax = 0.0
        for i in range(1, NX):
            for j in range(1, NY):
                rx, ry = residuo_nodo(vx, vy, i, j)
                vx[i, j] += omega * rx
                vy[i, j] += omega * ry
                rmax = max(rmax, abs(rx), abs(ry))
        vx[NX, :] = vx[NX - 1, :]            # salida libre
        vy[NX, :] = vy[NX - 1, :]
        vx[NX, 0] = vx[NX, NY] = vy[NX, 0] = vy[NX, NY] = 0.0
        if not np.isfinite(rmax):
            return None, it, rmax                # divergio
        if rmax < tol:
            return X_desde_campos(vx, vy), it, rmax
    return X_desde_campos(vx, vy), max_iter, rmax


# ----------------------------------------------------------------------
# Ejecucion del Avance 1
# ----------------------------------------------------------------------
def ejecutar():
    """Imprime la malla, los tipos de nodo y el barrido de omega en SOR.
    Devuelve la primera solucion SOR que converge (se compara en el Avance 2)."""
    print("=== Avance 1: Malla ===")
    print(f"Original 400x40: {(400+1)*(40+1)} nodos, incognitas libres = {2*(400-1)*(40-1)}")
    print(f"Reducida {NX}x{NY}, h={H}: {(NX+1)*(NY+1)} nodos, incognitas libres = {N_UNK}")
    print("Tipos de nodo:", dict(sorted(Counter(tipo_nodo(i, j) for i in range(NX + 1)
                                                for j in range(NY + 1)).items())))

    print("\n=== Avance 1: SOR (tol=1e-4) ===")
    # Con h = 8 el termino de transporte es grande y la iteracion de punto fijo
    # con omega = 1 diverge; se necesita sub-relajacion (omega < 1).
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    X_sor = None
    for w in [1.0, 0.7, 0.5, 0.3]:
        Xs, it, rm = sor(omega=w)
        if Xs is None:
            print(f"  omega={w}: DIVERGE (tras {it} barridos)")
        else:
            print(f"  omega={w}: converge en {it} barridos, residuo max = {rm:.2e}")
            if X_sor is None:
                X_sor = Xs
    return X_sor


if __name__ == "__main__":
    ejecutar()
