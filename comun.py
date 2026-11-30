"""
Modulo comun: parametros de la malla y conversion vector <-> campos.

Navier-Stokes 2D estacionario, incompresible, grad P = 0, nu = 1.
Discretizacion por diferencias finitas en malla reducida 50 x 5 (h = 8).

Lo usan los cuatro avances:
  - avance1.py  (malla, clasificacion de nodos, SOR)
  - avance2.py  (Newton-Raphson con Jacobiano analitico e inversa)
  - avance3.py  (Newton-Raphson resolviendo J H = -F)
  - avance4.py  (interpolacion de la solucion)
"""
import numpy as np

# ----------------------------------------------------------------------
# Malla y parametros (definidos en el Avance 1, seccion "Creacion de la malla")
# ----------------------------------------------------------------------
LX, LY = 400, 40
NX, NY = 50, 5            # malla reducida (bloques 8x8)
H = LX / NX               # = 8 = LY / NY
V0 = 1.0
NI, NJ = NX - 1, NY - 1   # nodos interiores por direccion: 49 x 4
N_NODES = NI * NJ         # 196
N_UNK = 2 * N_NODES       # 392


def idx(i, j):
    """Indice del nodo interior (i, j) -> posicion de vx; vy esta en +1.
    Orden: columna por columna de la malla, (vx, vy) por nodo."""
    return 2 * ((i - 1) * NJ + (j - 1))


# ----------------------------------------------------------------------
# Campos: vector X <-> campos con frontera
# ----------------------------------------------------------------------
def campos_desde_X(X):
    """Construye vx, vy de forma (NX+1, NY+1) con condiciones de frontera."""
    vx = np.zeros((NX + 1, NY + 1))
    vy = np.zeros((NX + 1, NY + 1))
    vx[0, 1:NY] = V0                         # entrada (paredes quedan en 0)
    for i in range(1, NX):
        for j in range(1, NY):
            k = idx(i, j)
            vx[i, j], vy[i, j] = X[k], X[k + 1]
    vx[NX, :] = vx[NX - 1, :]                # salida: dv/dx = 0
    vy[NX, :] = vy[NX - 1, :]
    vx[NX, 0] = vx[NX, NY] = 0.0             # paredes dominan en esquinas
    vy[NX, 0] = vy[NX, NY] = 0.0
    return vx, vy


def X_desde_campos(vx, vy):
    X = np.zeros(N_UNK)
    for i in range(1, NX):
        for j in range(1, NY):
            k = idx(i, j)
            X[k], X[k + 1] = vx[i, j], vy[i, j]
    return X


def estado_inicial(eps=1e-3):
    """Ecs. (15)-(16)."""
    vx = np.zeros((NX + 1, NY + 1))
    vy = np.zeros((NX + 1, NY + 1))
    for i in range(1, NX):
        for j in range(1, NY):
            p = 4 * (j / NY) * (1 - j / NY)
            vx[i, j] = V0 * p * np.exp(-i / NX)
            signo = -1 if j < NY / 2 else (1 if j > NY / 2 else 0)
            vy[i, j] = signo * eps * (1 - p)
    return X_desde_campos(vx, vy)
