"""
Navier-Stokes 2D estacionario, incompresible, grad P = 0, nu = 1
Discretizacion por diferencias finitas en malla reducida 50 x 5 (h = 8).

Ejecuta los cuatro avances en orden y guarda todas las figuras:
  Avance 1 (avance1.py): malla, clasificacion de nodos (9 casos), SOR
  Avance 2 (avance2.py): Newton-Raphson con Jacobiano analitico e inversa J^-1
  Avance 3 (avance3.py): Newton-Raphson resolviendo J H = -F via ecuaciones
                         normales (Gauss-Seidel, gradiente descendente) y LU
  Avance 4 (avance4.py): interpolacion 1D/2D (Lagrange, spline cubico natural,
                         bilineal), fronteras y validacion en malla 400x40

Uso:  python navier_stokes.py
"""
import avance1
import avance2
import avance3
import avance4

if __name__ == "__main__":
    X_sor = avance1.ejecutar()
    X0, J0, X_inv, h_inv = avance2.ejecutar(X_sor)
    avance3.ejecutar(X0, J0, X_inv, h_inv)
    vx_spl, vy_spl, val_400 = avance4.ejecutar(X_inv)