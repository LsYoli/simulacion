# Navier–Stokes 2D por diferencias finitas

Flujo 2D estacionario e incompresible en un canal (∇P = 0, ν = 1), discretizado
por diferencias finitas en una malla reducida de 50 × 5 (h = 8, 392 incógnitas).
El canal original es de 400 × 40 (h = 1, 31 122 incógnitas). El proyecto se
desarrolló en cuatro avances; cada uno tiene su propio archivo.

## Estructura

| Archivo | Contenido |
|---|---|
| `comun.py` | Parámetros de la malla, índice de nodos, conversión vector X ↔ campos (vx, vy) con condiciones de frontera y estado inicial (ecs. 15–16). Lo usan todos los avances. |
| `avance1.py` | **Avance 1.** Malla original y reducida, clasificación de nodos en 9 casos, SOR con barrido de ω. |
| `avance2.py` | **Avance 2.** F(X) (ecs. 9–10), Jacobiano analítico (ecs. 11–14) verificado con diferencias finitas, Newton–Raphson con J⁻¹. |
| `avance3.py` | **Avance 3.** Newton–Raphson resolviendo J H = −F sin inversa: radios espectrales, **Gauss–Seidel con sub-relajación (ω = 0.65) directo sobre J (método elegido)**, barrido de ω por iteración de Newton, y como comparación ecuaciones normales JᵀJ H = −JᵀF (Gauss–Seidel y gradiente descendente) y LU. |
| `avance4.py` | **Avance 4.** Interpolación de la solución: Lagrange, spline cúbico natural y bilineal 2D (refinamiento a 400×40) y validación contra Newton en la malla fina. |
| `navier_stokes.py` | Ejecuta los cuatro avances en orden. |

Cada avance reutiliza el anterior: `avance3.py` importa `F` y `newton` de
`avance2.py` y solo cambia cómo se calcula el paso H; `avance4.py` usa
ese mismo `newton` para obtener la solución que interpola.

## Resultados clave

| Avance | Archivo | Resultados clave |
|---|---|---|
| 1 | `avance1.py` | 306 nodos, 9 tipos; SOR diverge con ω = 1 y converge con ω = 0.7 en 62 barridos |
| 2 | `avance2.py` | J con 1.27 % no nulos; Newton converge en 6 iteraciones (cuadrático), residuo 2e-16; J⁻¹ con 73.3 % no nulos |
| 3 | `avance3.py` | ρ = 1.55 / 1.60 / 2.58 (Richardson / Jacobi / Gauss–Seidel) sobre J: divergen. Ecuaciones normales: ρ = 0.9943, κ(M) ≈ 1108, 12 425 iteraciones internas en total. **Gauss–Seidel relajado (ω = 0.65): ρ ≤ 0.91 en las 6 iteraciones de Newton, 812 iteraciones internas en total (≈ 15 veces menos)**. Con ω = 0.7 diverge en la iteración 2 (ρ = 1.018). |
| 4 | `avance4.py` | Lagrange y spline reproducen los nodos; spline y bilineal coinciden con scipy (~1e-16); vx refinado a 400×40; error relativo 8.6 % (bilineal) y 6.1 % (spline cúbico; 6.0 % recortando a [0, V0]) frente a Newton en la malla fina, que converge en 5 iteraciones partiendo del campo interpolado |

La eliminación gaussiana (LU) y el gradiente descendente de `avance3.py` no son
parte de la decisión; se dejan como verificación de que el paso H es el mismo
que con J⁻¹.

## Uso

```bash
pip install numpy scipy matplotlib
python avance1.py          # solo Avance 1
python avance2.py          # Avances 1 y 2 (compara con SOR)
python avance3.py          # Avances 1, 2 y 3
python avance4.py          # Avance 4 (calcula la solucion de Newton e interpola)
python navier_stokes.py    # todo
```

Figuras generadas:

- `fig_convergencia_newton.png`, `fig_vx.png`, `fig_vy.png` (Avance 2)
- `fig_dispersion.png`, `fig_residuo_interno.png` (Avance 3)
- `fig_interpolacion_perfil.png`, `fig_interpolacion_vx.png`, `fig_comparacion_400x40.png`,
  `fig_perfiles_x.png`, `fig_diferencia_ref.png` (Avance 4)
