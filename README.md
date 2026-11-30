# Navier–Stokes 2D por diferencias finitas

Flujo 2D estacionario e incompresible en un canal (∇P = 0, ν = 1), discretizado
por diferencias finitas en una malla reducida de 50 × 5 (h = 8, 392 incógnitas).
El proyecto se desarrolló en cuatro avances; cada uno tiene su propio archivo.

## Estructura

| Archivo | Contenido |
|---|---|
| `comun.py` | Parámetros de la malla, índice de nodos, conversión vector X ↔ campos (vx, vy) con condiciones de frontera y estado inicial (ecs. 15–16). Lo usan todos los avances. |
| `avance1.py` | **Avance 1.** Malla original y reducida, clasificación de nodos en 9 casos, SOR con barrido de ω. |
| `avance2.py` | **Avance 2.** F(X) (ecs. 9–10), Jacobiano analítico (ecs. 11–14) verificado con diferencias finitas, Newton–Raphson con J⁻¹. |
| `avance3.py` | **Avance 3.** Newton–Raphson resolviendo J H = −F sin inversa: radios espectrales, ecuaciones normales JᵀJ H = −JᵀF con Gauss–Seidel y gradiente descendente, LU como referencia. |
| `avance4.py` | **Avance 4.** Interpolación de la solución: Lagrange, spline cúbico natural y bilineal 2D (refinamiento a 400×40). |
| `navier_stokes.py` | Ejecuta los cuatro avances en orden. |

Cada avance reutiliza el anterior: `avance3.py` importa `F` y `newton` de
`avance2.py` y solo cambia cómo se calcula el paso H; `avance4.py` usa
ese mismo `newton` para obtener la solución que interpola.

## Avances e informes

| Avance | Archivo | Informe | Resultados clave |
|---|---|---|---|
| 1 | `avance1.py` | `informe___simulación.pdf` (Primer Avance) | 306 nodos, 9 tipos; SOR diverge con ω = 1 y converge con ω = 0.7 en 62 barridos |
| 2 | `avance2.py` | `Informe_SegundoAvance_NavierStokes2D_preview (4).pdf` | J con 1.27 % no nulos; Newton converge en 6 iteraciones (cuadrático) |
| 3 | `avance3.py` | `Tercer avance 1.pdf`, guiones `Guion_Tercer_Avance-1/2.pdf`, `Guion_Exposicion_Avance3.pdf` | J⁻¹ con 73.3 % no nulos; ρ = 1.55 / 1.60 / 2.58 sobre J; ρ = 0.9943 y κ(M) ≈ 1108 sobre JᵀJ; 3 825 (GS) y 11 937 (gradiente) iteraciones internas en la 1.ª iteración |
| 4 | `avance4.py` | (pendiente) | Lagrange y spline reproducen los nodos; spline y bilineal coinciden con scipy (~1e-16); vx refinado a 400×40 |

La eliminación gaussiana (LU) de `avance3.py` no se reporta en el informe; se
deja como verificación directa de que el paso H es el mismo que con J⁻¹.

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

- `fig_convergencia_newton.png`, `fig_vx.png` (Avance 2)
- `fig_dispersion.png`, `fig_residuo_interno.png` (Avance 3)
- `fig_interpolacion_perfil.png`, `fig_interpolacion_vx.png` (Avance 4)
