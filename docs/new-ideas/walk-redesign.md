# Rediseño de los walks: ideas nuevas y modificaciones propuestas

Este documento recoge **solo** lo que cambia en los walks de 441Hz: qué se propone, por qué, con qué matemáticas y con qué evidencia. Da por conocido el funcionamiento actual (`walk.py`, `matching.py`, [Walks](../how-it-works/walks.md)) y los resultados del spike de [§16 – Tuning walks](walk-tuning.md) (§16.7–16.9). De ellos solo se repite lo imprescindible para entender cada propuesta.

Cada idea lleva una etiqueta de evidencia:

- **[medido]**: respaldada por el spike de §16.7–16.9 (biblioteca de desarrollo, espacio `all`, 302 212 pulsos, 535 canciones).
- **[propuesto]**: razonada, pero sin medir. Para cada una hay un experimento concreto en la [§12](#12-orden-de-trabajo-y-experimentos).
- **[descartado]**: no se recomienda, con el motivo.

---

## 0. Resumen

| # | Idea | Qué toca en el código | Evidencia | Recomendación |
|---|---|---|---|---|
| 1 | Costes separados (sonido y groove) medidos con una regla fija | `Walker._score`, `Corpus` | [medido] $\rho = 0.967$ con la puntuación actual | Hacer |
| 2 | Todos los costes de guiado en $[0,1]$ | `Walk._steer`, `_key_cost` | [propuesto]; corrige que $\kappa$ pesa hasta 6 veces más que el resto | Hacer |
| 3 | Una longitud objetivo $L$ en lugar de cinco opciones | `Walk._windows`, `_step` | [medido] | Hacer, con $\beta = 0$ por defecto |
| 4 | Variedad con temperatura relativa | `matching.pick` | [medido]: la temperatura no aporta calidad; solo cambia la unidad | Cambio pequeño |
| 5 | Planificar con *beam* de horizonte deslizante | planificador nuevo | [medido] y escucha | Opción solo para piezas cortas |
| 6 | Métrica por bloques con presets (*Rhythm Lock*, …) | `Corpus`, índices de ventanas | [propuesto] | Medir el recall antes de implementar |
| 7 | Agregar costes con $L_2$ o TOPSIS | `_steer` | [propuesto] | $L_2$ y TOPSIS no; probar una penalización convexa |
| 8 | Árbitro absoluto por percentiles | herramientas de evaluación | [medido] | Mantener como diagnóstico, no como objetivo |
| 9 | Duración de la transición según lo percusivo | `ShadowPlan` (crossfade) | [medido] en parte | Calibrar umbrales |
| 10 | Vista 3D del espacio de decisión | GUI | [propuesto] | Al final |

---

## 1. Punto de partida: qué puntúa hoy un walk

### 1.1 Notación

| Símbolo | Significado |
|---|---|
| $s$ | primer beat de la pieza que suena |
| $q \ge s$ | beat tras el que se corta |
| $c$ | primer beat del candidato (otra canción, o otro punto de la misma) |
| $\mathbf x_t$ | coordenadas del beat $t$ en el corpus |
| $a,\ b$ | *look ahead* y *look back*, en beats (`look_ahead`, `look_back`) |
| $\lambda = 0.75$ | decaimiento por beat (`DECAY`) |
| $h_{-i}$ | el beat que se tocó $i$ beats antes de $q$ (historial del walk) |
| $\mathcal C(q)$ | candidatos del corte ($K = 60$, `CANDIDATES`) |
| $\tilde S_q$ | mediana de las puntuaciones de $\mathcal C(q)$ |

### 1.2 La puntuación de un salto

Un salto tras $q$ al candidato $c$ se juzga a ambos lados del corte. Hacia delante se compara lo que habría sonado ($q{+}1, q{+}2,\dots$) con el candidato y sus siguientes beats. Hacia atrás se compara lo que acaba de sonar con los beats que preceden a $c$ en su propia canción. Con $a' \le a$ y $b' \le b$ los beats realmente disponibles:

$$
S_q(c)=\frac{\displaystyle\sum_{k=0}^{a'-1}\lambda^{k}\,\lVert \mathbf x_{c+k}-\mathbf x_{q+1+k}\rVert \;+\; W_b\,J(c)}{W_a+W_b},
\qquad
W_a=\sum_{k=0}^{a'-1}\lambda^k,\quad W_b=\sum_{i=0}^{b'-1}\lambda^i
$$

$$
J(c)=\frac{\displaystyle\sum_{i=1}^{b'}\lambda^{i-1}\,v_i\,\lVert \mathbf x_{c-i}-\mathbf x_{h_{-i}}\rVert}{\displaystyle\sum_{i=1}^{b'}\lambda^{i-1}\,v_i}
$$

donde $v_i = 1$ si el beat $c-i$ existe dentro de la canción de $c$ y $v_i = 0$ si no. Con los valores de *Drift* ($a=2$, $b=4$) se cumple $W_a = 1.75$ y $W_b = 2.73$, así que el pasado pesa $2.73/(1.75+2.73) \approx 61\%$ de la puntuación.

### 1.3 Guiado y elección

Los costes de guiado se miden en unidades de "puntuación típica de un candidato" en ese corte:

$$
S'_q(c)=S_q(c)+\tilde S_q\Big[\mu\,C_{\rm mom}(c)+\alpha\big(C_{\rm anc}(c)+C_{\rm teth}(c)\big)+\pi\,C_{\rm pal}(c)+\kappa\,C_{\rm key}(c)\Big]
$$

Después `pick` elige entre los `variety` mejores con probabilidad proporcional a $\exp\!\big(-(S'-S'_{\min})/T\big)$, con $T = 0.1$ fijo (`TEMPERATURE`).

### 1.4 Cinco límites del diseño actual

1. **El groove deforma la regla.** El bloque percusivo se añade a las coordenadas con una escala fija por la cuota $\gamma = 0.25$. Cambiar $\gamma$ cambia la regla con la que se mide todo, y obliga a reconstruir el `Corpus` y sus índices.
2. **Los costes de guiado no están en la misma escala.** Casi todos van de 0 a 1, pero $C_{\rm key}$ llega a 6 (§3), así que $\kappa = 1$ pesa hasta seis veces más que $\mu = 1$.
3. **La variedad depende de la escala.** $T = 0.1$ está en unidades del espacio, mientras que los costes de guiado ya se miden en unidades de $\tilde S_q$.
4. **La longitud de las piezas se controla con cinco opciones** (`every`, `min_piece`, `max_piece`, `threshold`, `CARRY_LIMIT`) que se influyen entre sí.
5. **La búsqueda es voraz.** Cada salto es el mejor en su corte, sin mirar los saltos que vienen después. Solo los *journeys* planifican hacia delante.

---

## 2. Idea 1: costes separados medidos con una regla fija &nbsp; **[medido]**

### 2.1 Definición

Se puntúan por separado el **sonido** (coordenadas del espacio, sin el bloque percusivo) y el **groove** (las 23 columnas percusivas estandarizadas). Cada una usa el mismo funcional $S_q$ de §1.2, sustituyendo $\mathbf x$ por $\mathbf x^{\rm snd}$ o por $\mathbf z$:

$$
S_q(c)=\hat S^{\rm snd}_q(c)+w\,\hat S^{\rm grv}_q(c),
\qquad
\hat S^{(\cdot)}=\frac{S^{(\cdot)}}{\rho_{(\cdot)}}
$$

$\rho_{\rm snd}$ y $\rho_{\rm grv}$ son la **mediana de la distancia entre dos beats audibles al azar** en cada métrica. Son constantes de la biblioteca y se calculan una vez por espacio. Dividir por ellas fija la regla: $w$ pasa a ser "cuánto importa el groove respecto al sonido" ($w = 1$: igual), con independencia de cuántas dimensiones tenga cada bloque o de cómo estén escaladas.

### 2.2 Por qué da casi el mismo ranking que la puntuación actual

Hoy el groove entra en las coordenadas con la escala $w_0=\sqrt{\gamma V_x/V_z}$, donde $V_x$ es la varianza total de las coordenadas del espacio sobre los beats audibles y $V_z = 23$ (las 23 columnas estandarizadas). La distancia entre dos beats es entonces $\sqrt{a^2+b^2}$ con $a=\lVert\Delta\mathbf x^{\rm snd}\rVert$ y $b=w_0\lVert\Delta\mathbf z\rVert$. Separar los costes la cambia por $a+b$. Para cualquier par de números no negativos:

$$
\tfrac{1}{\sqrt2}\,(a+b)\;\le\;\sqrt{a^2+b^2}\;\le\;a+b
$$

Como $S_q$ es una media ponderada con pesos positivos de estas distancias por beat, la misma desigualdad vale para toda la puntuación: las dos versiones difieren como mucho en un factor $\sqrt2$. Eso explica lo medido en §16.7 (parte 2): sobre 2 000 cortes al azar, la correlación de Spearman entre ambas puntuaciones tiene mediana $0.967$, eligen el mismo mejor salto en el $78\%$ de los cortes y comparten el $81\%$ de los tres mejores.

**Equivalencia con los ajustes actuales.** La puntuación actual con cuota $\gamma$ equivale (salvo el factor global $\rho_{\rm snd}$) a

$$
w_\star = w_0\,\frac{\rho_{\rm grv}}{\rho_{\rm snd}}
$$

Una receta guardada con `groove` $=\gamma$ se importa con ese $w$.

### 2.3 Qué se gana

- Cambiar $w$ **no cambia la regla**, así que no hay que reconstruir nada.
- Cada coste promediado a lo largo de un walk es un indicador por sí mismo. Se puede medir, por ejemplo, cuánto se rompe el groove en las costuras con independencia del sonido.
- El groove deja de ser un ajuste especial y pasa a ser un peso más, de intención y no de calidad. En §16.7 se midió que subir $w$ mejora el groove en el corte (la costura percusiva baja de 54 a 24 al pasar de cuota 0 a 1) y empeora algo el sonido (de 37 a 45).

### 2.4 Cómo se buscan los candidatos

Con costes separados, los 60 candidatos se pueden buscar **solo con el sonido** (un índice fijo para cualquier $w$). Funciona mientras el groove no pese mucho. Medido en §16.7 (parte 2), con 60 candidatos buscados solo por sonido:

| $w$ | ¿Está entre ellos el mejor salto? (solo sonido) | ¿Y buscando en coordenadas conjuntas? | Puntuación perdida, mediana | Puntuación perdida, percentil 90 |
|---|---|---|---|---|
| 0.5 | 93 % | 98 % | 0 % | 0 % |
| 1 | 82 % | 97 % | 0 % | 1.4 % |
| 2 | 60 % | 90 % | 0 % | 4.6 % |
| 4 | 37 % | 74 % | 1.6 % | 8.4 % |

Regla propuesta: con $w \le 1$ se busca solo por sonido. Con $w > 1$ se une una segunda búsqueda sobre el bloque percusivo:

$$
\mathcal C(q)=\mathcal N^{\rm snd}_{K}(q)\;\cup\;\mathcal N^{\rm grv}_{K'}(q),
\qquad K'=0 \ (w\le1),\quad K'=K \ (w\ge2),\quad \text{interpolando en medio}
$$

La interpolación de $K'$ es provisional y se fija con la misma tabla de recall. Mantener $K=60$: en §16.7 pasar de 20 a 240 candidatos no cambió ninguna medida de calidad, así que subirlo a 120–200 solo añade coste.

---

## 3. Idea 2: todos los costes de guiado en $[0,1]$ &nbsp; **[propuesto]**

Para que las intensidades $\mu,\alpha,\pi,\kappa,\beta \in [0,1]$ signifiquen lo mismo ("a lo sumo, un candidato típico más caro"), cada coste debe moverse entre 0 y 1.

| Coste | Definición | 0 cuando… | 1 cuando… |
|---|---|---|---|
| Momentum $\hat C_{\rm mom}$ | $\dfrac{1-\cos\theta}{2}$, con $\cos\theta=\dfrac{\mathbf h\cdot\boldsymbol\Delta_c}{\lVert\mathbf h\rVert\,\lVert\boldsymbol\Delta_c\rVert}$ | sigue en la misma dirección | da media vuelta |
| Ancla $\hat C_{\rm anc}$ | $\tfrac12\,\mathrm{clip}\!\big(d_{\mathcal A}(\bar{\mathbf y}_c)/\sigma_{\mathcal A},\,0,\,2\big)$ | aterriza en el ancla | está a $\ge 2\sigma_{\mathcal A}$ |
| Atadura $\hat C_{\rm teth}$ | $\mathrm{clip}\!\big((R(r_c)-\mathrm{med}\,R)/0.5,\,0,\,1\big)$ | volver al ancla es tan fácil como suele | volver es $\ge 0.5$ peor que lo usual |
| Paleta $\hat C_{\rm pal}$ | $\omega\,\dfrac{\#\{k<8:\ q_{c+k}\ \text{no visitado}\}}{\#\{k<8:\ q_{c+k}\ \text{válido}\}}$ | los 8 beats siguientes están en estados ya tocados | todos entran en estados nuevos |
| Tonalidad $\hat C_{\rm key}$ | ver abajo | misma tonalidad o vecina, y estable | tonalidad lejana y clara, o que no se sostiene |
| Longitud $\hat C_{\rm len}$ | $\dfrac{\log^2(\ell/L)}{\log^2 2}$ | $\ell = L$ | $\ell = L/2$ o $\ell = 2L$ |

Notas:

- **Momentum.** $\mathbf h=\bar{\mathbf x}_{\rm actual}-\bar{\mathbf x}_{\rm anterior}$ es el rumbo entre centroides de piezas y $\boldsymbol\Delta_c=\bar{\mathbf y}_c-\bar{\mathbf x}_{\rm actual}$ es el paso hacia los 4 beats siguientes del candidato. Se calcula en las coordenadas completas, no en una proyección 3D. Con costes separados (§2) debe calcularse en las **coordenadas de sonido**, sin el groove.
- **Paleta.** $\omega=1$ una vez que el walk ha tocado tantos estados como una canción típica del espacio (`song_states`), y $0$ antes.
- **Tonalidad.** Hoy $C_{\rm key}=\max(d-1,0)\,c_c+\dfrac{\max(m-h_c,0)}{m}\in[0,6]$, con $d\in[0,6]$ los pasos en el círculo de quintas entre la tonalidad de la pieza y la del aterrizaje, $c_c\in[0,1]$ la claridad de esa tonalidad, $h_c$ cuánto se sostiene y $m$ la pieza más corta. Es la causa del límite 2 de §1.4. Se propone una versión que satura a tres pasos de más (a partir de ahí, "lejana" es "lejana"):

$$
\hat C_{\rm key}=\frac12\left[\frac{\min\!\big(\max(d-1,0),\,3\big)}{3}\,c_c+\frac{\max(m-h_c,0)}{m}\right]\in[0,1]
$$

La alternativa más sencilla y fiel es dividir el coste actual entre 6. El valor de saturación (3) se calibra con el árbitro de tonalidad de §16.7.

**Importar recetas antiguas.** Una modulación a un paso de más con claridad $c$ cuesta hoy $\kappa\,c$ y con la versión saturada $\kappa'\,c/6$. Igualarlos da $\kappa' = \min(1, 6\kappa)$. Al cambiar la semántica hay que subir `RECIPE_VERSION` a 2 y convertir en la importación.

Con todos los costes en $[0,1]$, la puntuación guiada se escribe

$$
S'_q(c)=S_q(c)+\tilde S_q\sum_{j}\theta_j\,\hat C_j(c),\qquad \theta_j\in[0,1]
$$

y cada término suma, como mucho, una puntuación típica de candidato.

---

## 4. Idea 3: una longitud objetivo $L$ en lugar de cinco opciones &nbsp; **[medido]**

### 4.1 Planteamiento

Sea $\ell_q$ la duración, en segundos, de la pieza que empezó en $s$ y terminaría con un corte tras $q$. Se prueban **todos los cortes** cuya pieza dura entre $L/2$ y $2L$ (una pieza prueba unos veinte cortes). Cada corte aporta sus candidatos, así que la unidad que se compara es el **par (corte, salto)**. Se elige el par de menor coste

$$
J(q,c)=S'_q(c)\;+\;\beta\,\tilde S_q\,\hat C_{\rm len}(\ell_q),
\qquad
\hat C_{\rm len}(\ell)=\frac{\log^2(\ell/L)}{\log^2 2}\in[0,1]
$$

Esto sustituye a `every`, `min_piece`, `max_piece`, `threshold` y `CARRY_LIMIT`. Ya no hace falta "continuar" tras una ventana mala (`carry`): todos los cortes de la ventana compiten a la vez.

El término de longitud depende solo del corte y no del candidato, así que **solo discrimina entre cortes**. Por eso la comparación es entre pares. Además, $\tilde S_q$ cambia de un corte a otro, y hay dos formas de comparar puntuaciones entre cortes:

- **Absoluta** (la medida en el spike): se comparan los $S'_q(c)$ tal cual. Favorece los puntos donde cualquier salto es barato.
- **Relativa**: se comparan $S'_q(c)/\tilde S_q$. Favorece los cortes cuyo mejor candidato destaca frente a sus alternativas.

La versión medida es la absoluta. La relativa es una variante a probar.

### 4.2 Conversión con el spike

El spike usó $\beta_s\,\tilde S\log^2(\ell/L)$, sin normalizar. Como $\log^2 2 \approx 0.48$, la equivalencia es $\beta = 0.48\,\beta_s$. Así, $\beta_s = 1$ corresponde a $\beta = 0.48$ y $\beta_s = 0.3$ a $\beta = 0.14$.

### 4.3 Qué se midió (§16.7, parte 3, comprobación con 80 paseos de 90 s)

| Ajuste | Costura (percentil) | Pieza, mediana (rango intercuartílico) |
|---|---|---|
| `walk.py` Drift | 35.2 | 4.1 s (2.4–6.0) |
| Drift-like, $L=4.3$ s, $\beta_s=1$ | 37.6 | 4.3 s (3.9–4.7) |
| Drift-like, $\beta_s=0.3$ | 36.3 | 4.4 s (3.7–5.2) |
| Drift-like, $\beta=0$ (solo límites $L/2$–$2L$) | **34.5** | 5.0 s (3.2–7.1) |
| `walk.py` Patchwork, look back 2 | 41.2 | 1.9 s (1.6–2.1) |
| Patchwork-like, $L=1.9$ s, $\beta_s=1$ | 35.0 | 1.9 s (1.7–2.1) |
| Patchwork-like, $\beta_s=0.3$ | 34.2 | 1.9 s (1.6–2.3) |
| Patchwork-like, $\beta=0$ | **29.2** | 2.2 s (1.3–3.1) |

Conclusiones:

- **Una sola cifra en segundos basta**: la mediana de las piezas cae sobre $L$ (4.3 y 1.9 s).
- **El coste de longitud no mejora las costuras**: las empeora ($\beta_s = 1$) o las deja igual. Con $\beta=0$ las costuras son tan buenas como las actuales o mejores, y las piezas varían tanto como hoy.
- Por tanto, **$\beta = 0$ por defecto**, y el coste como ajuste opcional de *regularidad* para walks que quieran piezas constantes (un DJ).

### 4.4 El sesgo de +15 % y su posible corrección &nbsp; **[propuesto]**

Con $\beta = 0$ la mediana queda sobre un 15 % por encima de $L$ (5.0/4.3 y 2.2/1.9, ambos $\approx 1.16$). Se explica porque la ventana $[L/2,\,2L]$ contiene más cortes por encima de $L$ que por debajo. Si la elección fuera uniforme sobre la ventana, la mediana sería $(L/2+2L)/2 = 1.25\,L$, y lo observado queda algo por debajo porque la puntuación no es uniforme. Una ventana simétrica en escala lineal debería centrarla:

$$
\ell_q\in\big[L(1-\delta),\,L(1+\delta)\big],\qquad \delta=\tfrac12
$$

Se probará la ventana $[L/2,\,3L/2]$ frente a la actual y se comprobará que la mediana se acerca a $L$ sin empeorar la costura.

### 4.5 Valores de $L$

El spike fija $L = 4.3$ s para *Drift* y $L = 1.9$ s para *Patchwork* (son las medianas de sus piezas actuales). Para *Collage*, *Wander* y *DJ*, $L$ se toma de la mediana de sus piezas en `walk.py`; falta medirla.

---

## 5. Idea 4: variedad con temperatura relativa &nbsp; **[medido]**

Hoy `pick` elige entre las `variety` mejores con $T = 0.1$ en unidades del espacio. Se propone expresarla en la misma unidad que el guiado:

$$
P(c_j)\;\propto\;\exp\!\left(-\frac{S'_q(c_j)-S'_{(1)}}{T\,\tilde S_q}\right),\qquad j=1,\dots,\texttt{variety}
$$

con $T$ adimensional y $S'_{(1)}$ la mejor puntuación. Así la variedad se comporta igual en cualquier biblioteca o espacio. Para conservar el comportamiento actual, $T$ se calibra en la biblioteca de desarrollo hasta reproducirlo.

Qué dice el spike: subir $T$ **empeora las costuras** (37.6 → 41.4 con $T=0.03$ → 47.8 con $T=0.1$) y no aumenta ni las canciones por minuto ni los estados de sonido, porque ya los fijan `no_repeat` y `variety` $= 3$. En la escucha se prefirió el walk con `variety` 3 porque "deriva por más tipos de música". La recomendación es **mantener `variety` (top-$v$), cambiar solo la unidad** y usar $T>0$ únicamente para *re-rolls* (otro destino desde el mismo punto), con un valor pequeño ($T\approx 0.03$).

---

## 6. Idea 5: planificar con *beam* de horizonte deslizante &nbsp; **[medido]**

### 6.1 Planteamiento

Un walk voraz puede meterse en una esquina: un buen salto hacia una canción de la que todas las salidas son malas. En síntesis concatenativa se resuelve minimizando la suma de costes de **selección** y de **unión** sobre toda la secuencia con Viterbi (Hunt y Black 1996; Schwarz 2007). Un walk libre no tiene destino ni final, así que no se puede optimizar una secuencia completa, pero sí buscar las $K$ próximas piezas y quedarse con la primera (horizonte deslizante).

En cada paso:

1. De la pieza actual se toman los $b$ mejores pares (corte, salto) según $J$.
2. De cada uno se toman los $b$ mejores de la pieza siguiente, y así hasta $K$ niveles.
3. En cada nivel se conservan las $B$ rutas de menor coste medio.
4. Se ejecuta **solo el primer paso** de la mejor ruta, y se vuelve a empezar desde donde aterriza.

$$
C_{\rm ruta}=\frac1K\sum_{k=1}^{K}J_k
$$

Parámetros del spike: $K=3$, $B=4$, $b=4$.

### 6.2 Modelo de coste

Una expansión es el cálculo de los candidatos de una pieza. El nivel 1 hace una, y cada nivel siguiente hace $B$. Con $B \le b$:

$$
N_{\rm exp}=1+B\,(K-1)
$$

y el tiempo de planificación es aproximadamente $N_{\rm exp}$ veces el del walk voraz. En *Drift-like* (voraz: 0.6 s por 90 s de walk) predice $K=2$: 3.0 s, $K=3$: 5.4 s, $K=4$: 7.8 s, frente a los 2.7, 6 y 9 s medidos. Más allá de $K=3$ no mejora la calidad.

### 6.3 Resultados (§16.7, parte 3)

| Ajuste | Costura | Percentil 90 | Estados de sonido | Canciones/min | Plan (s) |
|---|---|---|---|---|---|
| Drift-like, voraz | 37.6 | 73.3 | 18.9 | 13.5 | 0.6 |
| Drift-like, beam $K=3$ | 29.2 | 61.5 | 17.0 | 12.9 | 6 |
| Drift-like, beam $K=3$, $\beta_s=0.3$ | 28.4 | 60.9 | 15.7 | 12.3 | 6 |
| Patchwork-like, voraz | 34.3 | 72.2 | 19.7 | 26.7 | 0.6 |
| Patchwork-like, beam $K=3$ | 24.9 | 56.2 | 13.9 | 23.2 | 8.5 |
| Patchwork-like, beam $K=3$, $\beta_s=0.3$ | 23.8 | 50.4 | 8.8 | 19.8 | 8.5 |

### 6.4 Lo que dijo el oído (15 pares a ciegas, 60 s cada uno)

| Comparación | Preferido |
|---|---|
| Drift de `walk.py` frente al beam Drift-like | Drift 4, beam 1 |
| Patchwork de `walk.py` frente al beam Patchwork-like | beam 3, Patchwork 1, sin diferencia 1 |

Las diferencias se percibieron pequeñas. Con costuras ya "de canción" (Drift, percentiles 30–50), la costura más baja se prefirió solo 5 de 14 veces. Lo que sí se oyó es que **el beam estrecha el walk**: del *Bachelorette* de Björk un walk pasó a ocho canciones seguidas de Summoning con 2 estados de sonido (costura 19, la más suave de todas, y no gustó).

### 6.5 Recomendación

- **Opción de los walks de piezas cortas** (*Collage*, *Patchwork*), donde sus costuras (40–71) son ásperas y el estrechamiento se oye como coherencia.
- **No para piezas largas** (*Drift*, *DJ*), salvo con un coste contra el estrechamiento. Se propone probar el inverso de la paleta, un coste por volver a estados tocados hace poco:

$$
\hat C_{\rm div}(c)=\frac{\#\{k<8:\ q_{c+k}\in\mathcal V_{30\,\rm s}\}}{\#\{k<8:\ q_{c+k}\ \text{válido}\}}
$$

con $\mathcal V_{30\,\rm s}$ los estados tocados en los últimos 30 s (el valor de 30 s es una suposición a calibrar).
- El coste de ruta con la **media** premia rutas con una unión mala compensada por otras buenas. Los *journeys* usan el **peor** empalme. Hay que probar la variante $\max_k J_k$, que debería bajar el percentil 90.

---

## 7. Idea 6: métrica por bloques con presets &nbsp; **[propuesto]**

### 7.1 La idea

Las Ideas 1 y 2 separan el sonido y el groove. La Idea 6 generaliza: se puede puntuar cada salto con **cualquier combinación de las medidas** y ponderar a mano qué debe conservar el walk (el ritmo, la armonía, el timbre…) mientras lo demás cambia.

Las 24 medidas ya están agrupadas en 9 **bloques** en `embedding/measures.py` (los que usa `space_weights`). Se ponderan los bloques y no las 24 medidas por separado, para respetar el reparto de varianza que ya existe:

| Bloque | Columnas | Contenido |
|---|---|---|
| `spectrum` | 64 | forma espectral |
| `harmony` | 13 | croma (12) y cambio armónico |
| `pitch` | 84 | notas en siete octavas |
| `bass` | 12 | graves plegados a una octava |
| `timbre` | 19 | MFCC sin $c_0$ |
| `dynamics` | 8 | volumen, brillo, ruido, actividad rítmica y sus cuatro variaciones |
| `register` | 2 | registro y dispersión de las notas |
| `percussion` | 23 | groove (8), timbre percusivo (12) y 3 escalares |
| `modulation` | 32 | espectro de modulación (30), profundidad y tasa |

Suman 257 columnas. Si hace falta un peso distinto para una medida dentro de un bloque (por ejemplo, solo el brillo dentro de `dynamics`), se aplica como peso de columna antes de la reducción.

### 7.2 La puntuación

$$
S_q(c)=\sum_{b\in\mathcal B}w_b\,\hat S^{(b)}_q(c),
\qquad
\hat S^{(b)}=\frac{S^{(b)}}{\rho_b},
\qquad
\sum_b w_b=1
$$

$S^{(b)}$ es el funcional de §1.2 aplicado a las coordenadas $\mathbf z^{(b)}$ del bloque (columnas estandarizadas, reducidas por PCA a $r_b$ dimensiones). $\rho_b$ es la mediana de la distancia entre dos beats audibles al azar en ese bloque, y normalizar $\sum_b w_b = 1$ evita que $\tilde S_q$ y los umbrales cambien de escala al cambiar de preset. La Idea 1 es el caso de dos grupos: sonido y groove.

Normalizar cada bloque por su $\rho_b$ importa. En un bloque de muchas dimensiones las distancias se concentran (todas se parecen más), de modo que a igual peso un bloque grande discrimina menos. Una variante más robusta es sustituir $d/\rho_b$ por el **percentil** de la distancia, $u_b=F_b(d)\in[0,1]$, con $F_b$ la función de distribución empírica de las distancias entre beats al azar.

### 7.3 Búsqueda de candidatos

Indexar las 257 columnas con las 4 partes de cada descriptor (1 028 dimensiones) ocuparía unos **1.2 GB por índice** en la biblioteca de desarrollo (frente a las decenas de MB de hoy: el comentario de `KEEP_INDEXES` da unos 40 MB por cada 150 000 beats, algo más con el bloque percusivo dentro de las coordenadas). Se propone un índice **por bloque**:

- Cada bloque con más de 12 columnas se reduce a $r_b = 12$. El total son $\sum_b r_b \approx 94$ columnas, unos 114 MB para las coordenadas de 302 212 beats.
- El descriptor de ventana es el de `matching.descriptors` (medias de hasta 4 subventanas con sumas prefijas), pero sobre $\mathbf z^{(b)}$. Con $r_b=12$ son $4\times 12$ valores por ventana, unos **58 MB por bloque y por cubo de longitud**. Solo se construyen los bloques con $w_b>0$.
- Los candidatos son la unión de los vecinos de cada bloque activo, repartiendo $K$ según el peso:

$$
\mathcal C(q)=\bigcup_{b:\ w_b>0}\mathcal N^{(b)}_{K_b}(q),
\qquad K_b=\max\!\Big(20,\ \Big\lceil K\,\frac{w_b}{\sum_j w_j}\Big\rceil\Big)
$$

Después se puntúan exactamente con $S_q$ completa. Se elige el mínimo de 20 por la evidencia de §16.7: de 20 a 240 candidatos las medidas no cambian.

Ni la unión ni el índice por bloque garantizan encontrar el mejor salto: lo que se mide es el **recall**, con la misma tabla que en §2.4, usando como referencia una puntuación exacta sobre un conjunto amplio de ventanas por corte. El borrador anterior hablaba de "100 % de recall"; no se sostiene, porque la búsqueda sigue siendo aproximada.

### 7.4 Presets

Pesos relativos por bloque (se normalizan a $\sum_b w_b=1$ al usarlos). Son un punto de partida para ajustar de oído:

| Preset | `spectrum` | `harmony` | `pitch` | `bass` | `timbre` | `dynamics` | `register` | `percussion` | `modulation` |
|---|---|---|---|---|---|---|---|---|---|
| **Rhythm Lock** | 0.1 | 0.1 | | | | 0.3 | | 1 | |
| **Harmonic Lock** | | 0.5 | 0.3 | 0.2 | | | 0.1 | | |
| **Timbral Drift** | 0.5 | | | | 0.5 | 0.2 | | | |
| **Dynamic Pulse** | | | | | | 0.6 | | 0.3 | 0.3 |
| **Full Spectrum** | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

Dos decisiones de diseño:

- **Suelo de sonido en los *locks*.** Sin ningún peso de sonido, *Rhythm Lock* empareja los ritmos y deja libres el timbre y la armonía, y los empalmes suenan absurdos. Un 0.1 en `spectrum` y `harmony` mantiene los saltos musicales.
- **Reparto en el *Harmonic Lock*.** `harmony`, `pitch` y `bass` salen de las mismas notas. Dar 1 a los tres contaría la armonía tres veces, así que comparten un único peso.

### 7.5 Qué no cambia

La métrica sustituye solo a $S_q$. La paleta, la atadura, los *journeys*, las partes de los song walks y la tonalidad siguen usando el **espacio ajustado** (sus estados, regiones, `pitch_classes`). Así los presets son ajustes de la puntuación y no un espacio nuevo por preset.

Los presets *Rhythm Lock* y *Dynamic Pulse* cargan el peso en bloques que no son sonido. Es justo donde buscar solo por sonido tiene el peor recall (§2.4), y por eso la búsqueda es por bloque.

---

## 8. Idea 7: cómo agregar los costes ($L_1$, $L_2$, TOPSIS) &nbsp; **[propuesto]**

### 8.1 Qué alcanza una suma ponderada

Una suma ponderada de costes solo alcanza los puntos "soportados" del frente de Pareto, los que están en su envolvente convexa. Un candidato en una concavidad no sale elegido con ningún peso (Miettinen 1999). Una norma $L_p$ con $p>1$, o la de Chebyshev $\max_i w_i z_i$, sí puede alcanzarlos:

$$
A_p(\mathbf z)=\Big(\sum_i (w_i z_i)^p\Big)^{1/p}
$$

Con 60 candidatos discretos el efecto práctico es pequeño. Es un motivo legítimo para probar $L_p$, pero no urgente.

### 8.2 El problema de $L_2$ con las unidades actuales

Los costes de guiado son fracciones de $\tilde S_q$. Sea un candidato típico ($S=\tilde S_q$) con un coste de guiado $\varepsilon=\theta\,\hat C$ en una dimensión. Sumando, $S'=\tilde S_q(1+\varepsilon)$. Con $L_2$,

$$
D=\tilde S_q\sqrt{1+\varepsilon^2}\;\approx\;\tilde S_q\Big(1+\frac{\varepsilon^2}{2}\Big)
$$

| $\varepsilon$ | Aumento con suma | Aumento con $L_2$ |
|---|---|---|
| 0.2 | 0.200 | 0.020 |
| 0.5 | 0.500 | 0.118 |
| 1.0 | 1.000 | 0.414 |

(en unidades de $\tilde S_q$). Con $L_2$ los guiados de intensidad media o baja casi no cambian el ranking: con $\varepsilon=0.5$ pesan unas **cuatro veces menos** y con $\varepsilon=0.2$ unas diez veces menos. Las intensidades $\mu,\alpha,\pi,\kappa$ de las recetas y presets dejarían de significar lo que significan, y habría que recalibrarlas todas. El argumento del borrador ("evita defectos en una sola dimensión") es cierto, pero a costa de esto.

### 8.3 Alternativa: penalización convexa por criterio

Mantiene la suma (y la escala de las intensidades) y castiga más los costes altos:

$$
S'_q(c)=S_q(c)+\tilde S_q\sum_j\theta_j\,\phi(\hat C_j),\qquad
\phi(x)=\frac{x+\gamma x^2}{1+\gamma}\in[0,1]
$$

Con $\gamma=0.5$: $\phi(0.2)=0.15$, $\phi(0.5)=0.42$, $\phi(1)=1$. Es casi lineal para costes pequeños y más severa que la suma pura en los grandes. También sirve un **veto**: descartar los candidatos con algún $\hat C_j$ por encima de un máximo, que es lo que hace hoy la regla de mantener la tonalidad al cortar antes de que se rompa.

### 8.4 TOPSIS: no recomendado

TOPSIS ordena por $C^*=D^-/(D^++D^-)$, la cercanía relativa a la solución ideal y a la peor del conjunto de candidatos. No encaja aquí por cinco razones:

1. **Inversión de ranking.** La puntuación de $c$ depende de los demás candidatos: añadir o quitar uno cambia el orden de los otros dos (efecto conocido de TOPSIS; Hwang y Yoon 1981).
2. **El "peor" no es significativo.** Los 60 candidatos son los más cercanos por construcción, de modo que su peor puntuación no representa un mal salto de verdad.
3. **Se pierde la escala absoluta.** El beam (§6), la comparación entre cortes (§4) y el coste de ruta de los journeys necesitan puntuaciones en unidades comunes entre cortes. $C^*\in[0,1]$ es relativa a cada corte.
4. **Cambia el sentido de `pick`.** $C^*$ es mejor cuanto mayor, y la temperatura de §5 se define sobre diferencias de coste.
5. **El borrador era inconsistente.** $D^+$ usaba la escala $\tilde S_q$ y la pesaba con $\mu,\alpha,\dots$, mientras $D^-$ usaba $w_i^2$ sin esa escala.

Si se quiere, puede servir solo como ordenación para mostrar en la interfaz.

### 8.5 Experimento (E2 en §12)

Sobre 2 000 cortes al azar (como en §16.7, parte 2) se comparan suma, $L_2$, $L_3$ y la penalización convexa: correlación de Spearman con la suma, mejor salto en común y, sobre 200 walks, el percentil 90 de la costura. Una alternativa solo merece pasar a la implementación si baja el percentil 90 **sin** subir la mediana de la costura y sin hacer inútiles los controles de guiado.

---

## 9. Idea 8: árbitro absoluto por percentiles &nbsp; **[medido]**

### 9.1 Definición

Para juzgar una transición en una escala que no dependa del espacio, la costura de un walk se mide como percentil entre los pasos naturales de las canciones. En un corte entre el último beat tocado $t$ y el primero de la pieza siguiente $t+1$:

$$
\delta_t=\lVert\mathbf x_{t+1}-\mathbf x_t\rVert,
\qquad
\Delta_t=\Big\lVert\frac1w\sum_{k=1}^{w}\mathbf x_{t+k}-\frac1w\sum_{k=0}^{w-1}\mathbf x_{t-k}\Big\rVert\quad(w=4)
$$

$\delta_t$ es el salto de un beat a otro, y $\Delta_t$ la diferencia entre las medias de $w$ beats a cada lado. El percentil de un valor $v$ entre los $N$ valores $v_i$ de la misma magnitud en pasos consecutivos **dentro de las canciones** es

$$
P_{\rm ref}(v)=\frac{100}{N}\Big(\#\{i:\ v_i<v\}+\tfrac12\,\#\{i:\ v_i=v\}\Big)
$$

Un 50 es un cambio tan ordinario como el que hace una canción de un beat al siguiente, y un 99 es un golpe.

### 9.2 Aplicarlo a la costura, no a $S_q$

$S_q$ vale 0 cuando el walk continúa en su canción, porque compara el futuro del walk con lo que habría seguido. $\delta_t$ y $\Delta_t$ no valen 0 cuando una canción suena sin saltos, y por eso tienen una escala natural. El borrador aplicaba $P_{\rm ref}$ a "los pasos de $S$": no es comparable. Se calcula siempre sobre $\delta_t$ y $\Delta_t$. También se puede por bloque, $\delta^{(b)}_t$, y así saber qué bloque rompe un walk (sonido, groove, tonalidad).

### 9.3 Lo medido y su límite

| Walk de 90 s | Costura (percentil) |
|---|---|
| Saltos al azar | 98 |
| Drift | 34 |
| Patchwork | 52 |

El árbitro distingue con claridad un walk bueno de uno malo, pero **deja de coincidir con el oído** cuando las costuras ya son de canción: en los 14 pares decididos, el walk de costura más baja se prefirió solo 5 veces. Se usa como diagnóstico y como suelo ("no peor que ≈ 50"), no como objetivo a minimizar.

---

## 10. Idea 9: duración de la transición según lo percusivo &nbsp; **[medido en parte]**

### 10.1 Qué hay ya (§16.9)

Cuando dos canciones tienen un tramo **paralelo** (el candidato corre junto a lo que habría sonado), se puede cambiar con una mezcla larga alineada a los beats en lugar de un corte de 40 ms. Un salto tras $q$ a $c$ tiene un paralelo de $L_\parallel$ beats si

$$
\lVert\mathbf x_{c+k}-\mathbf x_{q+1+k}\rVert\le\tau\quad(k=0,\dots,L_\parallel-1)
$$

con un beat perdido permitido (la racha acaba con dos fallos seguidos) y $\tau$ el percentil 50 de los pasos entre beats consecutivos de una canción (1.82 en el espacio `all`). Con eso, en 5 walks de 60 s, 19 de 20 saltos encontraron un paralelo de al menos 4 beats (mediana 7 beats, 3.1 s; el más largo, 6.8 s), exigiendo además que las duraciones de los beats de ambas canciones difieran menos de un 15 %.

La escucha a ciegas dio 2–2 y **dividida por la música**. La mezcla larga se prefirió en las piezas de armonía, voces y sonido sostenido, y el corte en las percusivas (Meshuggah: "suavizar suena antinatural"), porque dos baterías sonando a la vez se corrigen mal (los beats solo están alineados de media y los tiempos detectados no son exactos al ataque).

### 10.2 Propuesta: una fórmula

La duración de la transición debe ser larga donde hay poca percusión y un corte donde hay mucha. Sea $s$ la cuota percusiva media (`p_share`, entre 0 y 1) del paralelo en **las dos** canciones, tomando el máximo de las dos:

$$
s=\max(\bar s_{\rm sale},\,\bar s_{\rm entra}),
\qquad
f=\mathrm{clip}\!\left(\frac{s_{\rm hi}-s}{s_{\rm hi}-s_{\rm lo}},\,0,\,1\right),
\qquad
T_{\rm cf}=\max\!\big(40\ {\rm ms},\ f\,T_\parallel\big)
$$

con $T_\parallel$ la duración del paralelo. Con $f=0$ se corta (40 ms) y con $f=1$ se mezcla durante todo el paralelo.

**Pendiente:** el borrador proponía $s_{\rm lo}=0.30$ y $s_{\rm hi}=0.40$ sin medida detrás. Hay que calibrarlos con la distribución de `p_share` en la biblioteca (por ejemplo, percentiles 50 y 75) y comprobarlos con los pares de §16.9: los dos primeros (Ashby, Lemon Twigs) deben salir con $f$ alto, y los de Meshuggah con $f=0$.

### 10.3 Precaución

El 62 % de los paralelos de 8 beats a mediana de paso van al mismo artista. Un walk que se apoye en mezclas largas se estrecha, y necesita las barreras de §16.7: `no_repeat` y, posiblemente, una barrera por artista.

---

## 11. Idea 10: vista 3D del espacio de decisión &nbsp; **[propuesto]**

Cada candidato de un corte tiene un **vector de criterios** $\mathbf z\in\mathbb R^{M}_{\ge0}$ con sus costes normalizados (sonido, groove, momentum, ancla, atadura, paleta, tonalidad, longitud; $M\approx 8$). El origen es la transición perfecta. Se propone dibujarlo en 3D con `pygfx` como herramienta de diagnóstico.

### 11.1 Proyección fija y sin centrar

Sea $Z\in\mathbb R^{n\times M}$ una muestra de $n$ candidatos de la biblioteca. Se usa la SVD **sin restar la media**:

$$
Z=U\Sigma V^\top,\qquad W=V_{[:,1:3]},\qquad \mathbf y=\mathbf z\,W
$$

Con una PCA centrada el ideal $\mathbf 0$ no iría al origen. Propiedades:

- El origen $(0,0,0)$ es el ideal, siempre.
- $\lVert\mathbf y\rVert\le\lVert\mathbf z\rVert$: la proyección nunca exagera una distancia. Por eso el orden en 3D puede diferir del real. El **residuo** $e=\sqrt{\lVert\mathbf z\rVert^2-\lVert\mathbf y\rVert^2}$ se muestra, por ejemplo, con el tamaño del punto, y la fracción explicada, $\sum_{i\le3}\sigma_i^2/\sum_i\sigma_i^2$, en el panel.
- Como $Z\ge0$, el primer vector singular es no negativo (Perron–Frobenius): el primer eje es "mala unión en general". El significado de los otros dos se lee en las cargas de $W$ y no se supone de antemano, como hacía el borrador ("PC2 = navegación", "PC3 = estabilidad armónica").
- Proyectar cuesta $3M\approx 24$ productos por punto.

### 11.2 Las dos vistas

- **A. Calidad del walk en el tiempo.** Los saltos ejecutados, como línea 3D. Las uniones suaves se agrupan cerca del origen, y las modulaciones forzadas o los giros del ancla salen como radios largos.
- **B. Candidatos y frontera de Pareto.** Los $K = 60$ candidatos de un corte alrededor del origen, con la frontera de Pareto marcada. **La frontera se calcula en las $M$ dimensiones**, no en 3D: un punto no dominado en 3D puede estar dominado en $M$. Un candidato $c$ está dominado si existe $c'$ con $z_{c'}\le z_c$ en todas las componentes y estricto en alguna. Esta relación no cambia con pesos positivos, así que la frontera es la misma para cualquier ajuste de los controles.

### 11.3 Los controles deben actuar sobre el vector ponderado

El borrador decía que al mover los controles ($\mu,\kappa,w_{\rm groove}$) la nube se deformaba en tiempo real. Con el vector de costes **sin ponderar** no ocurre: la nube no se mueve, solo cambia cuál se elige. Para que se vea el efecto se proyecta el vector ponderado $\tilde{\mathbf z}=D_w\mathbf z$, con $D_w=\mathrm{diag}(w)$ y la misma $W$ fija:

$$
\mathbf y=\tilde{\mathbf z}\,W
$$

El origen sigue siendo el ideal, la nube se contrae a lo largo de los ejes de los criterios cuyo peso baja y, con la suma de §3, las curvas de coste constante son planos $\mathbf 1^\top\tilde{\mathbf z}=\text{const}$.

---

## 12. Orden de trabajo y experimentos

### 12.1 Orden propuesto

| Paso | Qué | Por qué en este orden |
|---|---|---|
| 0 | **Arreglo aparte:** piezas demasiado silenciosas. Hoy una pieza se iguala al volumen del inicio solo dentro de ±12 dB (`GAIN_LIMITS`), y un pasaje más bajo queda bajo. Un coste por aterrizar en pasajes muy por debajo del inicio, o un rango de ganancia mayor. | Dos pares de escucha lo señalaron; es independiente |
| 1 | **Reescritura de `walk.py`** con las Ideas 1, 2, 3 y 4: costes separados y normalizados, costes de guiado en $[0,1]$, longitud objetivo con $\beta=0$, temperatura relativa. `RECIPE_VERSION` pasa a 2. | Todo medido, y todo cambia la puntuación a la vez, así que se hace junto |
| 2 | **Beam** como opción de *Collage* y *Patchwork*, y ajustar los presets de oído. | Medido y con escucha a favor solo en piezas cortas |
| 3 | Experimentos E1–E5 (abajo) antes de implementar las Ideas 6, 7 y 9. | Son las que no tienen medida |
| 4 | Vista 3D. | Es diagnóstico y no cambia ningún resultado |

### 12.2 Experimentos

| ID | Pregunta | Método | Criterio |
|---|---|---|---|
| E1 | ¿Cuánto recall tiene el índice por bloque en cada preset? (§7.3) | 2 000 cortes al azar; referencia: puntuación exacta sobre un conjunto amplio de ventanas por corte (o exhaustiva en una muestra); medir mejor salto hallado y puntuación perdida | Al menos igualar la fila $w=2$ de §2.4 (90 % y 4.6 % en el percentil 90) |
| E2 | ¿Aporta algo $L_2$, $L_3$ o la penalización convexa? (§8) | Mismos cortes que §16.7, parte 2, y 200 walks con el árbitro de §9 | Mejora el percentil 90 de la costura sin subir la mediana y sin anular los controles |
| E3 | ¿Se oyen los presets de §7.4 y el beam? | 15 pares a ciegas por comparación, mismo inicio y semilla, volumen igualado, como §16.7 parte 4 | Preferencia clara (más de 4 de 5 por comparación) |
| E4 | ¿Una ventana simétrica centra la longitud? (§4.4) | Comparar $[L/2,\,3L/2]$ con $[L/2,\,2L]$, 200 walks | La mediana se acerca a $L$ sin empeorar la costura |
| E5 | ¿Qué $s_{\rm lo}$ y $s_{\rm hi}$ usar? (§10.2) | Distribución de `p_share`; casos de §16.9 | Ashby y Lemon Twigs con $f$ alto, Meshuggah con $f=0$ |

### 12.3 Compatibilidad de recetas

Con `RECIPE_VERSION` 2, las recetas v1 se convierten al importar:

| Opción v1 | En v2 |
|---|---|
| `groove` $=\gamma$ | $w=w_0\,\rho_{\rm grv}/\rho_{\rm snd}$ (§2.2) |
| `key` $=\kappa$ | $\kappa'=\min(1,\,6\kappa)$ (§3) |
| `every`, `min_piece`, `max_piece` | $L$ = mediana de las piezas del walk original |
| `threshold`, `CARRY_LIMIT` | se ignoran, con aviso |
| `variety` | igual; la temperatura pasa a ser relativa (§5) |

---

## Apéndice A. Correcciones respecto al borrador anterior

| Dónde | Problema | Corrección |
|---|---|---|
| §5.5 | $C_{\rm len}$ llevaba $\beta$ y $\tilde S_q$ dentro, y la fórmula general los multiplicaba otra vez ($\beta^2\tilde S_q^2$) | $\hat C_{\rm len}\in[0,1]$ sin $\beta$ ni $\tilde S$ (§3, §4) |
| §5.5 | $C_{\rm len}$ es igual para todos los candidatos de un corte, así que no discrimina | La elección es sobre pares (corte, salto) (§4.1) |
| Tabla y §5.4 | $\kappa\in[0,6]$ mezclaba el peso con el rango del coste; $\kappa=1$ pesaba hasta 6 veces más | Coste de tonalidad en $[0,1]$ (§3) |
| §3.2 | "8 bandas de timbre percusivo y 12 de croma percusivo" | Groove (8), timbre percusivo MFCC (12) y 3 escalares |
| §3.2 | "201 medidas base", frente a 257 columnas en §7.1 | Se usa la cifra de 257 y se retira el argumento de $R^2$ (ya está en `walks.md`) |
| Tabla, §5.1 | Momentum "en el espacio 3D" | Se calcula en las coordenadas completas (en las de sonido con costes separados) |
| §3.2 | Espacio `harmony` descrito como croma más Tonnetz | Solo croma; el cambio armónico entra en el bloque en `all` |
| §7.3 | "100 % de recall" | El recall se mide (§2.4, §7.3) |
| §8.2 | El beam se presentaba como mejora general, con "menos de 6 s" | Solo piezas cortas; 6–8.5 s según el walk; veredicto de la escucha (§6) |
| §4.2 | $P_{\rm ref}$ sobre distancias de $S$ | Sobre la costura $\delta_t,\Delta_t$ (§9) |
| §2.2, 2.3 | $L_2$ y TOPSIS como equivalentes en intensidad | Con $L_2$ el guiado pesa 4 veces menos; TOPSIS descartado (§8) |
| §6.1, 6.3 | Origen ideal con PCA centrada; la nube se deformaría al mover los controles | Proyección sin centrar y vector ponderado (§11) |
| General | "Bass tantics", mezcla de idiomas ("Perspectiva A", "Solución 2") y `\\text` con doble barra en la celda de $S^{\rm groove}$ | Corregido |

## Apéndice B. Qué se ha retirado por ser ya conocido

- El catálogo de las 24 medidas con sus fórmulas (queda solo la tabla de bloques de §7.1).
- La "prueba de ortogonalidad" con $R^2=0.10$ (ya está en `walks.md`, sección *The groove*). Justifica que haya un término de groove, no que se separe.
- La descripción de los *song walks* y su coste de recorte del 1 % (`TRIM_COST`), ya documentados en `walks.md`.
- El procedimiento de seguimiento de tonalidad (Krumhansl–Kessler con HMM de Viterbi), que está en `analysis/keys.py`.
- Las referencias que el texto ya no usa.

## Referencias

- Hunt, A. J. y Black, A. W. (1996). *Unit selection in a concatenative speech synthesis system using a large speech database*. ICASSP.
- Schwarz, D. (2007). *Corpus-based concatenative synthesis*. IEEE Signal Processing Magazine, 24(2), 92–104.
- Miettinen, K. (1999). *Nonlinear Multiobjective Optimization*. Kluwer Academic Publishers.
- Hwang, C. L. y Yoon, K. (1981). *Multiple Attribute Decision Making: Methods and Applications*. Springer-Verlag.
