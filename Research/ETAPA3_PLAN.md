> **Borrador asistido por IA (02-12-2026).** Plan de trabajo para la Etapa 3. Las decisiones marcadas "propuesta" las tienen que adoptar o cambiar Sergio y José Ignacio, y cada uno debe poder defenderlas. Fuente: `_IAR_2026S2_PY01_TrackRL.pdf` §3 y Anexo, más los resultados de `docs/RESULTADOS_ETAPA2.md`.

# Plan de la Etapa 3: integración en un agente y validación científica

**Entrega:** fin de la semana 16, 10:00 p.m. (la fecha exacta es la de Discord). **Peso:** 25 % del proyecto. Rigen las mismas penalizaciones transversales que en la Etapa 2.

## 1. Qué pide el enunciado (y cómo se traduce a nuestro proyecto)

| § PDF | Pide | Puntos | En BringPredictorVGC |
|---|---|---|---|
| 3.2 | **Capa de sistema** alrededor de la política: interfaz de operación y monitoreo, supervisor LLM, o arquitectura jerárquica. Con evidencia: logs, visualizaciones o video del sistema completo | 8 | Servicio que recibe dos equipos, recomienda el bring con el agente RL, registra cada decisión, juega la batalla y muestra un panel. Más un **supervisor por reglas** que marca decisiones dudosas (ver §3) |
| 3.3 | **Validación fuera de las condiciones de entrenamiento**: estados iniciales no vistos, entorno perturbado o episodios más largos. Documentar la degradación. Mostrar qué hace el sistema ante una decisión **claramente subóptima** | 5 | Otra política de batalla $\pi_b$ (MaxBasePower), otros rivales de bring, spreads A8 aleatorios, pares estratificados por rareza. Un **oráculo** de los 90 brings por par define qué es "subóptimo" (ver §4) |
| 3.4 | **Ética, seguridad y límites**: comportamientos indeseados que premia la recompensa, consecuencias de desplegar, salvaguardas | 3 | Explotar a $\pi_b$ (riesgo R4 del plan de la Etapa 2), el empate por tope de turnos, el rival fijo, uso en torneos (ver §5) |
| 3.5 | **Artículo final**: discusión y conclusiones; pulir introducción y trabajos relacionados | 5 | `Pokemon AI Survey.tex`: secciones nuevas de sistema, validación, ética, discusión y conclusiones (ver §6) |
| 3.6 | **Defensa individual** con 3 preguntas garantizadas | 4 | Hoja de respuestas por pregunta, con la evidencia de cada una (ver §7) |

Fuera de la rúbrica pero obligatorio (Anexo §4.3, §5, §6): declaración de uso de IA actualizada, README que permita reproducir todo, commits de los dos, sin `.venv` ni `node_modules` en el repo.

## 2. Estado de partida

**Lo que ya existe y se reutiliza:**
- Agente RL entrenado (3 semillas, `rl_*_s{0,1,2}`), BC, $\hat v$, baselines Random, Usage, Tipos, Planificador.
- `src/demo.py`: recomienda el top 3 de brings y juega una batalla; guarda el replay HTML en `demo/replays/`. Es la semilla de la capa de sistema.
- `src/sim/arena.py` + `main.py`: arranque y apagado de Showdown, evaluación por pares, tablas pareadas, regla del 55 %.
- `a8_rule: random` en `arena.yaml`: perturbación de los stats ya implementada.
- `MaxBasePowerPlayer` existe en el poke-env fijado (`poke_env/player/baselines.py`).
- Rendimiento medido: una evaluación de 20 pares × 1000 batallas tarda unos 5 min (test del 15-11: 02:24 a 02:29 por semilla).

**Cabos sueltos de la Etapa 2 que hay que arreglar primero:**
- El README y `RESULTADOS_ETAPA2.md` citan `docs/EXPERIMENTS.md` y `docs/EXPLICACION_ETAPA2.md`, que se borraron en el commit `124413d` ("Trimmed fat"). Restaurarlos (`git show 2e7afb3:docs/EXPERIMENTS.md`) o quitar las referencias. Un enlace roto al preregistro debilita justo la parte más fuerte del trabajo.
- El README todavía dice "Etapa 2".

## 3. Capa de sistema (8 pts)

### 3.1 Decisión (propuesta)

**Opción elegida:** interfaz de operación y monitoreo, con un supervisor por reglas dentro de ella.

| Opción del PDF | Por qué sí o por qué no |
|---|---|
| **Interfaz de operación y monitoreo** | Encaja directo: la política ya decide en un paso y `demo.py` ya hace la mitad. El rubro pide "expuesta, registrada y observable", que es exactamente esto |
| Supervisor LLM | Explicar en lenguaje natural es atractivo, pero mete un costo por llamada, una API externa, salidas no reproducibles y otra cosa que validar. El LLM como decisor está fuera de alcance desde la Etapa 1. **Queda como extra opcional** (§3.4) |
| Arquitectura jerárquica | No tiene sentido aquí: el MDP ya es de horizonte 2 y la política de batalla está fija. Un planificador arriba del bring sería artificial |

### 3.2 Componentes

| Componente | Qué hace | Archivo propuesto |
|---|---|---|
| Registro de decisiones | Una línea JSONL por decisión: fecha, hash de los dos equipos, top 5 brings con probabilidad, entropía de $\pi(\cdot\mid s)$, KL a $\rho_{BC}$, bring de BC y de Tipos para el mismo par, $\hat v$ del bring elegido, banderas del supervisor, acción tomada, resultado de la batalla, ruta del replay | `src/sistema/registro.py` |
| Supervisor | Calcula banderas (tabla 3.3) y decide: aceptar, alertar o sustituir por el bring de respaldo | `src/sistema/supervisor.py` |
| Servicio | Expone la política: `POST /recomendar` (dos equipos → recomendación + banderas) y `POST /jugar` (juega N batallas y registra). **Propuesta:** `http.server` de la biblioteca estándar, sin dependencias nuevas | `src/sistema/servicio.py` |
| Panel | Página HTML que lee el JSONL y se refresca: win rate acumulado, recompensa por episodio, distribución de brings elegidos, decisiones marcadas (los "estados críticos"), enlaces a replays | `src/sistema/panel.html` |
| Comandos | `python src/main.py servir` y `python src/main.py panel` | `src/main.py` |

Alternativas descartadas para el servicio: FastAPI o Streamlit (dependencias nuevas para una sola pantalla; el `requirements.txt` hoy es mínimo y eso es un punto de reproducibilidad), o dejarlo como CLI pura (no cumple "visualizar en tiempo de ejecución").

### 3.3 Banderas del supervisor (propuesta; umbrales fijados solo en val)

| Bandera | Regla | Por qué indica riesgo |
|---|---|---|
| S1 Confianza baja | Margen de probabilidad entre el bring 1 y el 2 menor que $u_1$, o entropía alta | La política no distingue entre opciones |
| S2 Fuera de distribución | Algún token `<UNK>` (especie, objeto, movimiento) en cualquiera de los dos equipos | La política nunca vio esos rasgos en train |
| S3 Desacuerdo con referencias | El bring del agente no comparte ningún líder con BC ni con Tipos | Lejos de lo humano y de la regla simple a la vez |
| S4 Regla de tipos | El puntaje de tipos del bring elegido queda más de $u_4$ por debajo del mejor bring según Tipos | Señal barata de un error grueso |
| S5 $\hat v$ bajo | $\hat v$ del bring elegido muy por debajo del máximo de $\hat v$ sobre los 90 | Señal débil (AUC 0,571 en val); se reporta igual pero no decide sola |

Acción: 0 banderas → acepta; 1 → acepta y alerta; 2 o más → **sustituye por el bring de Tipos** (la referencia que empató con el agente en test) y lo registra. El respaldo y la regla de "2 banderas" son propuestas: hay que medir si la sustitución ayuda o estorba (§4.4).

### 3.4 Extra opcional (solo si sobra tiempo)

Un LLM que lee la línea de registro y la explica en una frase, **sin poder cambiar la decisión**. Si se hace, se declara, se fija el modelo y la temperatura y se guardan las salidas.

### 3.5 Evidencia que se entrega

- Video de 2 a 3 minutos: pegar dos equipos, ver la recomendación y las banderas, jugar, ver el panel actualizarse, abrir un replay, y un caso donde el supervisor sustituye la decisión.
- `src/output/sistema_<fecha>/decisiones.jsonl` de una sesión real (por ejemplo 20 pares de test × 10 batallas).
- Capturas del panel en `docs/img/`.
- `docs/SISTEMA.md`: arquitectura (un diagrama), cómo correrlo, formato del registro.
- Tests: `src/tests/test_supervisor.py` con casos fijos (equipo con `<UNK>`, bring contradictorio, caso limpio).

## 4. Validación fuera de las condiciones de entrenamiento (5 pts)

### 4.1 Preregistro primero

Antes de correr nada, escribir `docs/EXPERIMENTOS_ETAPA3.md` con las condiciones, las métricas, los umbrales del supervisor y la lectura esperada, y hacer commit. Es lo mismo que hizo creíble la Etapa 2 (`2e7afb3`).

**Regla de particiones:** los umbrales del supervisor y cualquier ajuste se fijan con los **10 pares de val**. Las condiciones perturbadas se evalúan en los **20 pares de test**. El agente no se reentrena. Test ya se usó una vez para la pregunta de la Etapa 2; reutilizarlo aquí para medir degradación es válido siempre que no se ajuste nada con él, y se declara en el artículo.

### 4.2 El oráculo de 90 brings (define "claramente subóptimo")

Para cada par, jugar los 90 brings contra Usage estocástico, 200 batallas cada uno (100 por lado). Resultado: win rate estimado de cada bring y el **arrepentimiento** (regret) del agente = mejor win rate − win rate del bring elegido.

- Costo: 18 000 batallas por par, unos 4,5 min. Val (10) + test (20) ≈ 2,5 h.
- Ruido: con 200 batallas el error estándar de cada bring es de unos 0,035. **"Claramente subóptimo" = regret > 0,10** (unas 3 desviaciones). Declarar que el "mejor" bring del oráculo está sesgado hacia arriba por tomar el máximo de 90 estimaciones ruidosas.
- Además de servir al supervisor, responde una pregunta que el artículo hoy no contesta: **¿qué tan lejos está el agente del mejor bring posible?**

### 4.3 Condiciones

Métodos en cada condición: Agente (3 semillas), BC (3), Tipos (1), Random (3). 20 pares de test, 1000 batallas por par, lados intercambiados, igual que la Etapa 2.

| Id | Condición | Qué cambia | Tipo en el PDF | Qué responde |
|---|---|---|---|---|
| C0 | Referencia | Nada (resultados de test de la Etapa 2, ya existen) | n/a | Punto de comparación |
| C1 | $\pi_b$ = MaxBasePower (+ `auto_mega`) en los dos lados | La política de batalla | Entorno perturbado | **¿El agente aprendió brings buenos o aprendió a explotar a SimpleHeuristics?** (riesgo R4) |
| C2 | Rival elige con Random | Política de bring del rival | Entorno perturbado | ¿Se sobreajustó al rival Usage? |
| C3 | Rival elige con Tipos | Idem, rival más fuerte | Entorno perturbado | Idem |
| C4 | Rival muestrea de $\rho_{BC}$ | Idem, rival "humano" | Entorno perturbado | Idem, el más cercano al juego real |
| C5 | `a8_rule: random` | Stats imputados de ambos equipos | Parámetros perturbados | Sensibilidad a la imputación A8 |
| C6 | Estratos de C0 por rareza (pares con `<UNK>` o especies de baja frecuencia en train contra el resto) | Nada, se reanaliza | Estados no vistos | ¿Se degrada en equipos raros? |

"Episodios más largos" no aplica: el MDP tiene $H = 2$ fijo. Se dice así en el documento, con la razón. Opcional barato: `max_turns` 50 → 100 para comprobar que el tope no cambia nada (en la Etapa 2 hubo 0 empates).

Costo: 5 condiciones nuevas × 10 evaluaciones × ~5 min ≈ 4 h de cómputo. MaxBasePower probablemente sea más rápido.

**Implementación:** una clase `BringPlayerMBP(MaxBasePowerPlayer)` con el mismo `teampreview` y `auto_mega` que `BringPlayer`, elegida por una clave `pi_b` en una config nueva `src/config/etapa3.yaml`. Los rivales C2 a C4 ya existen como métodos de bring; solo hay que poder pasarlos como `opponent` a `evaluate_pairs`.

### 4.4 Métricas y cómo se reporta la degradación

1. Win rate por método y condición, media ± desv. est. entre semillas, intervalo t sobre los 20 pares.
2. **Degradación** = WR(condición) − WR(C0), pareada por par.
3. **Ventaja que sobrevive**: Agente − Tipos y Agente − BC en cada condición. Es la métrica clave. Si en C1 la ventaja sobre BC desaparece o se invierte, es evidencia de que el agente explotaba a $\pi_b$, y eso va a ética (§5).
4. Regret del agente frente al oráculo (C0, test).
5. Supervisor:
   - Detección natural: precisión y recall de "≥ 2 banderas" frente a "regret > 0,10", en test.
   - **Detección inducida:** forzar decisiones malas (el peor bring del oráculo y un bring aleatorio) en los 20 pares y medir cuántas detecta.
   - Efecto de la sustitución: win rate de agente + supervisor contra agente solo. Si la sustitución empeora, se dice. Es un resultado.

Entregable: `docs/VALIDACION_ETAPA3.md` con tablas y figuras (curva o barras con barras de error en todas), y las salidas en `src/output/ood_*`.

## 5. Ética, seguridad y límites (3 pts)

Documento `docs/ETICA.md` y sección en el artículo. Puntos a cubrir, cada uno con su evidencia:

**Especificación defectuosa del objetivo: qué premia nuestra recompensa sin quererlo**

| Comportamiento indeseado | Por qué lo premia $R \in \{-1, 0, +1\}$ | Evidencia / cómo se mide |
|---|---|---|
| Explotar las debilidades de SimpleHeuristics en vez de elegir brings buenos | La recompensa solo mide ganar contra un $\pi_b$ fijo en ambos lados | C1 (§4.3). El ancla KL a $\rho_{BC}$ ($\beta_{KL} = 0{,}1$) es la salvaguarda que ya existe; el KL subió de 0,018 a ~0,1 durante el entrenamiento |
| Sobreajustarse al rival Usage | Un único rival en todo el entrenamiento | C2 a C4 |
| Buscar el empate por tope de turnos cuando se va a perder | 0 (empate a los 50 turnos) es mejor que −1 | Contar `capped` en todas las condiciones. En la Etapa 2 fue 0, así que el incentivo existe pero no se ejerció; decirlo con esa precisión |
| Ignorar el contexto Bo3 (revelar información para el juego siguiente) | El MDP es de una sola partida | Limitación declarada desde la Etapa 2 |

**Consecuencias de desplegarlo en el dominio real**
- Confianza excesiva: el 59,5 % se mide contra una heurística, no contra humanos. Usarlo como "el bring correcto" sería extrapolar.
- Reglas de torneo: verificar en el reglamento oficial de Play! Pokémon si una herramienta así puede usarse durante una partida. Citar solo lo que se lea.
- Homogeneización del meta si muchos jugadores siguen la misma recomendación.
- Datos: los logs públicos traen nombres de jugadores; el proyecto no los usa como entrada (`docs/MDP.md`). Mencionarlo.

**Salvaguardas propuestas:** mostrar siempre alternativas y confianza (ya en el panel), el supervisor y su respaldo, abstenerse o avisar con `<UNK>`, mantener el ancla KL, reentrenar por regulación (los datos son de Reg M-A), y uso declarado como herramienta de práctica, no de torneo.

## 6. Artículo final (5 pts)

| Tarea | Detalle |
|---|---|
| Metodología | Ponerla al día con lo implementado: política lineal softmax en NumPy, REINFORCE + baseline + entropía + KL, A8. Hoy el `.tex` describe el plan |
| Resultados | Tablas de la Etapa 2 con media ± desv. est.; curvas con banda de variabilidad |
| Secciones nuevas | System layer, Out-of-distribution validation, Ethics and limitations |
| Discusión | Basada en la evidencia multi-semilla: el agente supera la regla del 55 %, le gana claramente a Random y Usage-argmax, sobre BC está en el límite y frente a Tipos no hay diferencia medible. Lo que muestre C1 sobre explotación de $\pi_b$ |
| Conclusiones honestas | Copiar el tono del §7 de `RESULTADOS_ETAPA2.md`: qué se puede afirmar y qué no |
| Pulir | Introducción y trabajos relacionados; la afirmación del vacío ya corregida ("aislar y medir", no "nadie lo hace") |
| Referencias | Pasar a BibTeX + `IEEEtran.bst` (el curso lo pide) partiendo de `Melo-lovers.bib`. Cada cita verificada contra el PDF (−10 si no). Venues publicados, no arXiv sin justificar |
| Formato | IEEE conference (`IEEEtran`), en inglés |
| Declaración de IA | En el artículo y en `docs/AI_USAGE.md`, actualizada con lo de la Etapa 3 |

Antes de editar: confirmar cuál `.tex` es el vigente (`Research/Pokemon AI Survey.tex` o el de `Research Proyecto/The Paper/`) y hacer copia `*.backup.tex`.

## 7. Defensa individual (4 pts)

Cada uno responde solo y debe dominar **todo** el proyecto, no solo su parte. La nota se juega en explicar decisiones, alternativas y evidencia.

### 7.1 Preguntas garantizadas: esqueleto de respuesta

**1. ¿Por qué formularon el MDP así y qué alternativas descartaron?**
- Se fija la política de batalla y el bring del rival; queda un MDP de un agente con $H = 2$: primero el par líder (15), luego las reservas (6), 90 brings.
- Descartadas (tabla de `docs/MDP.md`): bandido de 90 brazos (mismas políticas, sin separar líderes de reservas), solo líderes (no es la decisión real ni comparable con VGC-Bench), Team Preview dentro del MDP de batalla (obliga a entrenar $\pi_b$, no aísla el bring), juego de Markov con equilibrio (90×90 ruidoso por par), recompensa $= \hat v$ (circular).
- $\gamma = 1$: con horizonte finito y recompensa solo terminal no cambia la política óptima y deja $V = 2P(\text{win}) - 1$.
- Información negada: bring del rival (leakage), número de revelados (correlaciona con perder), resultado, rating, nombres, estadísticas de val/test.

**2. ¿Qué muestra su análisis multi-semilla sobre la estabilidad?**
- Entre semillas el resultado final es estable: desv. est. 0,013 en test.
- Durante el entrenamiento no: el mejor checkpoint en val cayó en episodios muy distintos (42 112, 50 048, 24 064) y la s2 bajó de 0,605 a 0,578 al final. Por eso se elige checkpoint en val.
- El barrido de $\beta_H$ es de una semilla y la diferencia no es medible (error estándar en val ≈ 0,04).
- Lo que **no** muestra: robustez fuera de la condición de entrenamiento. Eso lo responde la Etapa 3 (C1 a C6).

**3. ¿Qué comportamiento indeseado podría premiar su función de recompensa?**
- Explotar a SimpleHeuristics, sobreajustarse a Usage, buscar empates por tope, ignorar el Bo3 (§5). Con la evidencia de C1 a C4 y el conteo de `capped`.

### 7.2 Otras preguntas probables

| Tema | Pregunta | Dónde está la respuesta |
|---|---|---|
| Sistema | ¿Por qué un supervisor por reglas y no un LLM? ¿Cómo se fijaron los umbrales? | §3.1, §3.3, preregistro |
| Sistema | ¿Qué pasa si el supervisor se equivoca? | Precisión y recall, efecto de la sustitución (§4.4) |
| Validación | ¿Por qué esas perturbaciones y no otras? ¿Por qué no episodios más largos? | §4.3 |
| Validación | ¿Usar test otra vez no es leakage? | §4.1 |
| Validación | ¿Qué tan confiable es el oráculo con 200 batallas? | §4.2 |
| Baselines | ¿Por qué el agente no le gana a Tipos? | `RESULTADOS_ETAPA2.md` §3 y §7 |
| Modelo | ¿Por qué lineal y no una red? ¿Qué se pierde? | `docs/MDP.md`: no modela sinergias |
| IA | ¿Qué hizo la IA y qué verificaron ustedes? | `docs/AI_USAGE.md` |

### 7.3 Práctica

- Cada uno explica en voz alta, sin notas, el código que **no** escribió (supervisor, oráculo, arena, entrenamiento).
- Simulacro cruzado: uno pregunta, el otro responde, con la tabla 7.2.
- Herramientas disponibles: `/teach` o `/rederive` sobre el repo.

## 8. Pasos en orden

| # | Paso | Depende de | Entregable | Responsable (propuesta) |
|---|---|---|---|---|
| 0 | Cabos sueltos: restaurar `EXPERIMENTS.md` o quitar referencias, README a "Etapa 3", rama nueva | n/a | commit | Cualquiera |
| 1 | Preregistro Etapa 3 | 0 | `docs/EXPERIMENTOS_ETAPA3.md` (commit antes de correr) | Ambos |
| 2 | Oráculo de 90 brings: código + corrida en val | 1 | `src/training/eval/oraculo.py`, `src/output/oraculo_val_*` | José Ignacio |
| 3 | Registro + supervisor + tests; fijar umbrales con el oráculo de val | 2 | `src/sistema/`, `test_supervisor.py` | Sergio |
| 4 | Servicio + panel + comandos en `main.py` | 3 | `servir`, `panel` | Sergio |
| 5 | Variante MaxBasePower y rivales alternativos en la arena | 1 | `etapa3.yaml`, `BringPlayerMBP` | José Ignacio |
| 6 | Oráculo en test y corridas C1 a C5 | 2, 5 | `src/output/ood_*`, `oraculo_test_*` | José Ignacio |
| 7 | Evaluación del supervisor (natural, inducida, sustitución) | 3, 6 | tablas | Sergio |
| 8 | Análisis: degradación, ventaja que sobrevive, estratos C6 | 6, 7 | `docs/VALIDACION_ETAPA3.md` | Ambos |
| 9 | Sesión real registrada + video + capturas | 4 | `decisiones.jsonl`, video, `docs/SISTEMA.md` | Sergio |
| 10 | Ética | 8 | `docs/ETICA.md` | José Ignacio |
| 11 | Artículo: metodología al día, secciones nuevas, discusión, conclusiones, BibTeX | 8, 10 | `.tex` + PDF | Ambos |
| 12 | Declaración de IA, README, `requirements.txt`, `pytest` verde, corrida `--smoke` limpia desde cero | 11 | n/a | Ambos |
| 13 | Simulacros de defensa | 11 | n/a | Ambos |

Ruta crítica: 1 → 2 → 3 → 7 → 8 → 11. Los pasos 4 y 5 van en paralelo. El cómputo total (oráculo + C1 a C5) es de unas 6 a 7 h; conviene lanzarlo de noche.

## 9. Lista de entrega

- [ ] Enlace al repo con commits de los dos en la Etapa 3
- [ ] Sin `.venv`, `node_modules`, datos crudos ni pesos innecesarios en git
- [ ] README: cómo correr el sistema, el oráculo y la validación
- [ ] `docs/`: SISTEMA, EXPERIMENTOS_ETAPA3 (preregistro), VALIDACION_ETAPA3, ETICA, AI_USAGE al día
- [ ] Evidencia del sistema: video, JSONL, capturas
- [ ] Artículo PDF final (IEEE, inglés, BibTeX)
- [ ] Ninguna afirmación sin tabla o figura que la respalde; todas las figuras con barras o bandas de variabilidad
- [ ] Entrega en TecDigital antes de las 10:00 p.m.

## 10. Riesgos

| Riesgo | Señal | Qué hacer |
|---|---|---|
| MaxBasePower juega tan mal que todo es ruido (todos ~50 %) | WR de todos los métodos indistinguibles en C1 | Reportarlo así; probar otro $\pi_b$ solo si hay tiempo (por ejemplo el agente BC de VGC-Bench, ya mencionado en el plan de la Etapa 2) |
| El oráculo es demasiado ruidoso para definir "subóptimo" | Muchos brings empatados arriba | Subir a 400 batallas solo en los pares de val o usar el umbral con intervalo |
| El supervisor no detecta nada o marca todo | Recall ~0 o precisión ~base | Es un resultado válido; documentarlo y discutir por qué (las señales son débiles) |
| La sustitución por Tipos empeora el WR | Agente + supervisor < agente | Dejar el supervisor en modo "solo alerta" y reportarlo |
| Showdown se cuelga en corridas largas | `timeouts` | Ya hay vigilante y reinicio; correr por condición, no todo junto |
| Falta de tiempo | n/a | Orden de recorte: extra LLM → C6 → C5 → C4. Nunca recortar C1 (es la prueba de la especificación defectuosa) ni el preregistro |
