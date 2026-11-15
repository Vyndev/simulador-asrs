# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Proyecto de tesis: simulador de un ASRS (grúa, estantería con canales de varias capas, punto E/S) que compara políticas de asignación y recuperación sobre réplicas reproducibles. Código, comentarios, documentación y mensajes de error están en **español**; mantén esa convención (identificadores con prefijos como `escalar_`, `vector_`, `texto_`, `matriz`).

## Comandos

```bash
pip install -e .                                   # instala el paquete asrs (numpy, pandas); extra [rl] para el agente
python scripts/main.py [--config experimentos/x.json]   # simulación completa -> salidas/*.csv
python scripts/visualizar.py --servir [--puerto N --sin-abrir]   # herramienta web interactiva
python scripts/visualizar.py --abrir               # HTML autónomo en salidas/visualizacion.html
python scripts/visualizar.py --config experimentos/escenario_base_tesis.json --replicas 1 --estadistica 10 --salida sustentacion.html   # carrera del agente frente a la mejor heurística con estadística incrustada, ~5 min
python scripts/experimentos.py entrenar --recuperacion fcfs --escenarios todos --pasos 600000 --salida salidas/modelos/agente_fcfs.pt   # entrena el agente (PPO), ~2 h
python scripts/experimentos.py evaluar --bloque b2 --metodos heuristicas agente=salidas/modelos/agente_{rec}.pt   # réplicas pareadas, se puede retomar
python scripts/cluster.py coordinador --bloque b2 --metodos heuristicas agente=experimentos/modelos/agente_{rec}.pt   # reparte un bloque entre equipos; imprime el comando del trabajador
python scripts/analizar.py                         # pruebas estadísticas, tablas y figuras del capítulo 11 (escribe en ../tesis)
python -m unittest discover -s tests               # todas las pruebas (requiere pytest instalado)
python -m unittest tests.test_politicas            # un módulo
python -m unittest tests.test_politicas.NombreClase.test_metodo   # una prueba
```

Los comandos de cada bloque de la tesis están en `experimentos/bloques.sh`. No uses `pkill -f experimentos.py` desde un shell cuyo comando contenga ese texto (se mata a sí mismo): usa `kill <PID>`. No hay linter configurado. Un año completo (525 600 tareas) tarda ~3,5 min por política; para probar usa listas cortas (las pruebas usan 72 tareas). Todo lo generado va a `salidas/` (ignorada por git).

## Arquitectura

Dependencias solo hacia abajo: `simulacion` → `control` → `politicas` → `dominio` / `metricas`.

- `asrs/config.py`: todos los parámetros (claves `escalar_*`, `vector_*`, `texto_*`), validación y carga desde JSON. Los experimentos reproducibles se guardan como JSON en `experimentos/` con solo las claves que cambian; se lanzan con `--config`.
- `asrs/generacion/`: el generador produce un **escenario** (`EscenarioDemanda`: surtido abierto con curva de Bass, estacionalidad, reposición EOQ, techo de ocupación, calentamiento de 30 días) y las políticas solo ven la lista de tareas `(actividad, SKU)` más la popularidad móvil. El escenario es el mismo para todas las políticas de una réplica. Con datos reales (CSV `SKU`,`Task` o solo demanda `SKU`[,`Dia`]) o el origen `fuente` (una fuente de `../tesis/datos` tratada en cada réplica con su semilla: muestreo, rotación y variabilidad Dirichlet, `demanda_replica.py` y `variabilidad.py`), la lista sale de los datos; con días hay un escenario con la popularidad móvil por día y el historial son las primeras R·B = 21 600 recuperaciones; las heurísticas planifican con la demanda de ese historial.
- `asrs/politicas/`: subclases de `PoliticaAsignacion` que implementan `matrizCriterio`; se registran en `registro.py` y su clave se añade a `vector_politicas_asignacion`. Hay 5 políticas de asignación (aleatoria, basada en clases, full_turnover, más cercana al E/S y más cercana a la grúa; las dos con zonas solo tienen plan fijo, no replanifican) y 2 de recuperación (FCFS estricto / entre accesibles). Reubicar es almacenar un ítem ya en la estantería.
- `asrs/control/controlador_grua.py` ejecuta la secuencia con las políticas; `asrs/cinematica.py` da el perfil trapezoidal de la grúa.
- `asrs/simulacion/`: réplicas (semilla `escalar_semilla + i`), ejecución en paralelo, estadística pareada (IC 95 % con t de Student) y CSV.
- `asrs/agente/`: el agente de aprendizaje. `perfil.py` y `candidatos.py` son la observación (perfil de SKU y celdas candidatas), `politica.py` es la política que el controlador llama (`PoliticaAgente`, sin torch), `ppo.py` y `dqn.py` son los algoritmos de un solo archivo con la red por candidata. No cambia la simulación. `scripts/experimentos.py` entrena y evalúa (bloques B0 a B4 de la tesis) y `scripts/analizar.py` hace la estadística. `entrenado.py` expone el modelo guardado como la clave `'agente'` de `vector_politicas_asignacion` (fuera del registro de heurísticas y de la configuración por defecto), que es como lo muestra la herramienta visual (`visualizar.py --agente` o la casilla del formulario).
- `asrs/visualizacion/`: servidor local + `plantilla.html` (Three.js incluido en `vendor/`, sin internet).

## Reglas del modelo que no son evidentes

- **Comparación pareada:** en cada réplica todas las políticas procesan la misma secuencia de llenado y de operación; cada política tiene semilla derivada de su posición en el registro, no de su posición en la lista de políticas evaluadas. No rompas esto al tocar semillas.
- **Minimización de varianza** es fija en las cinco heurísticas (primero la capa libre más profunda entre todas las candidatas, luego el criterio de la política y por último azar; llena los fondos de todos los canales antes que los frentes). El agente elige entre la celda libre más profunda de cada canal (`mascara_candidatas`): nunca deja un fondo inaccesible ni pierde tareas, contiene siempre la celda de cualquier heurística y puede preferir un frente cercano a un fondo lejano (decisión del 2026-11-13). Un agente que pudiera ocupar un frente con el fondo libre descarta almacenamientos y "gana" haciendo menos operaciones.
- La cercanía entre celdas es tiempo Chebyshev en el plano xy y ignora la profundidad.
- Con la configuración por defecto, los resultados deben coincidir exactamente con corridas previas; cambios que alteren números requieren una entrada en `docs/decisiones.md`.

## Documentación

`README.md` es extenso y es la referencia del modelo (parámetros por defecto, claves de configuración, limitaciones conocidas, herramienta visual). `docs/decisiones.md` registra el **porqué** de cada decisión que afecte resultados o la tesis (plantilla al inicio, entradas recientes arriba): añade una entrada cuando tomes una. Los planes con fecha están en `docs/`.
