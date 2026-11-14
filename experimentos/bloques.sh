#!/bin/sh
# Comandos que producen los resultados del capítulo 11 de la tesis. Cada evaluación se puede interrumpir y retomar.
# Semillas: entrenamiento 1 a 5 000, validación 200 001 a 200 008, evaluación desde 100 001. D90 = primeros 90 días de operación.
PY=.venv/bin/python; M=salidas/modelos; D90=129600

# Entrenamiento (PPO por defecto: gamma 0,99, tasa 3e-4 decreciente, sin bono de entropía)
$PY scripts/experimentos.py entrenar --recuperacion fcfs --escenarios base --pasos 300000 --salida $M/b0_ppo_fcfs.pt
$PY scripts/experimentos.py entrenar --recuperacion fcfs --escenarios base --pasos 300000 --algoritmo dqn --salida $M/b0_dqn_fcfs.pt
for a in sin_rotacion sin_historia sin_estanteria; do
  $PY scripts/experimentos.py entrenar --recuperacion fcfs --escenarios base --pasos 300000 --ablacion $a --salida $M/b1_$a.pt
done
for r in fcfs fcfs_accesible; do
  $PY scripts/experimentos.py entrenar --recuperacion $r --escenarios todos --pasos 600000 --salida $M/agente_$r.pt
done

# B2: agentes y 10 heurísticas, escenario base, un año, J = 30 (cercana_sin_regla es una referencia interna que la tesis no reporta)
$PY scripts/experimentos.py evaluar --bloque b2 --metodos heuristicas cercana_sin_regla "agente=$M/agente_{rec}.pt" --replicas 30
# B0: PPO y DQN, FCFS estricta, 90 días
$PY scripts/experimentos.py evaluar --bloque b0 --metodos "agente:ppo=$M/b0_ppo_fcfs.pt" "agente:dqn=$M/b0_dqn_fcfs.pt" mas_cercana_grua \
  --recuperaciones fcfs --replicas 30 --tareas $D90
# B1: ablación, FCFS estricta, 90 días
$PY scripts/experimentos.py evaluar --bloque b1 --metodos "agente:completa=$M/b0_ppo_fcfs.pt" "agente:sin_rotacion=$M/b1_sin_rotacion.pt,sin_rotacion" \
  "agente:sin_historia=$M/b1_sin_historia.pt,sin_historia" "agente:sin_estanteria=$M/b1_sin_estanteria.pt,sin_estanteria" mas_cercana_grua \
  --recuperaciones fcfs --replicas 30 --tareas $D90
# B4: los episodios que cada agente vio al entrenar (b4, mismas semillas y escenarios, 20 000 tareas) y réplicas no vistas de los mismos escenarios (b4n)
for r in fcfs fcfs_accesible; do
  $PY scripts/experimentos.py evaluar --bloque b4 --metodos mas_cercana_grua "agente=$M/agente_{rec}.pt" --recuperaciones $r --tareas 20000 --episodios $M/agente_$r.pt.json
  $PY scripts/experimentos.py evaluar --bloque b4n --metodos mas_cercana_grua "agente=$M/agente_{rec}.pt" --recuperaciones $r --tareas 20000 --episodios $M/agente_$r.pt.json --desplazar-semilla 100000
done
# B3: 27 escenarios, J = 10, 90 días
$PY scripts/experimentos.py evaluar --bloque b3 --escenarios todos --metodos mas_cercana_grua "agente=$M/agente_{rec}.pt" --replicas 10 --tareas $D90

$PY scripts/analizar.py
