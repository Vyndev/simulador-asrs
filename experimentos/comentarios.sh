#!/bin/sh
# Corridas por los comentarios de los directores (docs/2026-12-05-comentarios-directores.md). Todo se puede interrumpir (incluso un
# apagón) y volver a lanzar con el mismo comando: los entrenamientos siguen desde su último episodio (<salida>.estado) con el mismo
# resultado, y las evaluaciones solo corren las filas que le faltan a su CSV. Un candado por tarea evita correr dos copias a la vez.
#   nohup sh experimentos/comentarios.sh > salidas/registros/comentarios.log 2>&1 &
# Avance: tail salidas/registros/*.log
cd "$(dirname "$0")/.." || exit 1
BASE=$(pwd); PY=$BASE/.venv/bin/python
EXP=$(cd ../simulador-asrs-experimento && pwd)   # rama experimento-aprendizaje (opción 3)
R=$(pwd)/salidas/registros; L=$(pwd)/salidas/locks; M=salidas/modelos
mkdir -p "$R" "$L" $M/aprendizaje $M/experimento $M/b0 "$EXP/salidas/modelos"
D90=129600
VAL="--escenarios todos --replicas 2 --semilla-inicial 200001 --tareas 20000"
export PY

tarea() {
  # tarea <nombre> <comando...>: corre el comando con su registro si no hay otra copia en marcha
  n=$1; shift
  echo "$(date '+%F %H:%M') inicia $n"
  if flock -n "$L/$n.lock" "$@" >> "$R/$n.log" 2>&1; then
    echo "$(date '+%F %H:%M') termina $n"
  else
    echo "$(date '+%F %H:%M') $n no terminó (código $?): ya estaba en marcha o falló, ver $R/$n.log"
  fi
}

entrenar() {
  # entrenar <nombre> <argumentos de entrenar...>
  n=$1; shift
  tarea "$n" "$PY" scripts/experimentos.py entrenar "$@"
}

# 1. Curva de aprendizaje (opción 1): desde cero (k = 0) y con la cercanía inicial del agente de la tesis (k = 50, misma semilla:
#    reproduce agente_<rec>.pt), con puntos de control; luego se evalúan los puntos de control en la validación fija.
#    Al terminar los entrenamientos arranca el B0 ampliado (PPO y DQN con el protocolo final y 3 semillas, FCFS estricta).
cadena_aprendizaje() {
  for r in fcfs fcfs_accesible; do
    entrenar cero_$r --recuperacion $r --escenarios todos --pasos 600000 --cercania-inicial 0 --puntos-control --salida $M/aprendizaje/cero_$r.pt &
    entrenar cercania_$r --recuperacion $r --escenarios todos --pasos 600000 --puntos-control --salida $M/aprendizaje/cercania_$r.pt &
  done
  wait
  cadena_b0 &
  for e in cero_fcfs cercania_fcfs cero_fcfs_accesible cercania_fcfs_accesible; do
    tarea pc_$e sh experimentos/aprendizaje.sh $M/aprendizaje/$e.pt ${e%%_*} ${e#*_} 3
  done
  wait
}

cadena_referencias() {
  tarea referencias "$PY" scripts/experimentos.py evaluar --bloque aprendizaje_ref --metodos mas_cercana_grua cercana_sin_regla candidata_al_azar \
    $VAL --procesos 2
}

# 2. B0 ampliado: PPO (semilla 0 = cercania_fcfs) y DQN, 600 000 decisiones en los 27 escenarios, FCFS estricta, semillas 0 a 2,
#    evaluados en la validación fija (27 escenarios × 2 semillas). DQN guarda 100 000 transiciones: se corren tres a la vez.
cadena_b0() {
  for s in 1 2; do
    entrenar b0_ppo_s$s --recuperacion fcfs --escenarios todos --pasos 600000 --semilla $s --salida $M/b0/ppo_s$s.pt &
  done
  for s in 0 1 2; do
    entrenar b0_dqn_s$s --recuperacion fcfs --escenarios todos --pasos 600000 --semilla $s --algoritmo dqn --salida $M/b0/dqn_s$s.pt &
  done
  wait
  tarea b0_ampliado "$PY" scripts/experimentos.py evaluar --bloque b0_ampliado --recuperaciones fcfs $VAL --procesos 4 \
    --metodos "agente:ppo_s0=$M/aprendizaje/cercania_fcfs.pt" "agente:ppo_s1=$M/b0/ppo_s1.pt" "agente:ppo_s2=$M/b0/ppo_s2.pt" \
    "agente:dqn_s0=$M/b0/dqn_s0.pt" "agente:dqn_s1=$M/b0/dqn_s1.pt" "agente:dqn_s2=$M/b0/dqn_s2.pt"
}

# 3. Opción 3 (experimento aparte): E1 = red actual con 1 800 000 decisiones; E2 = red con información perfecta del futuro (rama
#    experimento-aprendizaje), y la regla clarividente como referencia.
cadena_e1() {
  entrenar e1_largo --recuperacion fcfs --escenarios todos --pasos 1800000 --puntos-control --salida $M/experimento/e1_largo_fcfs.pt
  tarea pc_e1 sh experimentos/aprendizaje.sh $M/experimento/e1_largo_fcfs.pt e1 fcfs 2
}

cadena_e2() {
  (cd "$EXP" && entrenar e2_oraculo --recuperacion fcfs --escenarios todos --pasos 600000 --puntos-control --salida salidas/modelos/e2_oraculo_fcfs.pt)
  (cd "$EXP" && tarea clarividente "$PY" scripts/experimentos.py evaluar --bloque aprendizaje_clarividente --metodos regla_clarividente \
    --recuperaciones fcfs $VAL --procesos 2)
  (cd "$EXP" && tarea pc_e2 sh "$BASE/experimentos/aprendizaje.sh" salidas/modelos/e2_oraculo_fcfs.pt e2 fcfs 2)
}

# 4. B2 nuevo (selección de la heurística): las otras cuatro heurísticas en las réplicas del B4 (antes B3), que ya tiene la más
#    cercana a la grúa. Prioridad baja: usa los núcleos que dejan libres las demás tareas.
cadena_seleccion() {
  tarea seleccion nice -n 19 "$PY" scripts/experimentos.py evaluar --bloque seleccion --escenarios todos \
    --metodos aleatoria basada_en_clases full_turnover mas_cercana_es --replicas 10 --tareas $D90 --procesos 2
}

cadena_aprendizaje &
cadena_referencias &
cadena_e1 &
cadena_e2 &
cadena_seleccion &
wait
echo "$(date '+%F %H:%M') comentarios.sh terminó"
