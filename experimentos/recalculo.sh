#!/bin/sh
# Recálculo de los bloques con el agente final (docs/2026-12-05-comentarios-directores.md, «Diseño experimental del recálculo» y
# «Enfoque final»). Agente final: PPO con pedidos conocidos (ASRS_INFO_SALIDA=anticipacion), recompensa atribuida propia, gamma 0,9,
# k = 10 y l = 10 iniciales, entrenado en los 27 escenarios (E9a, semilla 0); la duración se eligió en la validación fija (parada
# temprana) y queda en salidas/modelos/final/parada.txt como «fcfs <decisiones>» y «fcfs_accesible <decisiones>».
# Todo se puede interrumpir y relanzar con el mismo comando: los entrenamientos se reanudan y las evaluaciones corren solo lo que falta.
#   nohup sh experimentos/recalculo.sh > salidas/registros/recalculo.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
BASE=$(pwd); PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python; PYG=$(cd ../simulador-asrs && pwd)/.venv-gpu/bin/python
R=salidas/registros; M=salidas/modelos/final; L=salidas/locks; mkdir -p $R $M $L
export ASRS_INFO_SALIDA=anticipacion
CFG="--atribuir --propia --gamma 0.9 --cercania-inicial 10 --peso-bloqueo 1.0 --puntos-control --escenarios todos"
VAL="--escenarios todos --replicas 2 --semilla-inicial 200001 --tareas 20000"
D90=129600
P_fcfs=$(awk '$1=="fcfs"{print $2}' $M/parada.txt); P_acc=$(awk '$1=="fcfs_accesible"{print $2}' $M/parada.txt)
[ -n "$P_fcfs" ] && [ -n "$P_acc" ] || { echo "falta $M/parada.txt"; exit 1; }

tarea() { n=$1; shift; echo "$(date '+%F %H:%M') inicia $n"
  if flock "$L/$n.lock" "$@" >> "$R/$n.log" 2>&1; then echo "$(date '+%F %H:%M') termina $n"; else echo "$(date '+%F %H:%M') $n falló, ver $R/$n.log"; return 1; fi; }
completo() { "$PY" -c "import json, sys; c = json.load(open('$1.json'))['curva']; sys.exit(0 if c and c[-1]['pasos'] >= $2 else 1)" 2>/dev/null; }
entrenar() {  # entrenar <nombre> <python> <salida.pt> <decisiones> <argumentos...>
  n=$1; py=$2; salida=$3; pasos=$4; shift 4
  for intento in 1 2 3 4 5; do completo "$salida" "$pasos" && return 0
    tarea "$n" "$py" scripts/experimentos.py entrenar --pasos "$pasos" --salida "$salida" "$@" || sleep 60; done
  completo "$salida" "$pasos"
}
punto() {  # punto <ruta.pt> <decisiones>: el punto de control más cercano a esas decisiones
  "$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$1.pc') if n.endswith('.pt'))
print(f'$1.pc/{min(p, key=lambda q: abs(q - $2)):07d}.pt')"
}

# Agentes finales: los puntos de control elegidos de E9a
cp "$(punto salidas/modelos/e9/a_fcfs.pt $P_fcfs)" $M/agente_fcfs.pt
cp "$(punto salidas/modelos/e9/a_fcfs_accesible.pt $P_acc)" $M/agente_fcfs_accesible.pt
cp salidas/modelos/e9/a_fcfs.pt.json $M/agente_fcfs.pt.json; cp salidas/modelos/e9/a_fcfs_accesible.pt.json $M/agente_fcfs_accesible.pt.json

# B0: PPO (semillas 1 y 2; la 0 es E9a) y DQN (semillas 0 a 2, en la GPU de a uno), 300 000 decisiones, FCFS estricta, misma
# información y punto de partida; cada uno se evalúa en la validación en el punto de la parada temprana y al final.
cadena_b0() {
  for s in 1 2; do entrenar b0f_ppo_s$s "$PY" $M/b0_ppo_s$s.pt 300000 --recuperacion fcfs --semilla $s $CFG & done
  for s in 0 1 2; do entrenar b0f_dqn_s$s "$PYG" $M/b0_dqn_s$s.pt 300000 --recuperacion fcfs --semilla $s --algoritmo dqn --dispositivo cuda \
    --cercania-inicial 10 --peso-bloqueo 1.0 --puntos-control --escenarios todos; done
  wait
  MET=""
  for a in ppo_s0:salidas/modelos/e9/a_fcfs.pt ppo_s1:$M/b0_ppo_s1.pt ppo_s2:$M/b0_ppo_s2.pt dqn_s0:$M/b0_dqn_s0.pt dqn_s1:$M/b0_dqn_s1.pt dqn_s2:$M/b0_dqn_s2.pt; do
    e=${a%%:*}; f=${a#*:}
    MET="$MET agente:${e}@parada=$(punto $f $P_fcfs) agente:${e}@final=$(punto $f 300000)"
  done
  tarea b0f "$PY" scripts/experimentos.py evaluar --bloque b0f --recuperaciones fcfs $VAL --procesos 3 --metodos $MET
}

# B1: ablación con la configuración final y la duración elegida, FCFS estricta; «sin pedidos» usa la salida estimada con la historia.
cadena_b1() {
  for a in sin_rotacion sin_historia sin_estanteria; do entrenar b1f_$a "$PY" $M/b1_$a.pt $P_fcfs --recuperacion fcfs --ablacion $a $CFG & done
  (export ASRS_INFO_SALIDA=estimada; entrenar b1f_sin_pedidos "$PY" $M/b1_sin_pedidos.pt $P_fcfs --recuperacion fcfs $CFG) &
  wait
  tarea b1f "$PY" scripts/experimentos.py evaluar --bloque b1f --recuperaciones fcfs --replicas 10 --tareas $D90 --procesos 2 \
    --metodos mas_cercana_grua "agente:completa=$M/agente_fcfs.pt" "agente:sin_rotacion=$M/b1_sin_rotacion.pt,sin_rotacion" \
    "agente:sin_historia=$M/b1_sin_historia.pt,sin_historia" "agente:sin_estanteria=$M/b1_sin_estanteria.pt,sin_estanteria"
  (export ASRS_INFO_SALIDA=estimada; tarea b1f_sin_pedidos_eval "$PY" scripts/experimentos.py evaluar --bloque b1f_sin_pedidos --recuperaciones fcfs \
    --replicas 10 --tareas $D90 --procesos 1 --metodos "agente:sin_pedidos=$M/b1_sin_pedidos.pt")
}

# B3: agente frente a la más cercana a la grúa, 27 escenarios × 2 reglas × 7 réplicas, un año, semillas 100 011 a 100 017.
cadena_b3() {
  tarea b3f "$PY" scripts/experimentos.py evaluar --bloque b3f --escenarios todos --replicas 7 --semilla-inicial 100011 --procesos 4 \
    --metodos mas_cercana_grua "agente=$M/agente_{rec}.pt"
}

echo "$(date '+%F %H:%M') inicia recálculo (parada: fcfs $P_fcfs, fcfs_accesible $P_acc)"
cadena_b0 & cadena_b1 & cadena_b3 &
wait
echo "$(date '+%F %H:%M') termina recálculo"
