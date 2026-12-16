#!/bin/sh
# B0 con la regla FCFS entre accesibles (complemento del recálculo, decisión del usuario 2026-12-06): PPO semillas 1 y 2 (la 0 es E9a
# entre accesibles) y DQN semillas 0 a 2 en la GPU, 300 000 decisiones, evaluados en la validación en la parada y al final.
#   nohup sh experimentos/b0_accesible.sh > salidas/registros/b0_accesible.log 2>&1 &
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

for s in 1 2; do entrenar b0a_ppo_s$s "$PY" $M/b0a_ppo_s$s.pt 300000 --recuperacion fcfs_accesible --semilla $s $CFG & done
for s in 0 1 2; do entrenar b0a_dqn_s$s "$PYG" $M/b0a_dqn_s$s.pt 300000 --recuperacion fcfs_accesible --semilla $s --algoritmo dqn --dispositivo cuda \
  --cercania-inicial 10 --peso-bloqueo 1.0 --puntos-control --escenarios todos; done
wait
MET=""
for a in ppo_s0:salidas/modelos/e9/a_fcfs_accesible.pt ppo_s1:$M/b0a_ppo_s1.pt ppo_s2:$M/b0a_ppo_s2.pt dqn_s0:$M/b0a_dqn_s0.pt dqn_s1:$M/b0a_dqn_s1.pt dqn_s2:$M/b0a_dqn_s2.pt; do
  e=${a%%:*}; f=${a#*:}
  MET="$MET agente:${e}@parada=$(punto $f $P_acc) agente:${e}@final=$(punto $f 300000)"
done
tarea b0f_accesible "$PY" scripts/experimentos.py evaluar --bloque b0f_accesible --recuperaciones fcfs_accesible $VAL --procesos 3 --metodos $MET
echo "$(date '+%F %H:%M') termina b0 accesible"
