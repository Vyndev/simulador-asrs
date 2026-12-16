#!/bin/sh
# Recálculo de los bloques con el agente entrenado desde cero (decisión del usuario, 2026-12-07): PPO con pedidos conocidos
# (ASRS_INFO_SALIDA=anticipacion), recompensa atribuida propia, gamma 0,9, k = 0 y l = 0 iniciales (la red parte sin ninguna regla),
# 300 000 decisiones en los 27 escenarios, semilla 0. Usa los dos equipos:
#   - omarchy entrena con PPO el agente y las semillas 1 y 2 del B0 (experimentos/entrenar_cero_remoto.sh, lanzado aparte);
#   - la GPU de este equipo entrena DQN del B0 (semillas 0 a 2, cada regla), de a dos;
#   - las evaluaciones grandes se reparten entre los dos equipos con scripts/cluster.py (trabajador de omarchy por túnel SSH).
# La duración del agente se elige en la validación fija (parada temprana: el punto de control evaluado con mayor ventaja media sobre la
# más cercana a la grúa) y queda en $M/parada.txt. Resultados en archivos nuevos: e9cero_<rec> (curva de aprendizaje), b0c,
# b0c_accesible, b1c_<rec> (B1 reducido: el agente sin pedidos conocidos), b3c y b4c; no toca los anteriores. B3 y B4 evalúan solo al
# agente: la heurística ya está en b3f y b4f con las mismas semillas (comparación pareada).
# Se puede interrumpir y relanzar: los entrenamientos se reanudan y las evaluaciones corren solo lo que falta.
#   nohup sh experimentos/recalculo_cero.sh > salidas/registros/recalculo_cero.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python; PYG=$(cd ../simulador-asrs && pwd)/.venv-gpu/bin/python
R=salidas/registros; M=salidas/modelos/final_cero; E=salidas/modelos/e9; L=salidas/locks; X=salidas/experimentos; mkdir -p $R $M $L
OTRO=${ASRS_OTRO_EQUIPO:?defina ASRS_OTRO_EQUIPO con la dirección del segundo equipo}; REMOTO=asrs-trabajador-b3f/simulador-asrs; CLAVE=$(cat ../simulador-asrs/salidas/cluster/clave.txt)
export ASRS_INFO_SALIDA=anticipacion
CFG="--atribuir --propia --gamma 0.9 --cercania-inicial 0 --peso-bloqueo 1.0 --puntos-control --escenarios todos"
VAL="--escenarios todos --replicas 2 --semilla-inicial 200001 --tareas 20000"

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
puntos_curva() {  # puntos_curva <ruta.pt>: los puntos de control cercanos a 0, 10, 20, 50, 100, 200 y 300 mil decisiones
  "$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$1.pc') if n.endswith('.pt'))
print(' '.join(sorted({f'{min(p, key=lambda q: abs(q - m)):07d}' for m in (0, 10000, 20000, 50000, 100000, 200000, 300000)})))"
}
# cluster <bloque> <argumentos de evaluar...>: reparte el bloque entre este equipo (4 procesos) y omarchy (8). Relanza al que caiga.
cluster() {
  b=$1; shift
  while pgrep -f "^ssh .*-R 8770:127.0.0.1:8770" >/dev/null || pgrep -f "cluster.py coordinador" >/dev/null; do sleep 30; done
  echo "$(date '+%F %H:%M') inicia $b (clúster)"
  for intento in 1 2 3 4 5; do
    flock $L/$b.lock nice -n 5 "$PY" scripts/cluster.py coordinador --anfitrion 127.0.0.1 --bloque $b --procesos-locales 4 --clave $CLAVE "$@" \
      >> $R/${b}_cluster.log 2>&1 &
    c=$!; sleep 20
    while kill -0 $c 2>/dev/null; do
      ssh -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -R 8770:127.0.0.1:8770 $OTRO "cd ~/$REMOTO && ASRS_INFO_SALIDA=anticipacion \
        exec .venv/bin/python scripts/cluster.py trabajador --coordinador http://127.0.0.1:8770 --clave $CLAVE --procesos 8" >> $R/${b}_omarchy.log 2>&1
      kill -0 $c 2>/dev/null && sleep 20
    done
    wait $c && { echo "$(date '+%F %H:%M') termina $b"; return 0; }
    echo "$(date '+%F %H:%M') coordinador de $b caído, se relanza"; sleep 20
  done
  echo "$(date '+%F %H:%M') $b falló"; return 1
}
a_omarchy() { rsync -a "$@" $OTRO:$REMOTO/$M/; }

# DQN del B0 en la GPU, de a dos, desde ya.
for rec in fcfs fcfs_accesible; do
  ( for s in 0 1 2; do entrenar b0c_dqn_${rec}_s$s "$PYG" $M/b0_dqn_${rec}_s$s.pt 300000 --recuperacion $rec --semilla $s --algoritmo dqn \
      --dispositivo cuda --cercania-inicial 0 --peso-bloqueo 1.0 --puntos-control --escenarios todos; done ) &
done

# Entrenamientos con PPO de omarchy: espera a que terminen y trae los modelos.
echo "$(date '+%F %H:%M') espera a los entrenamientos de omarchy"
until ssh $OTRO "grep -q 'termina entrenar_cero_remoto' $REMOTO/salidas/registros/entrenar_cero_remoto.log" 2>/dev/null; do sleep 120; done
rsync -a "$OTRO:$REMOTO/$E/cero_fcfs.pt*" "$OTRO:$REMOTO/$E/cero_fcfs_accesible.pt*" $E/
rsync -a "$OTRO:$REMOTO/$M/b0_ppo_*" $M/
for f in $E/cero_fcfs.pt $E/cero_fcfs_accesible.pt $M/b0_ppo_fcfs_s1.pt $M/b0_ppo_fcfs_s2.pt $M/b0_ppo_fcfs_accesible_s1.pt $M/b0_ppo_fcfs_accesible_s2.pt; do
  completo $f 300000 || { echo "falta el entrenamiento completo de $f"; exit 1; }; done
echo "$(date '+%F %H:%M') modelos de omarchy traídos"

# Curva de aprendizaje del agente en la validación fija; de ella sale la parada.
for rec in fcfs fcfs_accesible; do
  MET=""; for p in $(puntos_curva $E/cero_$rec.pt); do MET="$MET agente:cero_$rec@$p=$E/cero_$rec.pt.pc/$p.pt"; done
  cluster e9cero_$rec --recuperaciones $rec $VAL --metodos $MET || exit 1
done
"$PY" - <<EOF || { echo "no se pudo elegir la parada"; exit 1; }
import re, pandas as pd
k = ["fuente", "variabilidad", "llenado", "recuperacion", "semilla"]
r = pd.read_csv("../simulador-asrs/salidas/experimentos/aprendizaje_ref.csv"); h = r[r.metodo == "mas_cercana_grua"].set_index(k).tiempo_total
with open("$M/parada.txt", "w") as f:
    for rec in ("fcfs", "fcfs_accesible"):
        d = pd.read_csv(f"$X/e9cero_{rec}.csv").set_index(k)
        d["v"] = 100 * (h.reindex(d.index) - d.tiempo_total) / h.reindex(d.index)
        m = d.groupby("metodo").v.agg(["mean", "count"]); m = m[m["count"] == 54]["mean"]
        mejor = m.idxmax(); pasos = int(re.search(r"@(\d+)", mejor).group(1))
        print(rec, pasos, round(m.max(), 2), file=f); print(rec, pasos, round(m.max(), 2))
EOF
P_fcfs=$(awk '$1=="fcfs"{print $2}' $M/parada.txt); P_acc=$(awk '$1=="fcfs_accesible"{print $2}' $M/parada.txt)
echo "$(date '+%F %H:%M') parada: fcfs $P_fcfs, fcfs_accesible $P_acc"
cp "$(punto $E/cero_fcfs.pt $P_fcfs)" $M/agente_fcfs.pt; cp "$(punto $E/cero_fcfs_accesible.pt $P_acc)" $M/agente_fcfs_accesible.pt
cp $E/cero_fcfs.pt.json $M/agente_fcfs.pt.json; cp $E/cero_fcfs_accesible.pt.json $M/agente_fcfs_accesible.pt.json
a_omarchy $M/agente_fcfs.pt $M/agente_fcfs_accesible.pt $M/agente_fcfs.pt.json $M/agente_fcfs_accesible.pt.json

# B1 reducido en este equipo (la salida estimada no pasa por el clúster): el agente sin pedidos conocidos, desde cero, misma duración.
cadena_b1() {
  for rec in fcfs fcfs_accesible; do
    P=$P_fcfs; [ $rec = fcfs_accesible ] && P=$P_acc
    (export ASRS_INFO_SALIDA=estimada; entrenar b1c_sin_pedidos_$rec "$PY" $M/b1_sin_pedidos_$rec.pt $P --recuperacion $rec $CFG \
      && tarea b1c_$rec "$PY" scripts/experimentos.py evaluar --bloque b1c_$rec --recuperaciones $rec $VAL --procesos 1 \
        --metodos "agente:sin_pedidos=$M/b1_sin_pedidos_$rec.pt") &
  done
  wait
}
cadena_b1 &

# B3, B4 y B0 por el clúster, uno tras otro.
cluster b3c --escenarios todos --replicas 7 --semilla-inicial 100011 --metodos "agente=$M/agente_{rec}.pt"
cluster b4c --escenarios todos --replicas 2 --semilla-inicial 300001 --tareas 20000 --metodos "agente=$M/agente_{rec}.pt"
listos_b0() { for rec in fcfs fcfs_accesible; do for s in 0 1 2; do completo $M/b0_dqn_${rec}_s$s.pt 300000 || return 1; done; done; }
until listos_b0; do sleep 300; done
a_omarchy -r $M/b0_dqn_*
for rec in fcfs fcfs_accesible; do
  P=$P_fcfs; [ $rec = fcfs_accesible ] && P=$P_acc
  MET="agente:ppo_s0@parada=$(punto $E/cero_$rec.pt $P)"
  for a in ppo_s1 ppo_s2 dqn_s0 dqn_s1 dqn_s2; do MET="$MET agente:${a}@parada=$(punto $M/b0_${a%_s*}_${rec}_${a#*_}.pt $P)"; done
  b=b0c; [ $rec = fcfs_accesible ] && b=b0c_accesible
  cluster $b --recuperaciones $rec $VAL --metodos $MET
done
wait
echo "$(date '+%F %H:%M') termina recálculo desde cero"
