#!/bin/sh
# Continuación de e3.sh: A y C con la cercanía inicial en 0 (k = 0). En A, B y C, con k = 50, la capa de salida de la red llega a
# |w| ≈ 1,5 en 96 000 decisiones, así que su puntuación cambia en ~1,5 mientras que el término de cercanía separa a las candidatas en
# 50 × la diferencia de tiempo normalizado (5 a 25 para diferencias de 0,1 a 0,5): la red no alcanza a apartarse de la más cercana.
# Con k = 0 nada la ata; desde cero, sin oráculo, llegó a +12 % en 15 000 decisiones (curva de aprendizaje).
#   nohup sh experimentos/e3b.sh > salidas/registros/e3b.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=$(cd ../simulador-asrs && pwd)/.venv/bin/python
ESC=inventario_sintetico/real/0.7
M=salidas/modelos/e3; R=salidas/registros; mkdir -p $M $R
VAL="--escenarios $ESC --recuperaciones fcfs --replicas 2 --semilla-inicial 200001 --tareas 20000"
PASOS=150000

entrenar() {  # entrenar <variante> <info> <argumentos...>
  v=$1; info=$2; shift 2
  for intento in 1 2 3; do
    ASRS_INFO_SALIDA=$info "$PY" scripts/experimentos.py entrenar --pasos $PASOS --escenarios $ESC --recuperacion fcfs --puntos-control \
      --salida $M/$v.pt "$@" >> $R/e3_$v.log 2>&1 && return 0
    sleep 30
  done
  return 1
}

evaluar_pc() {
  v=$1; info=$2
  PUNTOS=$("$PY" -c "
import os
p = sorted(int(n[:-3]) for n in os.listdir('$M/$v.pt.pc') if n.endswith('.pt'))
print(' '.join(f'{x:07d}' for x in sorted({next(q for q in p if q >= m) for m in (0, 50000, 100000) if m <= p[-1]} | {p[-1]})))")
  METODOS=""; for p in $PUNTOS; do METODOS="$METODOS agente:$v@$p=$M/$v.pt.pc/$p.pt"; done
  ASRS_INFO_SALIDA=$info "$PY" scripts/experimentos.py evaluar --bloque e3_$v $VAL --metodos $METODOS --procesos 2 >> $R/e3_eval_$v.log 2>&1
}

echo "$(date '+%F %H:%M') inicia e3b"
(entrenar A0 oraculo --atribuir --cercania-inicial 0 && evaluar_pc A0 oraculo) &
(entrenar C0 estimada --atribuir --cercania-inicial 0 && evaluar_pc C0 estimada) &
wait
echo "$(date '+%F %H:%M') termina e3b"
