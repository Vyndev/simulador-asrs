"""Gráfica en vivo de la prueba E3 (experimentos/e3.sh): ventaja frente a la heurística en cada episodio de entrenamiento de las
variantes A, B y C, con las reglas de referencia y, cuando existan, los puntos de control evaluados en las semillas de validación.
    python experimentos/monitor_e3.py        y abrir http://127.0.0.1:8765
Solo lee los registros y los CSV; no toca las corridas."""
import csv
import glob
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = os.path.join(BASE, "salidas", "registros")
EXP = os.path.join(BASE, "salidas", "experimentos")
PUERTO = 8765
VARIANTES = {"C": ("e3_C", "E3 C · estimada + atribuida, k 50"), "C0": ("e3_C0", "E3 C0 · estimada + atribuida, k 0"),
             "a": ("e4_a", "E4a · parte de D, propia, γ 0,9, k 10"), "b": ("e4_b", "E4b · parte de D, propia, γ 0,9, k 3"),
             "c": ("e4_c", "E4c · parte de D, atribuida, γ 0,99, k 10"), "d": ("e4_d", "E4d · como E4a, otra semilla"),
             "e": ("e4_e", "E4e · parte de la más cercana, propia, k 10"), "f": ("e4_f", "E4f · parte de la más cercana, propia, k 3")}


def _filas(ruta):
    try:
        with open(ruta, newline="") as f:
            return [r for r in csv.DictReader(f) if r.get("tiempo_total")]
    except OSError:
        return []


def datos():
    ref = {}
    for r in _filas(os.path.join(EXP, "e3_ref.csv")) + [dict(r, metodo="regla_estimada") for r in _filas(os.path.join(EXP, "e3_D.csv"))]:
        ref.setdefault(r["metodo"], []).append(float(r["tiempo_total"]))
    ref = {k: sum(v) / len(v) for k, v in ref.items()}
    h = ref.get("mas_cercana_grua")
    ventaja = (lambda t: 100 * (h - t) / h) if h else (lambda t: None)
    series = {}
    for v in VARIANTES:
        puntos = []
        try:
            for linea in open(os.path.join(REG, f"{VARIANTES[v][0]}.log")):
                if linea.startswith("{"):
                    d = json.loads(linea)
                    puntos.append({"pasos": d["pasos"], "ventaja": ventaja(d["tiempo_total"]), "semilla": d["semilla"], "minutos": round(d["segundos"] / 60)})
        except OSError:
            pass
        val = {}
        for r in _filas(os.path.join(EXP, f"{VARIANTES[v][0]}.csv")):
            m = re.search(r"@(\d+)", r["metodo"])
            if m:
                val.setdefault(int(m.group(1)), []).append(float(r["tiempo_total"]))
        validacion = [{"pasos": p, "ventaja": ventaja(sum(t) / len(t)), "n": len(t)} for p, t in sorted(val.items())]
        series[v] = {"nombre": VARIANTES[v][1], "entrenamiento": puntos, "validacion": validacion}
    nombres = {"cercana_sin_regla": "Candidata más cercana (sin red)", "regla_estimada": "D · regla con salida estimada (sin red)",
               "regla_clarividente": "Clarividente (conoce el futuro)"}
    referencias = [{"nombre": n, "ventaja": ventaja(ref[k])} for k, n in nombres.items() if k in ref and h]
    return {"series": series, "referencias": referencias, "pasos_meta": 150000}


class Manejador(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/datos"):
            cuerpo, tipo = json.dumps(datos()).encode(), "application/json"
        else:
            cuerpo, tipo = open(os.path.join(os.path.dirname(__file__), "monitor_e3.html"), "rb").read(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"http://127.0.0.1:{PUERTO}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PUERTO), Manejador).serve_forever()
