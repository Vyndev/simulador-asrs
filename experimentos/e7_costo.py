"""E7 (EXPERIMENTO): la red aprende el costo propio de cada ubicación y el agente elige la de menor costo predicho.

Costo propio de una decisión = su almacenamiento + la recuperación de la unidad que ubicó + las reubicaciones que esa unidad provoca al
bloquear a otra (lo que el controlador cobra con la recompensa atribuida). Es una regresión supervisada sobre la experiencia, con mucho menos
ruido que la recompensa por intervalo de PPO: el blanco es lo que causó la decisión y nada más.

  recolectar <recuperación> <semilla inicial> <episodios> <salida.npz>   episodios con una política de comportamiento que explora
  entrenar <salida.pt> <datos.npz...>                                     red de 2 capas (64), pérdida de Huber
  (la evaluación usa `experimentos.py evaluar` con el método costo:<ruta.pt>, ver REFERENCIAS)

La información de salida es la estimada (ASRS_INFO_SALIDA=estimada): fila FCFS / tasa diaria del SKU.
"""
import os
import sys

os.environ.setdefault("ASRS_INFO_SALIDA", "estimada")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import numpy as np

import experimentos as ex

ESCALA = 100.0          # segundos: el costo queda del orden de 1
FRACCION_UTIL = 0.6     # solo las decisiones del primer 60 % del episodio: las del final no alcanzan a ver la salida de su unidad


class Registro:
    """Hace de recolector para la política: numera las decisiones y acumula lo que el controlador cobra a cada una."""

    def __init__(self):
        self.escalar_pasos = 0
        self.costos = []

    def cobrar(self, escalar_decision, escalar_tiempo):
        if 0 <= escalar_decision < len(self.costos):
            self.costos[escalar_decision] += escalar_tiempo


def recolectar(txt_rec, escalar_semilla0, escalar_episodios, txt_salida):
    rng = np.random.default_rng(escalar_semilla0)
    escenarios = ex.lista_de_escenarios("todos")
    X, Y = [], []
    for escalar_e in range(escalar_episodios):
        f, v, l = escenarios[escalar_e % len(escenarios)]
        escalar_semilla = int(escalar_semilla0 + escalar_e)
        sim, SA, S = ex.replica(f, v, l, escalar_semilla, 20000)
        registro = Registro()
        filas = []

        def comportamiento(vector_estado, matriz_caract, escalar_reloj=None):
            # Explora alrededor de las reglas: peso de bloqueo al azar (0, 0,3 o 1) y, con probabilidad 0,2, una de las 5 más cercanas
            if rng.random() < 0.2:
                orden = np.argsort(matriz_caract[:, 0])[:5]
                i = int(rng.choice(orden))
            else:
                i = int(np.argmin(matriz_caract[:, 0] + rng.choice((0.0, 0.3, 1.0)) * matriz_caract[:, -1]))
            filas.append(np.concatenate([vector_estado, matriz_caract[i]]).astype(np.float32))
            registro.costos.append(0.0)
            registro.escalar_pasos += 1
            return i

        def al_operar(politica, controlador):
            politica.decidir = comportamiento
            politica.registro = registro

        ex.correr(sim, SA, S, escalar_semilla, "agente", txt_rec, comportamiento, "completa", al_operar)
        n = int(len(filas) * FRACCION_UTIL)
        X.append(np.array(filas[:n])); Y.append(np.array(registro.costos[:n], dtype=np.float32) / ESCALA)
        print(f"{escalar_e + 1}/{escalar_episodios} {f} {v} {l} decisiones {len(filas)} costo medio {np.mean(registro.costos[:n]):.1f} s", flush=True)
    np.savez_compressed(txt_salida, X=np.concatenate(X), Y=np.concatenate(Y))


def entrenar(txt_salida, lista_datos):
    import torch
    import torch.nn as nn
    torch.manual_seed(0); torch.set_num_threads(4)
    datos = [np.load(r) for r in lista_datos]
    X = np.concatenate([d["X"] for d in datos]); Y = np.concatenate([d["Y"] for d in datos])
    perm = np.random.default_rng(0).permutation(len(X)); corte = int(0.9 * len(X))
    Xe, Ye, Xp, Yp = (torch.as_tensor(a) for a in (X[perm[:corte]], Y[perm[:corte]], X[perm[corte:]], Y[perm[corte:]]))
    red = nn.Sequential(nn.Linear(X.shape[1], 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(red.parameters(), lr=1e-3)
    print(f"{len(X)} ejemplos, costo medio {Y.mean() * ESCALA:.1f} s, desviación {Y.std() * ESCALA:.1f} s")
    for epoca in range(15):
        orden = torch.randperm(len(Xe))
        for i in range(0, len(Xe), 1024):
            b = orden[i:i + 1024]; opt.zero_grad()
            nn.functional.huber_loss(red(Xe[b]).squeeze(-1), Ye[b]).backward(); opt.step()
        with torch.no_grad():
            pred = red(Xp).squeeze(-1)
            r2 = 1 - ((pred - Yp) ** 2).mean() / Yp.var()
        print(f"época {epoca}: R² en datos apartados {float(r2):.3f}", flush=True)
    torch.save(red.state_dict(), txt_salida)


def decisor_costo(txt_ruta):
    # La candidata de menor costo predicho, con la red evaluada en NumPy
    import torch
    dic = torch.load(txt_ruta)
    w1, b1, w2, b2, w3, b3 = (dic[k].numpy() for k in ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"))

    def decidir(vector_estado, matriz_caract, escalar_reloj=None):
        entrada = np.concatenate([np.broadcast_to(vector_estado, (len(matriz_caract), len(vector_estado))), matriz_caract], axis=1)
        return int(np.argmin(np.tanh(np.tanh(entrada @ w1.T + b1) @ w2.T + b2) @ w3[0] + b3[0]))
    return decidir


if __name__ == "__main__":
    if sys.argv[1] == "recolectar":
        recolectar(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        entrenar(sys.argv[2], sys.argv[3:])
