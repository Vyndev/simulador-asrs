"""DQN de un solo archivo al estilo CleanRL (Huang et al., 2022, dqn.py), con la misma red por candidata que el PPO.

La puntuación de cada candidata es su valor Q(s, c) (ec. 9.8). Como en `ppo.py`, el simulador llama a `decidir` en cada decisión y la
recompensa de una decisión se conoce cuando llega la siguiente. El objetivo usa una red aparte que se copia cada `frecuencia_objetivo` pasos.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from asrs.agente.ppo import ESCALA_RECOMPENSA, _rellenar


class RecolectorDQN:
    def __init__(self, red, semilla=0, pasos_totales=1_000_000, lr=1e-4, gamma=0.99, tam_memoria=100_000, tam_lote=128, inicio=10_000,
                 frecuencia_entrenar=4, frecuencia_objetivo=2_000, epsilon_final=0.05, fraccion_exploracion=0.3, dispositivo="cpu", **_):
        self.red = red
        # Con GPU, el entrenamiento usa una copia de la red en ese dispositivo (y la red objetivo también vive ahí); las decisiones una a
        # una siguen en CPU con `red`, que se sincroniza después de cada paso de entrenamiento. En CPU, `red_opt` es la misma red
        self.dispositivo = torch.device(dispositivo)
        self.red_opt = red if self.dispositivo.type == "cpu" else copy.deepcopy(red).to(self.dispositivo)
        self.red_objetivo = copy.deepcopy(self.red_opt)
        self.optimizador = torch.optim.Adam(self.red_opt.parameters(), lr=lr)
        self.hp = dict(gamma=gamma, tam_memoria=tam_memoria, tam_lote=tam_lote, inicio=inicio, frecuencia_entrenar=frecuencia_entrenar,
                       frecuencia_objetivo=frecuencia_objetivo, epsilon_final=epsilon_final, pasos_exploracion=fraccion_exploracion * pasos_totales)
        self.generador = np.random.default_rng(semilla)
        self.memoria = []          # transiciones (estado, candidatas, acción, recompensa, estado siguiente, candidatas siguientes, fin)
        self.escalar_posicion = 0
        self.escalar_pasos = 0
        self.previa = None         # (estado, candidatas, acción, reloj) de la decisión anterior, a la espera de su recompensa

    def _guardar(self, escalar_reloj, vector_estado, matriz_caract, booleano_fin):
        if self.previa is None:
            return
        estado, caract, accion, reloj = self.previa
        transicion = (estado, caract, accion, -(escalar_reloj - reloj) / ESCALA_RECOMPENSA, vector_estado, matriz_caract, float(booleano_fin))
        if len(self.memoria) < self.hp["tam_memoria"]:
            self.memoria.append(transicion)
        else:
            self.memoria[self.escalar_posicion] = transicion
        self.escalar_posicion = (self.escalar_posicion + 1) % self.hp["tam_memoria"]

    def decidir(self, vector_estado, matriz_caract, escalar_reloj):
        self._guardar(escalar_reloj, vector_estado, matriz_caract, False)
        escalar_epsilon = max(self.hp["epsilon_final"], 1.0 - (1.0 - self.hp["epsilon_final"]) * self.escalar_pasos / self.hp["pasos_exploracion"])
        if self.generador.random() < escalar_epsilon:
            accion = int(self.generador.integers(len(matriz_caract)))
        else:
            with torch.no_grad():
                accion = int(self.red.de_una(vector_estado, matriz_caract)[0].argmax())
        self.previa = (vector_estado, matriz_caract, accion, escalar_reloj)
        self.escalar_pasos += 1
        if self.escalar_pasos > self.hp["inicio"] and self.escalar_pasos % self.hp["frecuencia_entrenar"] == 0:
            self._entrenar()
        if self.escalar_pasos % self.hp["frecuencia_objetivo"] == 0:
            self.red_objetivo.load_state_dict(self.red_opt.state_dict())
        return accion

    def terminar_episodio(self, escalar_reloj):
        if self.previa is not None:
            self._guardar(escalar_reloj, self.previa[0], self.previa[1], True)
        self.previa = None

    def _entrenar(self):
        d = self.dispositivo
        lote = [self.memoria[i] for i in self.generador.integers(len(self.memoria), size=self.hp["tam_lote"])]
        estados = torch.as_tensor(np.array([t[0] for t in lote])).to(d)
        candidatas, mascara = (x.to(d) for x in _rellenar([t[1] for t in lote]))
        acciones = torch.as_tensor([t[2] for t in lote]).to(d)
        recompensas = torch.as_tensor([t[3] for t in lote], dtype=torch.float32).to(d)
        estados_sig = torch.as_tensor(np.array([t[4] for t in lote])).to(d)
        candidatas_sig, mascara_sig = (x.to(d) for x in _rellenar([t[5] for t in lote]))
        fines = torch.as_tensor([t[6] for t in lote], dtype=torch.float32).to(d)
        with torch.no_grad():
            q_siguiente = self.red_objetivo(estados_sig, candidatas_sig, mascara_sig)[0].max(dim=1).values
            objetivo = recompensas + self.hp["gamma"] * q_siguiente * (1.0 - fines)
        q = self.red_opt(estados, candidatas, mascara)[0].gather(1, acciones.unsqueeze(1)).squeeze(1)
        perdida = nn.functional.smooth_l1_loss(q, objetivo)
        self.optimizador.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(self.red_opt.parameters(), 10.0)
        self.optimizador.step()
        if self.red_opt is not self.red:
            self.red.load_state_dict(self.red_opt.state_dict())
