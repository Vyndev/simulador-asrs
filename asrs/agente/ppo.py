"""PPO de un solo archivo al estilo CleanRL (Huang et al., 2022, ppo.py), adaptado a la acción del capítulo 9.

Cambios respecto de ppo.py de CleanRL, y solo estos:
1. Red por candidata (ec. 9.8): y_c = f(s_t, z_c; w) con los mismos pesos para todas las candidatas; la política es una categórica sobre
   las puntuaciones. El crítico usa s_t y el promedio de las capas ocultas de las candidatas, de modo que su entrada tiene tamaño fijo.
2. El simulador llama al agente (`Recolector.decidir`) en cada decisión, en lugar de un entorno con `step`. La recompensa de una decisión
   es el tiempo de la grúa hasta la decisión siguiente (ec. 9.9), que se conoce cuando llega esa decisión.
3. La cantidad de candidatas cambia en cada decisión: al optimizar se rellenan hasta la mayor del lote y se enmascaran.
4. La puntuación suma un término de cercanía, -k por el tiempo de viaje de la candidata (k se aprende). La red parte así de la política
   "la candidata más cercana" y aprende cuándo apartarse de ella, en lugar de redescubrir la cercanía desde pesos al azar.
5. Recompensa atribuida (opcional, `atribuir=True`): el tiempo de recuperar un ítem y el de reubicarlo cuando bloquea se cobran a la
   decisión que lo ubicó, en lugar de al intervalo en que ocurren. La suma de las recompensas sigue siendo menos el tiempo total, pero cada
   decisión recibe los costos que causa días después, que con gamma < 1 quedaban fuera de su horizonte. Como esos cobros llegan tarde, la
   optimización se hace al terminar cada episodio, en tramos de `n_pasos` decisiones.
"""
import numpy as np
import torch
import torch.nn as nn

from asrs.agente.politica import DIM_CANDIDATA, DIM_ESTADO

ESCALA_RECOMPENSA = 100.0  # segundos: la recompensa queda del orden de 1
CERCANIA_INICIAL = 50.0    # k inicial: con el tiempo normalizado a [0, 1], la política inicial se concentra en las candidatas cercanas


class RedCandidatas(nn.Module):
    def __init__(self, escalar_oculta=64, escalar_cercania=CERCANIA_INICIAL, dim_candidata=DIM_CANDIDATA, escalar_bloqueo=0.0):
        super().__init__()
        self.dim_candidata = dim_candidata
        self.codificador = nn.Sequential(nn.Linear(DIM_ESTADO + dim_candidata, escalar_oculta), nn.Tanh(),
                                         nn.Linear(escalar_oculta, escalar_oculta), nn.Tanh())
        self.puntuacion = nn.Linear(escalar_oculta, 1)
        with torch.no_grad():
            self.puntuacion.weight.mul_(0.01)  # como la capa de salida del actor en CleanRL: al inicio manda el término de cercanía
            self.puntuacion.bias.zero_()
        self.cercania = nn.Parameter(torch.tensor(float(escalar_cercania)))  # 0: la red parte de una elección casi uniforme entre candidatas
        # EXPERIMENTO E4: -l por la marca «la unidad de atrás sale antes que la nueva» (última columna). Con l = k·w la política inicial
        # es la regla de la salida (más cercana con penalización w por bloquear) y la red aprende lo que esa regla no capta
        self.bloqueo = nn.Parameter(torch.tensor(float(escalar_bloqueo)))
        self.critico = nn.Sequential(nn.Linear(DIM_ESTADO + escalar_oculta, escalar_oculta), nn.Tanh(), nn.Linear(escalar_oculta, 1))

    def forward(self, estado, candidatas, mascara):
        # estado (B, DIM_ESTADO), candidatas (B, M, DIM_CANDIDATA), mascara (B, M) -> puntuaciones (B, M) y valor (B)
        entrada = torch.cat([estado.unsqueeze(1).expand(-1, candidatas.shape[1], -1), candidatas], dim=2)
        oculta = self.codificador(entrada)
        puntuaciones = (self.puntuacion(oculta).squeeze(-1) - self.cercania * candidatas[:, :, 0] - self.bloqueo * candidatas[:, :, -1]).masked_fill(~mascara, -1e9)
        peso = mascara.float().unsqueeze(-1)
        resumen = (oculta * peso).sum(1) / peso.sum(1).clamp(min=1.0)
        return puntuaciones, self.critico(torch.cat([estado, resumen], dim=1)).squeeze(-1)

    def de_una(self, vector_estado, matriz_caract):
        estado = torch.as_tensor(vector_estado).unsqueeze(0)
        candidatas = torch.as_tensor(matriz_caract).unsqueeze(0)
        puntuaciones, valor = self(estado, candidatas, torch.ones(candidatas.shape[:2], dtype=torch.bool))
        return puntuaciones[0], valor[0]


def decisor(red):
    # Política entrenada: la candidata de mayor puntuación. La red se evalúa con NumPy, que para una sola decisión es más rápido que torch
    (w1, b1), (w2, b2) = [(capa.weight.detach().numpy().T.copy(), capa.bias.detach().numpy().copy()) for capa in (red.codificador[0], red.codificador[2])]
    w3 = red.puntuacion.weight.detach().numpy()[0].copy()
    k = float(red.cercania.detach())
    l = float(red.bloqueo.detach())

    def decidir(vector_estado, matriz_caract, escalar_reloj=None):
        entrada = np.concatenate([np.broadcast_to(vector_estado, (len(matriz_caract), len(vector_estado))), matriz_caract], axis=1)
        return int(np.argmax(np.tanh(np.tanh(entrada @ w1 + b1) @ w2 + b2) @ w3 - k * matriz_caract[:, 0] - l * matriz_caract[:, -1]))
    decidir.dim_candidata = red.dim_candidata
    return decidir


def red_desde_archivo(txt_ruta):
    # Carga una red guardada; la cantidad de columnas de las candidatas sale del archivo (los modelos sin características de salida tienen DIM_CANDIDATA)
    estado = torch.load(txt_ruta)
    estado.setdefault("bloqueo", torch.tensor(0.0))  # modelos anteriores al E4
    red = RedCandidatas(escalar_oculta=estado["codificador.0.weight"].shape[0], dim_candidata=estado["codificador.0.weight"].shape[1] - DIM_ESTADO)
    red.load_state_dict(estado)
    return red



def _rellenar(lista_caract):
    escalar_max = max(len(m) for m in lista_caract)
    candidatas = torch.zeros((len(lista_caract), escalar_max, lista_caract[0].shape[1]))
    mascara = torch.zeros((len(lista_caract), escalar_max), dtype=torch.bool)
    for i, matriz in enumerate(lista_caract):
        candidatas[i, :len(matriz)] = torch.as_tensor(matriz)
        mascara[i, :len(matriz)] = True
    return candidatas, mascara


class Recolector:
    """Decide con la política actual, guarda las transiciones y actualiza la red cada `n_pasos` decisiones (PPO con GAE)."""

    def __init__(self, red, semilla=0, n_pasos=2048, tam_lote=64, n_epocas=10, lr=3e-4, gamma=0.99, gae_lambda=0.95, clip=0.2,
                 coef_entropia=0.01, coef_valor=0.5, norma_max=0.5, pasos_totales=None, atribuir=False, propia=False):
        self.red = red
        self.atribuir = atribuir
        # EXPERIMENTO E4, recompensa propia: cada decisión recibe solo lo que se le cobró (su almacenamiento, la recuperación de su unidad
        # y las reubicaciones que esa unidad provoca); el resto del intervalo, que ninguna decisión del episodio causó, se descarta
        self.propia = propia
        self.escalar_base = 0           # número de la primera decisión del episodio en curso (recompensa atribuida)
        self.escalar_compensacion = 0.0  # tiempo del intervalo abierto que ya se cobró a otra decisión
        self.listos = []                # transiciones con ventaja y retorno, listas para optimizar (recompensa atribuida)
        self.optimizador = torch.optim.Adam(red.parameters(), lr=lr, eps=1e-5)
        self.hp = dict(n_pasos=n_pasos, tam_lote=tam_lote, n_epocas=n_epocas, gamma=gamma, gae_lambda=gae_lambda, clip=clip,
                       coef_entropia=coef_entropia, coef_valor=coef_valor, norma_max=norma_max)
        self.generador = np.random.default_rng(semilla)
        self.escalar_lr, self.pasos_totales = lr, pasos_totales
        self.escalar_pasos = 0
        self.escalar_reloj_previo = None
        self._vaciar()

    def _vaciar(self):
        self.estados, self.caracts, self.acciones, self.logps, self.valores, self.recompensas, self.fines = [], [], [], [], [], [], []
        self.ajustes = []

    def cobrar(self, escalar_decision, escalar_tiempo):
        # Pasa el tiempo que causó un ítem del intervalo en que ocurre a la decisión que lo ubicó, si es del episodio en curso
        escalar_i = escalar_decision - self.escalar_base
        if self.atribuir and 0 <= escalar_i < len(self.ajustes):
            self.ajustes[escalar_i] -= escalar_tiempo / ESCALA_RECOMPENSA
            self.escalar_compensacion += escalar_tiempo

    def _cerrar_transicion(self, escalar_reloj, booleano_fin):
        # La recompensa de la decisión anterior es el tiempo de la grúa transcurrido desde ella (ec. 9.9)
        if self.escalar_reloj_previo is not None:
            self.recompensas.append(-(escalar_reloj - self.escalar_reloj_previo - self.escalar_compensacion) / ESCALA_RECOMPENSA)
            self.fines.append(float(booleano_fin))
        self.escalar_compensacion = 0.0

    def decidir(self, vector_estado, matriz_caract, escalar_reloj):
        with torch.no_grad():
            puntuaciones, valor = self.red.de_una(vector_estado, matriz_caract)
            distribucion = torch.distributions.Categorical(logits=puntuaciones)
            accion = distribucion.sample()
            logp = distribucion.log_prob(accion)
        self._cerrar_transicion(escalar_reloj, False)
        if not self.atribuir and len(self.recompensas) >= self.hp["n_pasos"]:
            self._actualizar(float(valor))
        self.estados.append(vector_estado); self.caracts.append(matriz_caract); self.acciones.append(int(accion))
        self.logps.append(float(logp)); self.valores.append(float(valor)); self.ajustes.append(0.0)
        self.escalar_reloj_previo = escalar_reloj
        self.escalar_pasos += 1
        return int(accion)

    def terminar_episodio(self, escalar_reloj):
        self._cerrar_transicion(escalar_reloj, True)
        self.escalar_reloj_previo = None
        if self.atribuir:
            self._cerrar_episodio_atribuido()
        elif len(self.recompensas) >= self.hp["n_pasos"]:
            self._actualizar(0.0)

    def _ventajas(self, recompensas, valores, fines, escalar_valor_siguiente):
        # GAE (Schulman et al., 2016), como en CleanRL
        hp, n = self.hp, len(recompensas)
        ventajas = np.zeros(n)
        acumulada = 0.0
        for i in reversed(range(n)):
            siguiente = escalar_valor_siguiente if i == n - 1 else valores[i + 1]
            delta = recompensas[i] + hp["gamma"] * siguiente * (1.0 - fines[i]) - valores[i]
            acumulada = delta + hp["gamma"] * hp["gae_lambda"] * (1.0 - fines[i]) * acumulada
            ventajas[i] = acumulada
        return ventajas

    def _cerrar_episodio_atribuido(self):
        # Con el episodio cerrado ya llegaron todos los cobros: la recompensa de cada decisión es su intervalo más lo que se le cobró
        n = len(self.recompensas)
        recompensas = np.array(self.ajustes[:n]) if self.propia else np.array(self.recompensas) + np.array(self.ajustes[:n])
        valores, fines = np.array(self.valores[:n]), np.array(self.fines)
        ventajas = self._ventajas(recompensas, valores, fines, 0.0)
        retornos = ventajas + valores
        for i in range(n):
            self.listos.append((self.estados[i], self.caracts[i], self.acciones[i], self.logps[i], ventajas[i], retornos[i]))
        self._vaciar()
        self.escalar_base = self.escalar_pasos
        while len(self.listos) >= self.hp["n_pasos"]:
            tramo, self.listos = self.listos[:self.hp["n_pasos"]], self.listos[self.hp["n_pasos"]:]
            estados, caracts, acciones, logps, ventajas, retornos = zip(*tramo)
            self._optimizar(list(estados), list(caracts), list(acciones), list(logps), np.array(ventajas), np.array(retornos))

    def _actualizar(self, escalar_valor_siguiente):
        n = len(self.recompensas)
        recompensas, fines, valores = np.array(self.recompensas), np.array(self.fines), np.array(self.valores[:n])
        ventajas = self._ventajas(recompensas, valores, fines, escalar_valor_siguiente)
        self._optimizar(self.estados[:n], self.caracts[:n], self.acciones[:n], self.logps[:n], ventajas, ventajas + valores)
        self._vaciar()

    def _optimizar(self, lista_estados, lista_caracts, lista_acciones, lista_logps, ventajas, retornos):
        hp, n = self.hp, len(lista_estados)
        if self.pasos_totales:
            # La tasa de aprendizaje baja linealmente hasta cero (como en CleanRL): la política final queda estable
            self.optimizador.param_groups[0]["lr"] = self.escalar_lr * max(1.0 - self.escalar_pasos / self.pasos_totales, 0.0)
        retornos = torch.as_tensor(retornos, dtype=torch.float32)
        ventajas = torch.as_tensor(ventajas, dtype=torch.float32)
        estados = torch.as_tensor(np.array(lista_estados))
        acciones = torch.as_tensor(lista_acciones)
        logps = torch.as_tensor(lista_logps, dtype=torch.float32)
        for _ in range(hp["n_epocas"]):
            indices = self.generador.permutation(n)
            for inicio in range(0, n, hp["tam_lote"]):
                lote = indices[inicio:inicio + hp["tam_lote"]]
                candidatas, mascara = _rellenar([lista_caracts[i] for i in lote])
                puntuaciones, valor_nuevo = self.red(estados[lote], candidatas, mascara)
                distribucion = torch.distributions.Categorical(logits=puntuaciones)
                razon = (distribucion.log_prob(acciones[lote]) - logps[lote]).exp()
                v = ventajas[lote]
                v = (v - v.mean()) / (v.std() + 1e-8)
                perdida_politica = torch.max(-v * razon, -v * razon.clamp(1 - hp["clip"], 1 + hp["clip"])).mean()
                perdida_valor = 0.5 * ((valor_nuevo - retornos[lote]) ** 2).mean()
                perdida = perdida_politica + hp["coef_valor"] * perdida_valor - hp["coef_entropia"] * distribucion.entropy().mean()
                self.optimizador.zero_grad()
                perdida.backward()
                nn.utils.clip_grad_norm_(self.red.parameters(), hp["norma_max"])
                self.optimizador.step()
