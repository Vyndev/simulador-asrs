"""Política de asignación del agente (capítulo 9): en cada decisión arma el estado y las candidatas y delega la elección.

`decidir(estado, candidatas, reloj) -> posición de la candidata elegida`. Con una red entrenada, la función es `ppo.decisor(red)`;
al entrenar, es el recolector de `ppo.py`, que además guarda la transición. No necesita torch.
"""
import os
from bisect import bisect_right

import numpy as np

from asrs.agente.candidatos import celdas_candidatas
from asrs.agente.perfil import EPSILON_TASA, perfil_de_skus
from asrs.config import TAREAS_POR_CORRIDA
from asrs.dominio.item import Item
from asrs.politicas.asignacion import PoliticaAsignacion

DIM_PERFIL = 3
# EXPERIMENTO (rama experimento-aprendizaje): variables de información perfecta del futuro (oráculo). Con FCFS estricta, la unidad de
# rango r de un SKU (r unidades más antiguas en la estantería) sale en la (r+1)-ésima recuperación futura de ese SKU en la lista.
#   estado: tareas hasta la salida de la unidad por ubicar
#   candidata: tareas hasta la salida de la unidad que quedaría bloqueada, y 1 si esa unidad sale antes que la nueva (bloquearla cuesta una reubicación)
# Sin oráculo (llenado inicial o sin lista), las tres valen 0.
HORIZONTE_ORACULO = 20_000
# Fuente de esas variables (variable de entorno ASRS_INFO_SALIDA):
#   oraculo   la lista futura (información perfecta, no se puede usar en un almacén real)
#   estimada  lo que se puede saber al decidir: con FCFS, una unidad con r más antiguas de su SKU sale en unos (r + 1) / tasa días,
#             con la tasa diaria de recuperaciones del perfil del SKU; los días se pasan a tareas con TAREAS_POR_DIA
INFO_SALIDA = os.environ.get("ASRS_INFO_SALIDA", "oraculo")
TAREAS_POR_DIA = TAREAS_POR_CORRIDA / 365  # 1 440: la instancia del capítulo 6
#   horizonte:H  la lista solo de las próximas H tareas (p. ej., los pedidos del día ya conocidos); más allá, la estimada, al menos H
#   tasa_real:H  como la estimada, pero con la tasa verdadera de cada SKU en las próximas H tareas (pronóstico perfecto de la demanda,
#                sin saber el orden de los pedidos): cota de lo que puede dar el mejor pronóstico de demanda
#   intradia:η  como la estimada, pero la tasa de hoy se corrige con las recuperaciones ya observadas hoy: la mezcla del día es
#               Dirichlet(η ρ) (cap. 8), así que su media posterior tras ver c_i de C recuperaciones es (η ρ_i + c_i) / (η + C)
#   anticipacion[:f]  cada recuperación se conoce L horas antes de ocurrir, con L sorteada de la anticipación real entre pedido y despacho
#               de ecommerce-roy-bansal-2020 (experimentos/anticipacion_ecommerce_horas.npy; mediana 39,7 h) y multiplicada por f
#               (f = 1 por defecto; f = 0,5, la mitad). La salida de una unidad es exacta si su recuperación ya se conoce; si no,
#               la estimada, al menos hasta la última recuperación conocida de su SKU
assert INFO_SALIDA in ("oraculo", "estimada") or INFO_SALIDA.split(":")[0] in ("horizonte", "tasa_real", "intradia", "anticipacion"), INFO_SALIDA
DIM_ESTADO = DIM_PERFIL + 4 + 1
DIM_CANDIDATA = 4 + DIM_PERFIL + 2
# Grupos de variables de la ablación (bloque B1): columnas del estado y de las candidatas que se ponen en cero
# Segundos que se descuentan del reloj por cada recuperación ejecutada al calcular la recompensa de entrenamiento. La cantidad de
# recuperaciones entre dos decisiones la fija la lista y no depende del agente, así que descontar una constante por cada una reduce la
# varianza de la recompensa y desplaza el retorno de todas las políticas en la misma cantidad: la política óptima no cambia
SEGUNDOS_POR_RECUPERACION = 45.0
ABLACIONES = {
    "completa": ((), ()),
    "sin_rotacion": ((0, 1), (4, 5)),      # nivel y tendencia, del SKU y de la unidad de atrás
    "sin_historia": ((2,), (6,)),          # días de historia
    "sin_estanteria": ((3, 4, 5), ()),     # fracción ocupada y posición de la grúa
}


class PoliticaAgente(PoliticaAsignacion):
    nombre = "Agente"

    def __init__(self, instancia_estanteria, instancia_grua, instancia_puntoES, config, decidir, txt_ablacion="completa"):
        super().__init__(instancia_estanteria, instancia_grua, instancia_puntoES, config)
        self.decidir = decidir
        # Recolector del entrenamiento con recompensa atribuida: numera las decisiones y recibe el tiempo que causa cada ítem
        self.registro = None
        self.escenario = config["escenario_demanda"]
        self.escalar_ventana = config["escalar_dias_ventana_popularidad"]
        self.vector_columnas_estado, self.vector_columnas_candidata = (list(v) for v in ABLACIONES[txt_ablacion])
        self.escalar_celdas = instancia_estanteria.matriz_contenedor_items.size
        self.vector_extension = np.maximum(np.array(instancia_estanteria.matriz_contenedor_items.shape[:2], dtype=float)
                                           * np.asarray(instancia_estanteria.vector_cotas[:2], dtype=float), 1e-9)
        self.oraculo = None             # EXPERIMENTO: {sku: índices de sus recuperaciones en la lista de operación}
        self.escalar_tarea = 0          # EXPERIMENTO: índice de la tarea en curso (lo escribe el controlador)
        self.instancia_metricas = None  # las del controlador de la operación, si se quiere el reloj de entrenamiento (ver `reloj`)
        self.iniciarDia(0)

    def reloj(self):
        # Reloj de la grúa; con las métricas del controlador se le descuenta una constante por recuperación ejecutada
        if self.instancia_metricas is None:
            return self.instancia_grua.escalar_reloj
        return self.instancia_grua.escalar_reloj - SEGUNDOS_POR_RECUPERACION * self.instancia_metricas.cantidad_recuperaciones

    def iniciarDia(self, escalar_dia):
        self.escalar_inicio_dia = self.escalar_tarea  # EXPERIMENTO: primera tarea del día (para contar lo observado hoy)
        # El perfil solo cambia de un día a otro
        self.matriz_perfil = perfil_de_skus(self.escenario, escalar_dia, self.escalar_ventana).astype(np.float32)

    def matrizCriterio(self, vector_posicion_referencia=None):
        raise NotImplementedError("El agente puntúa las candidatas con su red.")

    def observar(self, escalar_sku, matriz_extra, vector_posicion_referencia):
        E = self.instancia_estanteria
        matriz_tiempos_es = self.tiempoChebyshevXY(self.instancia_puntoES.vector_posicion)
        matriz_tiempos = matriz_tiempos_es if vector_posicion_referencia is None else self.tiempoChebyshevXY(vector_posicion_referencia)
        matriz_indices, matriz_caract = celdas_candidatas(E, matriz_tiempos, self.matriz_perfil, matriz_extra, matriz_tiempos_es, escalar_sku)
        vector_perfil = self.matriz_perfil[escalar_sku - 1] if escalar_sku <= len(self.matriz_perfil) else np.zeros(DIM_PERFIL)
        escalar_ocupacion = np.count_nonzero(E.matriz_contenedor_items != 0) / self.escalar_celdas
        vector_grua = (np.asarray(self.instancia_grua.vector_posicion_actual[:2], dtype=float) - np.asarray(E.vector_posicion[:2], dtype=float)) / self.vector_extension
        vector_estado = np.concatenate([vector_perfil, [escalar_ocupacion], np.clip(vector_grua, -1, 2),
                                        [0.0 if vector_posicion_referencia is None else 1.0]]).astype(np.float32)
        vector_estado_or, matriz_caract_or = self._oraculo(escalar_sku, matriz_indices)
        vector_estado = np.concatenate([vector_estado, vector_estado_or]).astype(np.float32)
        matriz_caract = np.column_stack([matriz_caract, matriz_caract_or]).astype(np.float32)
        vector_estado[self.vector_columnas_estado] = 0.0
        matriz_caract[:, self.vector_columnas_candidata] = 0.0
        return vector_estado, matriz_caract, matriz_indices

    def _tareas_hasta_salida(self, escalar_sku, escalar_rango):
        vector = self.oraculo.get(escalar_sku)
        if vector is None:
            return np.inf
        escalar_pos = bisect_right(vector, self.escalar_tarea) + escalar_rango
        return vector[escalar_pos] - self.escalar_tarea if escalar_pos < len(vector) else np.inf

    def _codificar(self, escalar_t):
        return np.log1p(min(escalar_t, HORIZONTE_ORACULO)) / np.log1p(HORIZONTE_ORACULO)

    def _oraculo(self, escalar_sku, matriz_indices):
        matriz = np.zeros((len(matriz_indices), 2))
        if self.oraculo is None:
            return np.zeros(1), matriz
        E = self.instancia_estanteria
        dic_etiquetas = {}
        for instancia_item in E.matriz_contenedor_items.ravel().tolist():
            if isinstance(instancia_item, Item):
                dic_etiquetas.setdefault(instancia_item.escalar_sku, []).append(instancia_item.escalar_etiqueta_generacion)
        for lista in dic_etiquetas.values():
            lista.sort()
        if INFO_SALIDA != "oraculo":
            vector_tasa = np.maximum(np.expm1(self.matriz_perfil[:, 0].astype(float)), EPSILON_TASA)
            estimada = lambda s, r: (r + 1) / (vector_tasa[s - 1] if 1 <= s <= len(vector_tasa) else EPSILON_TASA) * TAREAS_POR_DIA
            if INFO_SALIDA == "estimada":
                hasta_salida = estimada
            elif INFO_SALIDA.startswith("intradia:"):
                escalar_eta = float(INFO_SALIDA.split(":")[1])
                escalar_n = float(vector_tasa.sum())                       # recuperaciones esperadas por día
                escalar_inicio = getattr(self, "escalar_inicio_dia", 0)
                def hoy(s):
                    vector = self.oraculo.get(s)
                    return 0 if vector is None else bisect_right(vector, self.escalar_tarea - 1) - bisect_right(vector, escalar_inicio - 1)
                if getattr(self, "_todas", None) is None or self._todas_de is not self.oraculo:
                    self._todas, self._todas_de = np.sort(np.concatenate([np.asarray(v) for v in self.oraculo.values()])), self.oraculo
                escalar_c_total = int(np.searchsorted(self._todas, self.escalar_tarea - 1, "right") - np.searchsorted(self._todas, escalar_inicio - 1, "right"))
                def hasta_salida(s, r):
                    escalar_rho = (vector_tasa[s - 1] if 1 <= s <= len(vector_tasa) else EPSILON_TASA) / escalar_n
                    escalar_tasa = escalar_n * (escalar_eta * escalar_rho + hoy(s)) / (escalar_eta + escalar_c_total)
                    return (r + 1) / max(escalar_tasa, EPSILON_TASA) * TAREAS_POR_DIA
            elif INFO_SALIDA.startswith("anticipacion"):
                if getattr(self, "_conocida_de", None) is not self.oraculo:
                    # Momento (índice de tarea) en que se conoce cada recuperación: su índice menos L horas × 60 tareas por hora
                    vector_l = np.load(os.path.join(os.path.dirname(__file__), "..", "..", "experimentos", "anticipacion_ecommerce_horas.npy"))
                    escalar_f = float(INFO_SALIDA.split(":")[1]) if ":" in INFO_SALIDA else 1.0
                    rng = np.random.default_rng(len(self.oraculo) * 7919 + sum(len(v) for v in self.oraculo.values()))
                    self._conocida = {s: np.asarray(v) - rng.choice(vector_l, len(v)) * escalar_f * TAREAS_POR_DIA / 24 for s, v in self.oraculo.items()}
                    self._conocida_de = self.oraculo
                def hasta_salida(s, r):
                    vector = self.oraculo.get(s)
                    if vector is None:
                        return estimada(s, r)
                    vector_c = self._conocida[s]
                    escalar_pos = bisect_right(vector, self.escalar_tarea)
                    futuras = np.flatnonzero(vector_c[escalar_pos:] <= self.escalar_tarea)   # recuperaciones futuras ya conocidas
                    if r < len(futuras) and futuras[r] == r:
                        return vector[escalar_pos + r] - self.escalar_tarea                   # las r + 1 primeras se conocen: exacta
                    # La (r + 1)-ésima no se conoce: sale antes de cualquier recuperación conocida posterior a ella y después de las
                    # conocidas anteriores; dentro de esas cotas, la estimada
                    escalar_t = estimada(s, r)
                    posteriores = futuras[futuras > r]
                    if len(posteriores):
                        escalar_t = min(escalar_t, vector[escalar_pos + posteriores[0]] - self.escalar_tarea - 1)
                    anteriores = futuras[futuras < r]
                    if len(anteriores):
                        escalar_t = max(escalar_t, vector[escalar_pos + anteriores[-1]] - self.escalar_tarea + 1)
                    return escalar_t
            elif INFO_SALIDA.startswith("tasa_real:"):
                escalar_h = int(INFO_SALIDA.split(":")[1])
                def hasta_salida(s, r):
                    vector = self.oraculo.get(s)
                    escalar_n = 0 if vector is None else bisect_right(vector, self.escalar_tarea + escalar_h) - bisect_right(vector, self.escalar_tarea)
                    escalar_tasa = max(escalar_n, 0.5) / (escalar_h / TAREAS_POR_DIA)  # recuperaciones por día; 0,5 si no hay ninguna
                    return (r + 1) / escalar_tasa * TAREAS_POR_DIA
            else:
                escalar_h = float(INFO_SALIDA.split(":")[1])
                def hasta_salida(s, r):
                    escalar_t = self._tareas_hasta_salida(s, r)
                    return escalar_t if escalar_t <= escalar_h else max(escalar_h + 1, estimada(s, r))
        else:
            hasta_salida = self._tareas_hasta_salida
        escalar_t_nueva = hasta_salida(escalar_sku, len(dic_etiquetas.get(escalar_sku, ())))
        matriz[:, 0] = 1.0
        for escalar_i, (f, c, k) in enumerate(matriz_indices):
            if k == 0:
                continue
            instancia_item = E.matriz_contenedor_items[f, c, k - 1]
            if not isinstance(instancia_item, Item):
                continue
            escalar_rango = bisect_right(dic_etiquetas[instancia_item.escalar_sku], instancia_item.escalar_etiqueta_generacion) - 1
            escalar_t = hasta_salida(instancia_item.escalar_sku, escalar_rango)
            matriz[escalar_i] = (self._codificar(escalar_t), float(escalar_t < escalar_t_nueva))
        return np.array([self._codificar(escalar_t_nueva)]), matriz

    def asignar(self, escalar_sku, matriz_extra=None, booleano_restringir_zona=True, vector_posicion_referencia=None):
        vector_estado, matriz_caract, matriz_indices = self.observar(escalar_sku, matriz_extra, vector_posicion_referencia)
        if not len(matriz_indices):
            return ()
        escalar_eleccion = int(self.decidir(vector_estado, matriz_caract, self.reloj()))
        self.escalar_ultima_decision = None if self.registro is None else self.registro.escalar_pasos - 1
        return tuple(int(v) for v in matriz_indices[escalar_eleccion])

    def cobrar(self, escalar_decision, escalar_tiempo):
        # Tiempo que causó un ítem (su recuperación o su reubicación), para la decisión que lo ubicó: lo recibe el recolector
        if self.registro is not None:
            self.registro.cobrar(escalar_decision, escalar_tiempo)
