"""Política de asignación de almacenamiento: clase base.

Una política de asignación decide en qué celda libre se coloca un ítem. Se usa tanto para almacenar
como para reubicar: reubicar es almacenar un ítem que ya está en la estantería, desde la posición actual de la grúa.

Todas las políticas, las clásicas y el agente, aplican siempre la regla de minimización de varianza (Lehmann y Hußmann, 2023), que minimiza la varianza
del llenado de los canales: primero se ocupa la capa libre más profunda de todos los canales candidatos y solo después las
capas de adelante (Lerher et al., 2010: se llena primero la segunda profundidad). La cercanía de la política desempata dentro de la capa.
Es una decisión interna del simulador y no se configura. El agente la aplica en `asrs/agente/candidatos.py` y aprende el criterio dentro de la capa.
"""
import random as rnd

import numpy as np

from asrs.cinematica import tiempo_chebyshev_xy
from asrs.politicas.restriccion import MatricesRestriccion


class PoliticaAsignacion:
    # Nombre representativo, se usa para identificar la política en los resultados
    nombre = ''

    # Identificador de la última decisión, que el controlador guarda en el ítem ubicado. Solo el agente en entrenamiento lo usa
    escalar_ultima_decision = None

    def cobrar(self, escalar_decision, escalar_tiempo):
        # El controlador avisa el tiempo que causa un ítem (su recuperación o su reubicación) a la decisión que lo ubicó.
        # Las heurísticas lo ignoran; el agente lo usa para atribuir la recompensa al entrenar
        pass

    def __init__(self, instancia_estanteria, instancia_grua, instancia_puntoES, config):
        self.instancia_estanteria = instancia_estanteria
        self.instancia_grua = instancia_grua
        self.instancia_puntoES = instancia_puntoES
        self.config = config

        # Las políticas que usan zonas fijas rellenan esta matriz con la etiqueta de zona de cada celda
        self.matriz_zonificacion = None

        # Caché de matrices de cercanía por punto de referencia, con el punto E/S es siempre la misma
        self._cache_tiempos = {}

    def iniciarDia(self, escalar_dia):
        # El controlador avisa cuando empieza un día del escenario, por defecto no pasa nada
        # Las políticas con zonas que se recalculan por día lo sobrescriben
        pass

    def demandaPlanificacion(self, escalar_dia=0):
        # Lo que las políticas con zonas saben para planificar: la popularidad móvil del día y qué SKU existen (el catálogo del almacén)
        # Devuelve (demanda, activos), ambos con un elemento por SKU: los SKU que no existen ese día no se planifican
        # Con datos reales (con o sin escenario de días) todos los SKU existen y se usa la demanda del historial de la configuración
        # Sin recuperaciones en la ventana (todo en cero, no se podría repartir) se reparte la misma demanda entre los SKU que existen
        instancia_escenario = self.config.get("escenario_demanda")
        if instancia_escenario is None or self.config.get("texto_origen_tareas") in ("datos", "fuente"):
            vector_demanda = np.asarray(self.config["vector_demanda_sku"], dtype=float)
            return vector_demanda, np.ones(len(vector_demanda), dtype=bool)
        vector_popularidad = np.asarray(instancia_escenario.popularidad(escalar_dia), dtype=float)
        vector_activo = np.asarray(instancia_escenario.activos(escalar_dia), dtype=bool) if hasattr(instancia_escenario, "activos") \
            else np.ones(len(vector_popularidad), dtype=bool)
        if vector_popularidad[vector_activo].sum() > 0:
            return vector_popularidad, vector_activo
        return vector_activo.astype(float), vector_activo

    def etiquetaZona(self, escalar_sku):
        # Zona que corresponde a un SKU, cada política con zonas decide cómo agrupa sus SKUs
        return escalar_sku

    def matrizCriterio(self, vector_posicion_referencia = None):
        # Devuelve una matriz con la forma de la estantería, los valores menores son los preferidos
        # vector_posicion_referencia: punto desde el cual se mide la cercanía, si es None cada política usa su referencia natural
        raise NotImplementedError

    def tiempoChebyshevXY(self, vector_posicion_referencia):
        # Tiempo mínimo de viaje en el plano xy desde la referencia a cada celda, max(x/vx, y/vy)
        # Incluye la aceleración y la deceleración de la grúa, así la cercanía coincide con lo que tarda en llegar
        clave = tuple(np.round(np.asarray(vector_posicion_referencia, dtype=float)[:2], 9))
        if clave in self._cache_tiempos:
            return self._cache_tiempos[clave]
        matriz_posiciones = self.instancia_estanteria.posicionesCeldas()
        matriz_distancias_xy = np.abs(matriz_posiciones[:, :, :, :2] - np.asarray(vector_posicion_referencia, dtype=float)[:2])
        matriz_tiempos = tiempo_chebyshev_xy(matriz_distancias_xy, self.instancia_grua.vector_velocidad[:2],
                                             self.instancia_grua.vector_aceleracion[:2], self.instancia_grua.vector_deceleracion[:2])

        # Se redondea para que las celdas equidistantes empaten de verdad
        if len(self._cache_tiempos) > 512:
            self._cache_tiempos.clear()
        self._cache_tiempos[clave] = np.round(matriz_tiempos, 9)
        return self._cache_tiempos[clave]

    def asignar(self, escalar_sku, matriz_extra=None, booleano_restringir_zona=True, vector_posicion_referencia=None):
        # Devuelve el índice de la celda elegida para un ítem del SKU dado, o una tupla vacía si no hay celda factible
        # vector_posicion_referencia: al reubicar es la posición del ítem que se retira, al almacenar es None (la grúa en reposo)
        # matriz_extra: restricción lógica adicional, por ejemplo excluir el canal que se está despejando
        # booleano_restringir_zona: si es False se ignoran las zonas fijas de la política

        matriz_ocupacion = MatricesRestriccion().ocupacion(self.instancia_estanteria)

        # Solo se consideran celdas libres y accesibles, es decir sin ítems delante
        matriz_candidatas = np.logical_not(matriz_ocupacion) & MatricesRestriccion().accesibilidad(matriz_ocupacion)

        if booleano_restringir_zona and self.matriz_zonificacion is not None:
            matriz_candidatas = matriz_candidatas & (self.matriz_zonificacion == self.etiquetaZona(escalar_sku))

        if matriz_extra is not None:
            matriz_candidatas = matriz_candidatas & matriz_extra

        matriz_indices = np.argwhere(matriz_candidatas)
        if not len(matriz_indices):
            return ()

        # Regla de minimización de varianza: primero la capa libre más profunda (índice de capa menor) entre todas las candidatas,
        # así todos los canales (de la zona, si la política tiene zonas) tienen su fondo ocupado antes de que se use un frente
        # y la varianza del llenado de los canales es mínima. Es una regla fija de las políticas clásicas, no un parámetro
        matriz_indices = matriz_indices[matriz_indices[:, 2] == matriz_indices[:, 2].min()]

        # Dentro de esa capa se prefieren las celdas de menor valor del criterio de la política
        vector_valores = self.matrizCriterio(vector_posicion_referencia)[tuple(matriz_indices.T)]
        matriz_indices = matriz_indices[vector_valores == vector_valores.min()]

        # Si aún hay empate se desempata al azar
        return tuple(matriz_indices[rnd.randrange(len(matriz_indices))])
