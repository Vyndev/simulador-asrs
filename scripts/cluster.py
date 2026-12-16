"""Reparte la evaluación de un bloque entre varios equipos de la red.

  En un equipo (coordinador):   python scripts/cluster.py coordinador --bloque b2 --metodos heuristicas agente=experimentos/modelos/agente_{rec}.pt
  En cada equipo extra:         python scripts/cluster.py trabajador --coordinador http://IP:8770 --clave CLAVE

El coordinador tiene la cola de réplicas pendientes y es el único que escribe `salidas/experimentos/<bloque>.csv`. Cada trabajador pide
una réplica, la simula con los métodos que le faltan y envía una fila por corrida en cuanto termina. Una réplica cuyo trabajador deja de
dar señales vuelve a la cola, y solo se repiten las corridas que no llegaron. Como `evaluar`, se puede interrumpir y retomar.

Cada equipo necesita el repositorio con el mismo código, los mismos modelos y las mismas fuentes de `tesis/datos`: el coordinador compara
una huella de los tres al conectar y rechaza al que difiera. La clave evita conexiones ajenas, pero el tráfico va sin cifrar: úsalo solo
en una red de confianza.
"""
import os
# Núcleo fijo de OpenBLAS (2026-12-07): OpenBLAS elige sus rutinas según el procesador (Haswell/Zen en el Ryzen, SkylakeX en el Intel de
# omarchy) y cada una redondea distinto, lo que cambia decisiones casi empatadas del agente entre equipos. Con el mismo núcleo, los dos
# equipos dan tiempos idénticos (comprobado en calzado/baja/0,7, semilla 200 001: 843 570,171 s en ambos). Debe fijarse antes de importar numpy.
os.environ["OPENBLAS_CORETYPE"] = "Haswell"
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # raíz del proyecto, para importar asrs
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                   # scripts, para importar experimentos
import argparse
import csv
import hashlib
import hmac
import json
import multiprocessing as mp
import secrets
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import experimentos as ex
from asrs.utilidades import RAIZ_PROYECTO

PUERTO = 8770
SEGUNDOS_LATIDO = 20        # cada cuánto avisa un trabajador que sigue con su réplica
SEGUNDOS_SIN_LATIDO = 90    # sin señales durante este tiempo, la réplica vuelve a la cola


# ---------------------------------------------------------------------------------------------------------------- huella
def _sha(txt_ruta):
    suma = hashlib.sha256()
    with open(txt_ruta, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(1 << 20), b""):
            suma.update(bloque)
    return suma.hexdigest()


def huella(dic_modelos, lista_fuentes):
    """Huella de lo que debe ser igual en todos los equipos: el código que simula, los modelos y los archivos crudos de las fuentes.
    Devuelve {nombre: sha256}; un archivo que falta queda como 'falta'."""
    from asrs.generacion.demanda_replica import ruta_fuente
    suma = hashlib.sha256()
    for txt_carpeta, _, lista_archivos in sorted(os.walk(os.path.join(RAIZ_PROYECTO, "asrs"))):
        for txt_archivo in sorted(lista_archivos):
            if txt_archivo.endswith(".py"):
                txt_ruta = os.path.join(txt_carpeta, txt_archivo)
                suma.update(os.path.relpath(txt_ruta, RAIZ_PROYECTO).replace(os.sep, "/").encode())
                with open(txt_ruta, "rb") as archivo:
                    suma.update(archivo.read().replace(b"\r\n", b"\n"))   # el mismo código con otro fin de línea es el mismo código
    with open(os.path.join(RAIZ_PROYECTO, "scripts", "experimentos.py"), "rb") as archivo:
        suma.update(archivo.read().replace(b"\r\n", b"\n"))
    dic = {"código": suma.hexdigest()}
    # La información de salida del agente depende de una variable de entorno y, en modo anticipación, de los plazos reales de los pedidos:
    # sin esto un equipo con otro modo simularía otro agente sin que nadie lo note
    dic["ASRS_INFO_SALIDA"] = os.environ.get("ASRS_INFO_SALIDA", "(sin definir)")
    txt_plazos = os.path.join(RAIZ_PROYECTO, "experimentos", "anticipacion_ecommerce_horas.npy")
    if dic["ASRS_INFO_SALIDA"].startswith("anticipacion"):
        dic["plazos de los pedidos"] = _sha(txt_plazos) if os.path.isfile(txt_plazos) else "falta"
    for txt_ruta in sorted({ruta for ruta, _ in dic_modelos.values()}):
        txt_absoluta = txt_ruta if os.path.isabs(txt_ruta) else os.path.join(RAIZ_PROYECTO, txt_ruta)
        dic["modelo " + txt_ruta] = _sha(txt_absoluta) if os.path.isfile(txt_absoluta) else "falta"
    for txt_fuente in sorted(lista_fuentes):
        txt_ruta = ruta_fuente(txt_fuente)
        dic["fuente " + txt_fuente] = _sha(txt_ruta) if os.path.isfile(txt_ruta) else "falta"
    return dic


# ---------------------------------------------------------------------------------------------------------------- cola
class Cola:
    """Réplicas pendientes, en curso y terminadas. No sabe de red: el servidor la usa bajo un cerrojo."""

    def __init__(self, lista_tareas, reloj=time.time):
        # Cada tarea es la de `experimentos.replicas_pendientes`: (bloque, escenario, semilla, métodos que faltan, modelos, tareas)
        self.reloj = reloj
        self.tareas = {i: list(tarea) for i, tarea in enumerate(lista_tareas)}
        self.faltan = {i: {tuple(m) for m in tarea[3]} for i, tarea in enumerate(lista_tareas)}
        self.pendientes = list(self.tareas)
        self.en_curso = {}           # id -> (trabajador, último latido)
        self.terminadas = 0
        self.corridas_totales = sum(len(v) for v in self.faltan.values())
        self.corridas_hechas = 0
        self.trabajadores = {}       # nombre -> último contacto

    def _vencer(self):
        # Las réplicas de trabajadores que dejaron de dar señales vuelven al frente de la cola
        ahora = self.reloj()
        for escalar_id in [i for i, (_, t) in self.en_curso.items() if ahora - t > SEGUNDOS_SIN_LATIDO]:
            del self.en_curso[escalar_id]
            self.pendientes.insert(0, escalar_id)

    def pedir(self, txt_trabajador):
        self._vencer()
        self.trabajadores[txt_trabajador] = self.reloj()
        if not self.pendientes:
            return {"fin": not self.en_curso}      # sin pendientes: si hay réplicas en curso, el trabajador espera por si alguna vuelve
        escalar_id = self.pendientes.pop(0)
        self.en_curso[escalar_id] = (txt_trabajador, self.reloj())
        tarea = list(self.tareas[escalar_id])
        tarea[3] = sorted(self.faltan[escalar_id])  # solo las corridas que aún no llegaron
        return {"id": escalar_id, "tarea": tarea}

    def latido(self, escalar_id, txt_trabajador):
        self.trabajadores[txt_trabajador] = self.reloj()
        if escalar_id in self.en_curso and self.en_curso[escalar_id][0] == txt_trabajador:
            self.en_curso[escalar_id] = (txt_trabajador, self.reloj())
            return True
        return False                                 # la réplica ya no es suya (venció): que la abandone

    def entregar(self, escalar_id, txt_trabajador, fila):
        """Acepta la fila de una corrida si pertenece a esa réplica y aún faltaba. Devuelve True si hay que escribirla."""
        if escalar_id not in self.tareas:
            raise ValueError("réplica desconocida")
        txt_bloque, (txt_fuente, txt_variabilidad, escalar_llenado), escalar_semilla = self.tareas[escalar_id][:3]
        if len(fila) != len(ex.COLUMNAS) or [fila[0], fila[1], fila[2], float(fila[3]), int(fila[6])] != [txt_bloque, txt_fuente, txt_variabilidad, float(escalar_llenado), int(escalar_semilla)]:
            raise ValueError("la fila no corresponde a la réplica")
        [float(v) for v in fila[7:]]                 # las métricas deben ser números
        clave = (fila[5], fila[4])                   # (método, recuperación)
        self.latido(escalar_id, txt_trabajador)
        if clave not in self.faltan[escalar_id]:
            return False                             # repetida: otro trabajador ya la entregó
        self.faltan[escalar_id].discard(clave)
        self.corridas_hechas += 1
        if not self.faltan[escalar_id]:
            self.en_curso.pop(escalar_id, None)
            if escalar_id in self.pendientes:
                self.pendientes.remove(escalar_id)
            self.terminadas += 1
        return True

    def estado(self):
        self._vencer()
        ahora = self.reloj()
        return {"replicas": len(self.tareas), "terminadas": self.terminadas, "en_curso": len(self.en_curso), "pendientes": len(self.pendientes),
                "corridas": self.corridas_totales, "corridas_hechas": self.corridas_hechas,
                "trabajadores": sorted(n for n, t in self.trabajadores.items() if ahora - t <= SEGUNDOS_SIN_LATIDO)}


# ---------------------------------------------------------------------------------------------------------------- coordinador
def crear_coordinador(cola, txt_clave, dic_huella, txt_ruta_csv, escalar_puerto=PUERTO, txt_anfitrion="0.0.0.0", dic_comparar=None):
    # dic_comparar: los modelos y las fuentes que entran en la huella, para que el trabajador calcule la suya
    cerrojo = threading.Lock()

    class Manejador(BaseHTTPRequestHandler):
        def log_message(self, formato, *argumentos):
            pass

        def _responder(self, escalar_codigo, objeto):
            datos = json.dumps(objeto).encode("utf-8")
            self.send_response(escalar_codigo)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(datos)))
            self.end_headers()
            self.wfile.write(datos)

        def do_POST(self):
            try:
                escalar_largo = int(self.headers.get("Content-Length", "0"))
                if not 0 < escalar_largo <= 1 << 20:
                    return self._responder(400, {"error": "solicitud vacía o demasiado grande"})
                cuerpo = json.loads(self.rfile.read(escalar_largo).decode("utf-8"))
                if not hmac.compare_digest(str(cuerpo.get("clave", "")), txt_clave):
                    return self._responder(403, {"error": "clave incorrecta"})
                txt_trabajador = str(cuerpo.get("trabajador", "?"))[:80]
                if self.path == "/hola":
                    distintos = [k for k in dic_huella if cuerpo.get("huella", {}).get(k) != dic_huella[k]]
                    if distintos:
                        return self._responder(409, {"error": "este equipo no tiene lo mismo que el coordinador: " + ", ".join(distintos)})
                    return self._responder(200, {"ok": True})
                if self.path == "/que_comparar":
                    return self._responder(200, dic_comparar or {"modelos": [], "fuentes": []})
                with cerrojo:
                    if self.path == "/pedir":
                        respuesta = cola.pedir(txt_trabajador)
                        if "tarea" in respuesta:
                            # Las claves (método, recuperación) de los modelos viajan como texto
                            respuesta["tarea"][4] = {f"{m}|{r}": list(v) for (m, r), v in respuesta["tarea"][4].items()}
                        return self._responder(200, respuesta)
                    if self.path == "/latido":
                        return self._responder(200, {"sigue": cola.latido(int(cuerpo["id"]), txt_trabajador)})
                    if self.path == "/entregar":
                        fila = cuerpo["fila"]
                        if cola.entregar(int(cuerpo["id"]), txt_trabajador, fila):
                            with open(txt_ruta_csv, "a", encoding="utf-8", newline="") as archivo:
                                csv.writer(archivo).writerow(fila)
                        return self._responder(200, {"ok": True})
                    if self.path == "/estado":
                        return self._responder(200, cola.estado())
                self._responder(404, {"error": "no encontrado"})
            except (ValueError, KeyError, TypeError) as error:
                self._responder(400, {"error": str(error)})

    servidor = ThreadingHTTPServer((txt_anfitrion, escalar_puerto), Manejador)
    servidor.daemon_threads = True
    servidor.cola, servidor.cerrojo = cola, cerrojo
    return servidor


def _ip_local():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))     # no envía nada: solo elige la interfaz de salida
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def coordinar(argumentos):
    escenarios, lista_metodos, dic_modelos, pares = ex.plan_de_evaluacion(argumentos)
    for txt_ruta, _ in dic_modelos.values():
        if os.path.isabs(txt_ruta):
            raise SystemExit(f"Modelo {txt_ruta}: usa una ruta relativa al repositorio (por ejemplo experimentos/modelos/…), los otros equipos la resuelven en el suyo.")
    tareas = ex.replicas_pendientes(argumentos.bloque, escenarios, lista_metodos, dic_modelos, argumentos.replicas, argumentos.tareas, argumentos.semilla_inicial, pares)
    cola = Cola(tareas)
    if not tareas:
        print(f"{argumentos.bloque}: no falta ninguna réplica.")
        return
    print("Calculando la huella del código, los modelos y las fuentes…", flush=True)
    dic_huella = huella(dic_modelos, {t[1][0] for t in tareas})
    faltan = [k for k, v in dic_huella.items() if v == "falta"]
    if faltan:
        raise SystemExit("Falta en este equipo: " + ", ".join(faltan))
    txt_clave = argumentos.clave or secrets.token_urlsafe(9)
    dic_comparar = {"modelos": sorted({ruta for ruta, _ in dic_modelos.values()}), "fuentes": sorted({t[1][0] for t in tareas})}
    servidor = crear_coordinador(cola, txt_clave, dic_huella, os.path.join(ex.CARPETA, f"{argumentos.bloque}.csv"), argumentos.puerto, argumentos.anfitrion,
                                 dic_comparar)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    txt_url = f"http://{_ip_local()}:{argumentos.puerto}"
    print(f"{argumentos.bloque}: {len(tareas)} réplicas ({cola.corridas_totales} corridas) por repartir.\n"
          f"En cada equipo extra:\n  python scripts/cluster.py trabajador --coordinador {txt_url} --clave {txt_clave}\n", flush=True)
    locales = []
    if argumentos.procesos_locales > 0:
        locales = lanzar_trabajadores(f"http://127.0.0.1:{argumentos.puerto}", txt_clave, argumentos.procesos_locales, socket.gethostname() + " (coordinador)")
    try:
        ultimo = None
        while True:
            with servidor.cerrojo:
                estado = cola.estado()
            if estado != ultimo:
                print(f"{argumentos.bloque}: {estado['corridas_hechas']}/{estado['corridas']} corridas · {estado['terminadas']}/{estado['replicas']} réplicas · "
                      f"equipos: {', '.join(sorted({n.rsplit('#', 1)[0] for n in estado['trabajadores']})) or 'ninguno'}", flush=True)
                ultimo = estado
            if estado["terminadas"] == estado["replicas"]:
                break
            time.sleep(2)
        print(f"{argumentos.bloque}: terminado.")
    except KeyboardInterrupt:
        print("\nInterrumpido: lo recibido ya está en el CSV; el mismo comando retoma lo que falta.")
    finally:
        for proceso in locales:
            proceso.terminate()
        servidor.shutdown()


# ---------------------------------------------------------------------------------------------------------------- trabajador
def _enviar(txt_url, txt_ruta, cuerpo, escalar_intentos=6):
    datos = json.dumps(cuerpo).encode("utf-8")
    for escalar_i in range(escalar_intentos):
        try:
            solicitud = urllib.request.Request(txt_url.rstrip("/") + txt_ruta, data=datos, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(solicitud, timeout=30) as respuesta:
                return json.loads(respuesta.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            with error:
                txt_error = json.loads(error.read().decode("utf-8")).get("error", str(error))
            raise RuntimeError(txt_error) from None
        except (urllib.error.URLError, OSError):
            if escalar_i == escalar_intentos - 1:
                raise
            time.sleep(2 ** escalar_i)      # el coordinador puede estar ocupado o reiniciándose


def _bucle_trabajador(txt_url, txt_clave, txt_nombre):
    base = {"clave": txt_clave, "trabajador": txt_nombre}
    while True:
        try:
            respuesta = _enviar(txt_url, "/pedir", base)
        except (urllib.error.URLError, OSError):
            return                                   # el coordinador ya no está
        if "id" not in respuesta:
            if respuesta.get("fin"):
                return
            time.sleep(5)                            # quedan réplicas en curso en otros equipos: alguna puede volver a la cola
            continue
        escalar_id, tarea = respuesta["id"], respuesta["tarea"]
        tarea[1], tarea[3] = tuple(tarea[1]), [tuple(m) for m in tarea[3]]
        tarea[4] = {tuple(k.split("|")): tuple(v) for k, v in tarea[4].items()}
        parar = threading.Event()

        def latir(parar=parar, escalar_id=escalar_id):
            # Mientras simula, avisa cada pocos segundos que sigue con la réplica
            while not parar.wait(SEGUNDOS_LATIDO):
                try:
                    _enviar(txt_url, "/latido", {**base, "id": escalar_id}, 1)
                except Exception:
                    pass
        threading.Thread(target=latir, daemon=True).start()
        try:
            ex._evaluar_replica(tuple(tarea), lambda _, fila: _enviar(txt_url, "/entregar", {**base, "id": escalar_id, "fila": fila}))
        finally:
            parar.set()


def lanzar_trabajadores(txt_url, txt_clave, escalar_procesos, txt_equipo=None):
    txt_equipo = txt_equipo or socket.gethostname()
    procesos = [mp.Process(target=_bucle_trabajador, args=(txt_url, txt_clave, f"{txt_equipo}#{i + 1}"), daemon=True) for i in range(escalar_procesos)]
    for proceso in procesos:
        proceso.start()
    return procesos


def trabajar(argumentos):
    # Antes de pedir trabajo se comprueba que este equipo tiene el mismo código, los mismos modelos y las mismas fuentes
    estado = _enviar(argumentos.coordinador, "/estado", {"clave": argumentos.clave, "trabajador": socket.gethostname()})
    print(f"Conectado: {estado['corridas'] - estado['corridas_hechas']} corridas por hacer. Comprobando la huella…", flush=True)
    dic_local = huella(*_lo_que_compara(argumentos))
    try:
        _enviar(argumentos.coordinador, "/hola", {"clave": argumentos.clave, "trabajador": socket.gethostname(), "huella": dic_local})
    except RuntimeError as error:
        raise SystemExit(f"El coordinador rechazó este equipo: {error}\nActualiza el repositorio al mismo commit y copia los modelos y las fuentes que falten.")
    procesos = lanzar_trabajadores(argumentos.coordinador, argumentos.clave, argumentos.procesos)
    print(f"Trabajando con {argumentos.procesos} procesos. Ctrl+C para detener: lo entregado no se pierde.", flush=True)
    try:
        for proceso in procesos:
            proceso.join()
        print("No queda trabajo.")
    except KeyboardInterrupt:
        for proceso in procesos:
            proceso.terminate()


def _lo_que_compara(argumentos):
    # El trabajador no conoce el plan: pide al coordinador qué modelos y fuentes entran en la huella
    dic = _enviar(argumentos.coordinador, "/que_comparar", {"clave": argumentos.clave, "trabajador": socket.gethostname()})
    return {i: (ruta, "") for i, ruta in enumerate(dic["modelos"])}, dic["fuentes"]


def main():
    analizador = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = analizador.add_subparsers(dest="orden", required=True)
    c = ex.argumentos_de_evaluar(sub.add_parser("coordinador", help="reparte un bloque; acepta los mismos argumentos que 'experimentos.py evaluar'"))
    c.add_argument("--puerto", type=int, default=PUERTO)
    c.add_argument("--anfitrion", default="0.0.0.0", help="interfaz en que escucha (127.0.0.1 para no aceptar otros equipos)")
    c.add_argument("--clave", default="", help="clave que deben dar los trabajadores; si se omite se genera una")
    c.add_argument("--procesos-locales", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="procesos de este equipo que también trabajan (0 para solo coordinar)")
    t = sub.add_parser("trabajador", help="pide réplicas a un coordinador y las simula")
    t.add_argument("--coordinador", required=True, help="dirección que imprime el coordinador, por ejemplo http://192.168.1.20:8770")
    t.add_argument("--clave", required=True)
    t.add_argument("--procesos", type=int, default=os.cpu_count() or 1)
    argumentos = analizador.parse_args()
    coordinar(argumentos) if argumentos.orden == "coordinador" else trabajar(argumentos)


if __name__ == "__main__":
    main()
