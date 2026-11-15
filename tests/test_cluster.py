"""Pruebas del reparto de réplicas entre equipos (scripts/cluster.py). Ejecutar con: python -m unittest discover -s tests"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import auxiliar  # noqa: F401  (deja la raíz del proyecto en sys.path)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import cluster
import experimentos as ex

ESCENARIO = ("ecommerce", "real", 0.85)


def tarea(escalar_semilla, metodos=(("mas_cercana_grua", "fcfs"), ("agente", "fcfs"))):
    return ("prueba", ESCENARIO, escalar_semilla, list(metodos), {("agente", "fcfs"): ("experimentos/modelos/agente_fcfs.pt", "completa")}, 100)


def fila(escalar_semilla, txt_metodo, txt_bloque="prueba"):
    return [txt_bloque, "ecommerce", "real", 0.85, "fcfs", txt_metodo, escalar_semilla, 10.0, 4.0, 5.0, 1.0, 2.0, 100.0, 100.0, 0.5]


class PruebasCola(unittest.TestCase):
    def setUp(self):
        self.ahora = 0.0
        self.cola = cluster.Cola([tarea(1), tarea(2)], reloj=lambda: self.ahora)

    def test_reparte_cada_replica_una_vez_y_termina(self):
        a, b = self.cola.pedir("pc1"), self.cola.pedir("pc2")
        self.assertEqual({a["id"], b["id"]}, {0, 1})
        self.assertEqual(self.cola.pedir("pc3"), {"fin": False})   # nada pendiente, pero hay réplicas en curso: que espere
        for respuesta, txt_pc in ((a, "pc1"), (b, "pc2")):
            for txt_metodo in ("mas_cercana_grua", "agente"):
                self.assertTrue(self.cola.entregar(respuesta["id"], txt_pc, fila(respuesta["tarea"][2], txt_metodo)))
        self.assertEqual(self.cola.pedir("pc3"), {"fin": True})
        self.assertEqual(self.cola.estado()["corridas_hechas"], 4)

    def test_la_replica_de_un_trabajador_caido_vuelve_con_lo_que_falta(self):
        a = self.cola.pedir("pc1")
        self.assertTrue(self.cola.entregar(a["id"], "pc1", fila(a["tarea"][2], "mas_cercana_grua")))
        self.ahora += cluster.SEGUNDOS_SIN_LATIDO + 1               # pc1 deja de dar señales
        b = self.cola.pedir("pc2")
        self.assertEqual(b["id"], a["id"])
        self.assertEqual(b["tarea"][3], [("agente", "fcfs")])       # solo la corrida que no llegó
        self.assertFalse(self.cola.latido(a["id"], "pc1"))           # la réplica ya no es de pc1

    def test_con_latidos_la_replica_no_vence(self):
        a = self.cola.pedir("pc1")
        for _ in range(5):
            self.ahora += cluster.SEGUNDOS_SIN_LATIDO - 1
            self.assertTrue(self.cola.latido(a["id"], "pc1"))
        self.assertNotIn(a["id"], self.cola.pendientes)

    def test_una_fila_repetida_no_se_escribe_dos_veces(self):
        a = self.cola.pedir("pc1")
        self.assertTrue(self.cola.entregar(a["id"], "pc1", fila(a["tarea"][2], "agente")))
        self.assertFalse(self.cola.entregar(a["id"], "pc2", fila(a["tarea"][2], "agente")))

    def test_rechaza_filas_que_no_son_de_la_replica(self):
        a = self.cola.pedir("pc1")
        with self.assertRaises(ValueError):
            self.cola.entregar(a["id"], "pc1", fila(999, "agente"))
        with self.assertRaises(ValueError):
            self.cola.entregar(a["id"], "pc1", fila(a["tarea"][2], "agente")[:-1])
        malas = fila(a["tarea"][2], "agente")
        malas[7] = "no es un número"
        with self.assertRaises(ValueError):
            self.cola.entregar(a["id"], "pc1", malas)


class PruebasCoordinador(unittest.TestCase):
    def setUp(self):
        self.carpeta = tempfile.TemporaryDirectory()
        self.ruta_csv = os.path.join(self.carpeta.name, "prueba.csv")
        self.servidor = cluster.crear_coordinador(cluster.Cola([tarea(1)]), "secreta", {"código": "abc"}, self.ruta_csv, 0, "127.0.0.1",
                                                  {"modelos": ["experimentos/modelos/agente_fcfs.pt"], "fuentes": ["ecommerce"]})
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.servidor.server_address[1]}"

    def tearDown(self):
        self.servidor.shutdown()
        self.servidor.server_close()
        self.carpeta.cleanup()

    def test_sin_la_clave_no_entra(self):
        with self.assertRaisesRegex(RuntimeError, "clave incorrecta"):
            cluster._enviar(self.url, "/pedir", {"clave": "otra", "trabajador": "pc"})

    def test_rechaza_al_equipo_con_otra_huella(self):
        with self.assertRaisesRegex(RuntimeError, "código"):
            cluster._enviar(self.url, "/hola", {"clave": "secreta", "trabajador": "pc", "huella": {"código": "xyz"}})
        self.assertEqual(cluster._enviar(self.url, "/hola", {"clave": "secreta", "trabajador": "pc", "huella": {"código": "abc"}}), {"ok": True})

    def test_las_filas_entregadas_llegan_al_csv(self):
        base = {"clave": "secreta", "trabajador": "pc"}
        respuesta = cluster._enviar(self.url, "/pedir", base)
        self.assertEqual(respuesta["tarea"][4], {"agente|fcfs": ["experimentos/modelos/agente_fcfs.pt", "completa"]})
        for txt_metodo in ("mas_cercana_grua", "agente", "agente"):   # la tercera está repetida
            cluster._enviar(self.url, "/entregar", {**base, "id": respuesta["id"], "fila": fila(1, txt_metodo)})
        with open(self.ruta_csv, encoding="utf-8") as archivo:
            self.assertEqual(len(archivo.read().splitlines()), 2)
        self.assertEqual(cluster._enviar(self.url, "/pedir", base), {"fin": True})


class PruebasHuella(unittest.TestCase):
    def test_la_huella_es_estable_y_marca_lo_que_falta(self):
        a = cluster.huella({}, [])
        self.assertEqual(a, cluster.huella({}, []))
        self.assertEqual(len(a["código"]), 64)
        b = cluster.huella({("agente", "fcfs"): ("no/existe.pt", "completa")}, [])
        self.assertEqual(b["modelo no/existe.pt"], "falta")


if __name__ == "__main__":
    unittest.main()
