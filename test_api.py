"""
Pruebas de la API (solo biblioteca estándar). Equivale a probar con curl/Postman.
Uso:  python test_api.py [URL_BASE]        (por defecto http://localhost:8000)
Guarda evidencias/api_tests.json con respuestas y tiempos.
"""
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8000"

V = lambda sl, sw, pl, pw: {"sepal_length_cm": sl, "sepal_width_cm": sw, "petal_length_cm": pl, "petal_width_cm": pw}
# (nombre, cuerpo, status esperado)
CASES = [
    ("1 válida - setosa típica",        V(5.1, 3.5, 1.4, 0.2), 200),
    ("2 válida - versicolor típica",    V(6.4, 3.2, 4.5, 1.5), 200),
    ("3 válida - virginica típica",     V(6.3, 3.3, 6.0, 2.5), 200),
    ("4 válida - valores enteros",      V(6, 3, 4, 1),         200),
    ("5 válida - límites del rango",    V(4.0, 1.5, 0.5, 0.0), 200),
    ("6 INVÁLIDA - valor nulo",         V(5.1, None, 1.4, 0.2), 422),
    ("7 INVÁLIDA - fuera de rango",     V(5.1, 3.5, 99.0, 0.2), 422),
    ("8 INVÁLIDA - tipo texto",         V("cinco punto uno", 3.5, 1.4, 0.2), 422),
    ("9 INVÁLIDA - campo extra",        {**V(5.1, 3.5, 1.4, 0.2), "color": "azul"}, 422),
    ("10 INVÁLIDA - campo faltante",    {"sepal_length_cm": 5.1}, 422),
]


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            status, text = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode()
    return status, json.loads(text), (time.perf_counter() - t0) * 1000


def main():
    evidencias, fails = [], 0
    for name, path in (("GET /health", "/health"), ("GET /model-info", "/model-info")):
        st, js, ms = call("GET", path)
        print(f"\n{name} -> {st} ({ms:.1f} ms)\n{json.dumps(js, indent=2, ensure_ascii=False)}")
        evidencias.append({"test": name, "status": st, "ms": round(ms, 1), "response": js})
        fails += st != 200

    print(f"\n{'Caso':36} {'HTTP':>5} {'esperado':>9} {'ms':>8}  resultado")
    lat = []
    for name, body, expected in CASES:
        st, js, ms = call("POST", "/predict", body)
        ok = st == expected
        fails += not ok
        if st == 200:
            lat.append(ms)
            res = f"{js['prediction']} (id={js['class_id']}, versión {js['model_version']})"
        else:
            res = "; ".join(f"{'.'.join(map(str, d['loc'][1:]))}: {d['msg']}" for d in js.get("detail", []))
        print(f"{name:36} {st:>5} {expected:>9} {ms:8.1f}  {'OK ' if ok else 'FALLÓ '}{res}")
        evidencias.append({"test": name, "request": body, "status": st, "ms": round(ms, 1), "response": js})

    if lat:
        print(f"\nLatencia /predict (HTTP completo, ms): min={min(lat):.1f} media={statistics.mean(lat):.1f} max={max(lat):.1f}")
    Path("evidencias").mkdir(exist_ok=True)
    Path("evidencias/api_tests.json").write_text(json.dumps(evidencias, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'TODO OK' if not fails else f'{fails} PRUEBA(S) FALLARON'} · detalle en evidencias/api_tests.json")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
