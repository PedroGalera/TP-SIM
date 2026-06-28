# TP 5 - Simulación Palacio Ferreyra

Aplicación de simulación de eventos discretos desarrollada con FastAPI y un
frontend HTML/JavaScript vanilla.

## Instalación y ejecución

Desde la carpeta raíz:

```powershell
py -m pip install -r requirements.txt
py -m uvicorn backend.main:app --reload
```

También se puede reemplazar `py` por `python`.

La documentación queda disponible en:

```text
http://127.0.0.1:8000/docs
```

Abrir `index.html` con Live Server para usar la interfaz.

## Primer endpoint a probar

`POST /simular`

El auditor numérico está disponible en:

`GET /rk-tabla?edad=30`
