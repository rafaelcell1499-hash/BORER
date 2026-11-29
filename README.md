# Restaurador de Fotos Antiguas (Windows 11)

Programa con interfaz gráfica para restaurar fotos antiguas: quita rayones y polvo, reduce ruido,
recupera contraste y color desvanecido y mejora la nitidez **sin cambiar la apariencia** de personas ni fondos.

## Cómo compilar el .exe con GitHub Actions
1. Crea un repositorio en GitHub y sube **todo el contenido** de este zip (incluida la carpeta `.github`).
2. Ve a la pestaña **Actions** → *Build Windows EXE* → **Run workflow** (también corre solo al hacer push).
3. Al terminar (≈3-5 min) descarga el artefacto **RestauradorFotos-Windows** → contiene `RestauradorFotos.exe`.
4. Opcional: crea un tag `v1.0` (`git tag v1.0 && git push --tags`) y el .exe se publica en *Releases*.

> Windows SmartScreen puede avisar porque el .exe no está firmado: «Más información» → «Ejecutar de todas formas».

## Uso
- **Abrir foto** → ajusta los controles → **Restaurar**. Arrastra la línea del visor para comparar antes/después.
- **Procesar carpeta**: restaura todas las fotos y las guarda en la subcarpeta `restauradas`.
- **Sin IA**: todo se procesa en tu PC (OpenCV), sin internet.
- **Con IA (opcional)**: en *Configuración* pega tu **API key** de Gemini u OpenAI y marca «Usar IA».
  - Gemini: https://aistudio.google.com/apikey  (modelo por defecto `gemini-2.5-flash-image`)
  - OpenAI: https://platform.openai.com/api-keys (modelo por defecto `gpt-image-1`, puede requerir verificar la organización)
  - Los nombres de modelo son editables; «Probar conexión» lista los modelos de imagen disponibles en tu cuenta.
  - Las suscripciones ChatGPT Plus / Gemini Advanced **no** dan acceso por API; se necesita una API key (con costo por uso).
  - **Intensidad IA**: mezcla el resultado de la IA con el local. Baja el valor si quieres máxima fidelidad al original.
  - Las claves se guardan en el Administrador de credenciales de Windows.

## Probar sin compilar
```
pip install -r requirements.txt
python main.py
```
