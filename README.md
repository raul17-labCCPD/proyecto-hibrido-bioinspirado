# Búsqueda y Rescate Autónomo con Inteligencia Artificial Híbrida (DQN + NSA)

¡Bienvenido al proyecto de **Aprendizaje Automático Bioinspirado**! 

Este proyecto resuelve un problema complejo de la Inteligencia Artificial: enseñar a un dron autónomo a encontrar a un superviviente en una zona de desastre (un mapa de 16x16). Dado que el dron no recibe ninguna pista de dónde está la víctima hasta que la encuentra (*sparse rewards* o recompensas dispersas), la exploración puramente aleatoria fracasa. 

Para solucionarlo, hemos creado un **Agente Híbrido** que combina:
1. **Deep Q-Network (DQN):** Una red neuronal que aprende a tomar decisiones (Aprendizaje por Refuerzo).
2. **Algoritmo de Selección Negativa (NSA):** Un módulo inspirado en el sistema inmunológico humano que actúa como un "radar de novedad", inyectando curiosidad al dron para que explore zonas desconocidas de forma estructurada.

---

## Estructura del Proyecto

Antes de empezar, aquí se proporciona un resumen de lo que hace cada archivo para que no te pierdas:

*  **`dqn.py`**: Contiene la red neuronal matemática y la memoria del agente (*Replay Buffer*).
*  **`nsa.py`**: El componente bioinspirado. Crea detectores para saber qué partes del mapa son nuevas y cuáles ya son conocidas (*Self*).
*  **`agente_hibrido.py`**: El "pegamento". Junta la red neuronal (DQN) con la curiosidad (NSA) para que el dron tome decisiones basadas en ambas.
*  **`env_wrapper.py`**: Prepara el mapa de simulación (`MiniGrid`) y restringe los movimientos del dron para que no haga trampas.
*  **`main.py`**: El motor de entrenamiento. Ejecuta varias configuraciones y semillas para encontrar el dron perfecto y lo guarda.
*  **`plot_results.py`**: Lee los datos del entrenamiento y dibuja gráficas profesionales.
*  **`visualizacon_escenario.py`**: Abre una ventana donde se puede ver al dron entrenado navegando por el mapa en tiempo real.

---

## Paso 1: Preparativos e Instalación

Para ejecutar este proyecto se necesita tener **Python** instalado en el ordenador (se recomienda la versión 3.8 o superior).

### 1.1 Crear un Entorno Virtual (Recomendado)
Para no mezclar las librerías de este proyecto con otros que se tengan en el PC, es una buena práctica crear un "entorno virtual". Abre la terminal (Símbolo del sistema en Windows o Terminal en Mac/Linux), navega hasta la carpeta del proyecto y ejecuta:

**En Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### 1.2 Instalar las librerías necesarias
Con el entorno virtual activado, instala todas las dependencias ejecutando este comando:
```bash
pip install torch gymnasium minigrid numpy pandas matplotlib seaborn scipy
```
**Nota:** Esto instalará la inteligencia artificial (PyTorch), el simulador (Gymnasium y MiniGrid), y las herramientas de datos y gráficas (NumPy, Pandas, Matplotlib).

---

## Paso 2: Instrucciones de Ejecución

El proyecto está diseñado para ejecutarse en un orden lógico: Entrenar ➔ Evaluar ➔ Visualizar. Sigue estos pasos:

### Fase A: Entrenamiento del Modelo
El primer paso es dejar que el dron aprenda. Para ello, se ejecutará el script principal:
```bash
python main.py
```
**¿Qué ocurrirá?**
- El código empezará a entrenar 3 configuraciones distintas, repitiendo cada una 5 veces (semillas) para asegurar que los resultados son sólidos.

- Se verá en la consola mensajes indicando el tiempo que tarda y si ha logrado un nuevo récord.

- Este proceso tomará entre 20 y 25 minutos aproximadamente.

- Al terminar, se crearán dos carpetas nuevas automáticamente:

    - data/: Con archivos .csv de todos los resultados.

    - models/: Donde se guardará el "cerebro" del mejor dron (modelo_optimo.pth y sus metadatos).

### Fase B: Generación de Gráficas
Una vez que el entrenamiento haya terminado y exista la carpeta data/, se pueden generar las gráficas del proyecto:
```bash
python plot_results.py
```
**¿Qué ocurrirá?**
 
- Aparecerán unas ventanas mostrándote las curvas de aprendizaje, la eficiencia y el coste de las distintas configuraciones.
 
- Se creará una carpeta figures/ donde se guardarán automáticamente imágenes en alta calidad (barrido_hiperparametros.png y metricas_adicionales.png) listas para incluir en un informe.

### Fase C: Ver al Dron en Acción (Simulador)
Ahora vamos a cargar el cerebro del dron que mejor ha aprendido y lo pondremos a volar en el simulador:
```bash
python visualizacon_escenario.py
```
**¿Qué ocurrirá?**

- Se abrirá una ventana gráfica mostrando un mapa con una cuadrícula negra.

- Se verá un triángulo rojo (el dron) moviéndose de forma autónoma hasta encontrar la casilla verde (el objetivo a rescatar).

- La consola informará en cuántos pasos ha logrado completar la misión.

## SOLUCIÓN A PROBLEMAS COMUNES

- El simulador no se abre o da error: Asegurarse de que el entrenamiento (main.py) ha terminado completamente antes de intentar abrir visualizacon_escenario.py. El simulador necesita leer el archivo models/modelo_optimo_meta.json para saber qué dron cargar.

- Error de "Módulo no encontrado": Significa que falta instalar alguna librería. Hay que asegurarse de tener el entorno virtual activado y repetir el paso 1.2 (pip install ...).

- El entrenamiento va muy lento: El entrenamiento hace un uso intensivo del procesador. Intentar cerrar otras aplicaciones pesadas (como navegadores con muchas pestañas o videojuegos) mientras main.py está corriendo.