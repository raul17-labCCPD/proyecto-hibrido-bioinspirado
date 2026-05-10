import json
import time
import torch
import gymnasium as gym
import minigrid
from env_wrapper import RescueEnvWrapper
from agente_hibrido import HybridDQNAgent

def ver_dron_en_accion():
    print("Iniciando simulador visual de Búsqueda y Rescate...")

    # --- Cargamos los metadatos del mejor modelo global ---
    # Esto evita tener que hardcodear el tamaño de la red, que puede variar
    # según qué configuración ganó el entrenamiento.
    meta_path = "models/modelo_optimo_meta.json"
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"No se encontró '{meta_path}'.\n"
            "Asegúrate de haber ejecutado main.py al menos una vez para generar el modelo óptimo."
        )

    hidden = meta["hidden"]
    r_self  = meta["r_self"]
    print(f"  Modelo cargado: {meta['config_name']} | semilla {meta['seed']} "
          f"| retorno medio (últimos 100 ep): {meta['mean_return_last100']:.2f}")
    print(f"  Arquitectura: hidden={hidden}, r_self={r_self}")

    # 1. Instanciamos el entorno con render_mode="human"
    env = RescueEnvWrapper("MiniGrid-Empty-16x16-v0", render_mode="human")
    
    # 2. Instanciamos el agente con los hiperparámetros exactos del mejor modelo
    agent = HybridDQNAgent(
        is_hybrid=True, 
        action_dim=env.action_space.n, 
        hidden=hidden,   # leído del JSON, no hardcodeado
        r_self=r_self    # leído del JSON, no hardcodeado
    )
    
    # 3. Cargamos los pesos del mejor modelo global
    agent.policy_net.load_state_dict(torch.load("models/modelo_optimo.pth"))
    
    # Dejamos un 10% de exploración para que no se quede atascado contra paredes
    agent.epsilon = 0.1 

    episodios_a_mostrar = 3
    
    for ep in range(episodios_a_mostrar):
        state, _ = env.reset()
        terminado = False
        pasos = 0
        print(f"\n--- Iniciando Misión de Rescate {ep + 1} ---")

        while not terminado:
            env.render()
            
            action = agent.act(state)
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            terminado = terminated or truncated
            state = next_state
            pasos += 1
            
            time.sleep(0.15) 
            
        if reward > 0:
            print(f"¡Víctima encontrada en {pasos} pasos!")
        else:
            print(f"Misión fallida (batería agotada tras {pasos} pasos).")
            
        time.sleep(1)

    env.close()
    print("Simulación terminada.")

if __name__ == "__main__":
    ver_dron_en_accion()