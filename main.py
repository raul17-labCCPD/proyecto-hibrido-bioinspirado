import os
import time
import random
import numpy as np
import pandas as pd
import torch
from env_wrapper import RescueEnvWrapper
from agente_hibrido import HybridDQNAgent
import json

def train_agent(agent, env, episodes=150):
    history = []
    
    for ep in range(episodes):
        state, _ = env.reset()
        total_r = 0
        ep_alphas = [] 
        
        for step in range(env.spec.max_episode_steps):
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if done and reward > 0:
                reward = 50.0  
            elif not done:
                reward -= 0.05 
            
            if agent.is_hybrid:
                alpha = agent.nsa.get_anomaly_score(state)
                ep_alphas.append(alpha)
                shaped_reward = reward + (agent.lambda_bonus * alpha)
                agent.nsa.add_to_self(state)
            else:
                shaped_reward = reward
                
            agent.buffer.push(agent._augment_state(state), action, shaped_reward, agent._augment_state(next_state), done)
            agent.train_step()
            total_r += reward 
            state = next_state
            if done: break
            
        mean_alpha = 0.0
        if agent.is_hybrid:
            agent.nsa.mature_detectors()
            mean_alpha = sum(ep_alphas)/len(ep_alphas) if ep_alphas else 0.0
            agent.lambda_bonus *= 0.995
            
        agent.epsilon = max(agent.eps_min, agent.epsilon * agent.eps_decay)
        if ep % 20 == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
            
        history.append({"episode": ep, "return": total_r, "anomaly_score": mean_alpha})
        
    return pd.DataFrame(history)

def run_sweep_and_save():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    seeds = [42, 123, 999, 7, 55] 
    episodes = 400

    configs = [
        {"id": 1, "name": "Config 1", "lr": 5e-4, "r_self": 0.1, "hidden": 64},
        {"id": 2, "name": "Config 2", "lr": 1e-3, "r_self": 0.05, "hidden": 32},
        {"id": 3, "name": "Config 3", "lr": 1e-4, "r_self": 0.2, "hidden": 128}
    ]
    
    env = RescueEnvWrapper("MiniGrid-Empty-16x16-v0")
    start_time = time.time()
    
    best_return_global = -float('inf')
    
    for conf in configs:
        print(f"\n=========================================")
        print(f" Iniciando {conf['name']}")
        print(f"=========================================")
        
        best_return_for_this_config = -float('inf') 

        timing_data = [] 
        
        for s in seeds:
            print(f"  --- Ejecutando Semilla {s} ---")
            random.seed(s); np.random.seed(s); torch.manual_seed(s)

            t0 = time.time()
            agent_base = HybridDQNAgent(is_hybrid=False, action_dim=env.action_space.n, lr=conf['lr'], hidden=conf['hidden'])
            df_base = train_agent(agent_base, env, episodes)
            df_base.to_csv(f"data/config{conf['id']}_seed{s}_base.csv", index=False)
            time_base = time.time() - t0

            t1 = time.time()
            agent_hybrid = HybridDQNAgent(is_hybrid=True, action_dim=env.action_space.n, lambda_bonus=0.02, lr=conf['lr'], hidden=conf['hidden'], r_self=conf['r_self'])
            df_hyb = train_agent(agent_hybrid, env, episodes)
            df_hyb.to_csv(f"data/config{conf['id']}_seed{s}_hyb.csv", index=False)
            time_hyb = time.time() - t1
            
            # Imprimimos el coste computacional exigido
            print(f"      [Tiempo] Baseline: {time_base:.1f}s | Híbrido: {time_hyb:.1f}s | Sobrecoste Bio: {((time_hyb-time_base)/time_base)*100:.1f}%")

            timing_data.append({
                "seed": s,
                "time_base": time_base,
                "time_hyb": time_hyb
            })

            current_mean_return = df_hyb['return'].tail(100).mean()
            
            if current_mean_return > best_return_for_this_config:
                best_return_for_this_config = current_mean_return
                nombre_archivo = f"models/modelo_optimo_config{conf['id']}.pth"
                torch.save(agent_hybrid.policy_net.state_dict(), nombre_archivo)
                print(f"  [!] Nuevo récord para {conf['name']}: {current_mean_return:.2f}. Guardado en '{nombre_archivo}'")
                
            if current_mean_return > best_return_global:
                best_return_global = current_mean_return
                torch.save(agent_hybrid.policy_net.state_dict(), "models/modelo_optimo.pth")
                meta = {
                    "hidden": conf['hidden'],
                    "r_self": conf['r_self'],
                    "config_id": conf['id'],
                    "config_name": conf['name'],
                    "seed": s,
                    "mean_return_last100": current_mean_return
                }
                with open("models/modelo_optimo_meta.json", "w") as f:
                    json.dump(meta, f, indent=2)
                print(f"  [★] ¡NUEVO RÉCORD GLOBAL! {conf['name']} | semilla {s} | retorno medio: {current_mean_return:.2f}")

        df_timing = pd.DataFrame(timing_data)
        df_timing.to_csv(f"data/timing_config{conf['id']}.csv", index=False)
                
    print(f"\n¡Entrenamiento completado! Datos en /data, modelos en /models.")
    print(f"Mejor modelo global: retorno medio {best_return_global:.2f} (ver modelo_optimo_meta.json para detalles)")
    print(f"Tiempo total: {(time.time() - start_time)/60:.2f} min")

if __name__ == "__main__":
    run_sweep_and_save()