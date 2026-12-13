# ZenithHybrid — Rocket League Bot (RLBot + RocketSim PPO)

Bot híbrido em Python para **Rocket League** usando `RLBot` (`1.68.0`) com pipeline opcional de treino `PPO` em `RocketSim`.

## Estrutura
- `rlbot.cfg` / `bot.cfg` / `appearance.cfg` — Configuração oficial do RLBot para partidas locais/privadas.
- `src/bot.py` — Agente `ZenithHybrid`:
  - Kickoff com dodge/speed-angle
  - Interceptação usando `get_ball_prediction_struct()` (120 Hz)
  - Alinhamento de chute para o gol adversário
  - Controle 3D aéreo (`pd_aerial_orient`)
  - Shadow Defense / Goal-line Save
  - Recuperação no ar e coleta de boost pads
- `src/controllers.py` — Álgebra vetorial (`Vec3`, `Orientation`) e controladores PD.
- `train_ppo.py` — Ambiente `RocketSim` + `Gymnasium` + `Stable-Baselines3 PPO`.

## Como rodar no Rocket League
1. Instale as dependências:
   ```bash
   pip install rlbot rlgym rocketsim stable-baselines3 gymnasium torch
   ```
2. Abra o **RLBotGUI** (ou execute `python -m rlbot.runner` apontando para `rlbot.cfg`) com o Rocket League instalado (Epic/Steam).
3. Selecione **ZenithHybrid** (`bot.cfg`) e inicie uma partida local.

## Como treinar PPO offline (`RocketSim`)
Coloque os arquivos de malha de colisão da arena (`collision_meshes/`) na raiz do projeto e execute:
```bash
python train_ppo.py --steps 5000000 --envs 4
```
