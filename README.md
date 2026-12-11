# Humanoid_RL
Repo for training RL Algorithms on Humanoid models with different DOFs

## Use this repository
```sh
git clone https://github.com/virajawate/Humanoid_RL.git
cd Humanoid_RL
```

Activate the virtual environment (it holds pybullet, gymnasium and stable-baselines3)
```sh
source .hrl_env/bin/activate
```

Run the humanoid on pybullet
```sh
python3 ./scripts/pybullet_g1.py
```

Run the G1 Gym environment with random actions in the PyBullet GUI, 3000 steps by default (Ctrl+C to stop)
```sh
python3 ./scripts/train_g1.py
```

Same run without the GUI, for 1000 steps with a fixed seed
```sh
python3 ./scripts/train_g1.py --headless --total-steps 1000 --seed 0
```