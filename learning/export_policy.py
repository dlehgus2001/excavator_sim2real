"""Export deterministic SB3 actor + VecNormalize stats for numpy deployment."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize
from learning.train_tracker_ppo import CoreVecEnv
from excavator_core.tracker import KinematicArmEnv, MlpPolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    model = PPO.load(args.run/'model.zip',device='cpu')
    env = VecNormalize.load(args.run/'vecnormalize.pkl',CoreVecEnv(KinematicArmEnv(8,123)))
    env.training = False
    actor = model.policy
    arrays = dict(obs_mean=env.obs_rms.mean,obs_var=env.obs_rms.var,obs_eps=env.epsilon,obs_clip=env.clip_obs)
    for name,layer in [('0',actor.mlp_extractor.policy_net[0]),('1',actor.mlp_extractor.policy_net[2]),('_mu',actor.action_net)]:
        arrays['W'+name] = layer.weight.detach().cpu().numpy()
        arrays['b'+name] = layer.bias.detach().cpu().numpy()
    np.savez(args.run/'policy.npz',**arrays)
    if args.verify:
        core = KinematicArmEnv(8,321)
        samples = []
        rng = np.random.default_rng(123)
        for _ in range(125):
            samples.append(core.step(rng.uniform(-1,1,(8,4)))[0])
        raw = np.concatenate(samples)
        expected = model.predict(env.normalize_obs(raw),deterministic=True)[0]
        actual = MlpPolicy.from_npz(args.run/'policy.npz').act(raw)
        diff = float(np.max(np.abs(expected-actual)))
        status = dict(observations=len(raw),max_abs_diff=diff,passed=diff<=1e-5)
        (args.run/'export_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
        print(status)
        assert status['passed']


if __name__=='__main__':
    main()
