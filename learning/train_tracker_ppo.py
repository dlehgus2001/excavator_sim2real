"""Isaac-bundled SB3 PPO, without SimulationApp. Small smoke: --timesteps 1024 --n-envs 8."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from excavator_core import interface as I
from excavator_core.tracker import KinematicArmEnv


class CoreVecEnv(VecEnv):
    def __init__(self, core):
        self.core = core
        super().__init__(core.n_envs,spaces.Box(-np.inf,np.inf,(38,),np.float32),spaces.Box(-1.,1.,(4,),np.float32))

    def reset(self):
        return self.core.reset()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        return self.core.step(self.actions)

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.core,attr_name,None) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.core,attr_name,value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name=='get_wrapper_attr':
            return self.get_attr(args[0],indices)
        return [getattr(self.core,method_name)(*args,**kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


class Metrics(BaseCallback):
    def _on_step(self):
        infos = self.locals['infos']
        for key in infos[0]['terms']:
            self.logger.record_mean('reward/'+key,np.mean([i['terms'][key] for i in infos]))
        for info in infos:
            if 'episode' in info:
                self.logger.record_mean('rollout/success_rate',float(info['success']))
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--timesteps',type=int,default=I.CX_PPO['total_steps'])
    p.add_argument('--n-envs',type=int,default=I.CX_PPO['n_envs'])
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='cpu')
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    h = I.CX_PPO
    env = VecNormalize(CoreVecEnv(KinematicArmEnv(args.n_envs,args.seed)),norm_obs=True,norm_reward=False,clip_obs=10.)
    model = PPO('MlpPolicy',env,n_steps=h['n_steps'],batch_size=min(h['batch_size'],args.n_envs*h['n_steps']),
                n_epochs=h['n_epochs'],learning_rate=h['lr'],clip_range=h['clip'],gae_lambda=h['gae'],gamma=h['gamma'],
                policy_kwargs=dict(net_arch=dict(pi=list(h['net']),vf=list(h['net']))),device=args.device,seed=args.seed,verbose=1)
    model.set_logger(configure(str(args.out),['stdout','csv']))
    initial = {k:v.detach().clone() for k,v in model.policy.state_dict().items()}
    started = time.monotonic()
    model.learn(args.timesteps,callback=Metrics(),log_interval=1)
    # Flush the final update too; SB3's iteration log precedes that iteration's update.
    model.logger.dump(model.num_timesteps)
    model.save(args.out/'model')
    env.save(args.out/'vecnormalize.pkl')
    params_finite = all(torch.isfinite(v).all().item() for v in model.policy.state_dict().values())
    changed = any(not torch.equal(initial[k],v) for k,v in model.policy.state_dict().items())
    losses = {k:float(v) for k,v in model.logger.name_to_value.items() if k.startswith('train/') and np.isscalar(v)}
    # dump clears values; progress.csv remains the durable loss record.
    import csv
    with (args.out/'progress.csv').open() as f:
        rows = list(csv.DictReader(f))
    losses = {k:float(v) for row in rows for k,v in row.items() if k.startswith('train/') and v}
    loaded = PPO.load(args.out/'model.zip',device=args.device)
    obs = env.reset()
    before = model.predict(obs,deterministic=True)[0]
    after = loaded.predict(obs,deterministic=True)[0]
    status = dict(timesteps=model.num_timesteps,requested=args.timesteps,elapsed_s=time.monotonic()-started,
                  params_finite=params_finite,params_changed=changed,losses=losses,
                  losses_finite=bool(losses) and all(np.isfinite(v) for v in losses.values()),
                  save_load_max_abs=float(np.max(np.abs(before-after))),inference_finite=bool(np.isfinite(after).all()),
                  torch=torch.__version__,claim='pipeline smoke only; no trained performance claim')
    (args.out/'smoke_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    config = {k:getattr(I,k) for k in dir(I) if k.startswith('CX_')}
    config.update(git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),seed=args.seed,n_envs=args.n_envs)
    (args.out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(json.dumps(status,indent=2))
    assert params_finite and changed and status['losses_finite'] and status['inference_finite'] and status['save_load_max_abs']<=1e-7


if __name__=='__main__':
    main()
