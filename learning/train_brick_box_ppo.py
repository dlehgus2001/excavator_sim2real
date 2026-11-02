"""PPO construction, paired checkpoints and explicit opt-in training CLI.

Default is a dry configuration check. This task never enables --train.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from excavator_core import interface as I
from learning.evaluation import checkpoint_material


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config(seed=42,material='brick',objective='cycle'):
    if material != 'brick':
        raise ValueError(f'unknown material: {material}')
    if objective != 'cycle':
        raise ValueError(f'unknown objective: {objective}')
    return dict(task='brick_box_v1',obs_dim=I.BB_OBS_DIM,actions=list(I.JOINT_NAMES),
                privileged_obs=True,lidar_policy_input=False,n_bricks=I.BB_N_BRICKS,
                box='/World/DropZone',seed=seed,ppo=I.BB_PPO_CONFIG)


def checkpoint_compatibility(metadata, material='brick', scene_count=None, objective='cycle'):
    saved_material = checkpoint_material(metadata)
    if saved_material != material:
        raise ValueError(f'checkpoint material {saved_material!r} does not match --material {material}')
    expected = config(metadata['seed'],material,objective)
    for key in ('task','obs_dim','actions','privileged_obs','box','lidar_policy_input'):
        if metadata.get(key) != expected[key]:
            raise ValueError(f'incompatible checkpoint {key}')
    if scene_count is not None and metadata.get('n_bricks') != scene_count:
        raise ValueError(f'checkpoint count {metadata.get("n_bricks")} differs from scene {scene_count}')
    return saved_material


def checked_device(device='cpu'):
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. GPU training requires a CUDA-enabled PyTorch and NVIDIA GPU.')
    return device


def make_model(env,seed=42,device='cpu'):
    from stable_baselines3 import PPO
    return PPO('MlpPolicy',env,seed=seed,device=checked_device(device),verbose=0,**I.BB_PPO_CONFIG)


def save_pair(model, normalized, destination, metadata):
    """Publish a complete model+normalizer+manifest directory atomically."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'checkpoint already exists: {destination}')
    destination.parent.mkdir(parents=True,exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=destination.name+'.partial-',dir=destination.parent))
    model.save(temp/'model.zip')
    normalized.save(temp/'vecnormalize.pkl')
    manifest = dict(metadata,num_timesteps=int(model.num_timesteps),
                    hashes={name:sha256(temp/name) for name in ('model.zip','vecnormalize.pkl')})
    (temp/'config.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    temp.rename(destination)


def load_pair(directory, vec_env, inference=True,device='cpu',material='brick'):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    directory = Path(directory)
    metadata = json.loads((directory/'config.json').read_text(encoding='utf-8'))
    counts = vec_env.get_attr('n')
    if len(counts)!=1:
        raise ValueError('checkpoint requires one environment')
    checkpoint_compatibility(metadata,material,counts[0])
    for name in ('model.zip','vecnormalize.pkl'):
        if sha256(directory/name)!=metadata['hashes'][name]:
            raise ValueError(f'checkpoint integrity failure: {name}')
    norm = VecNormalize.load(str(directory/'vecnormalize.pkl'),vec_env)
    norm.training = not inference
    norm.norm_reward = not inference
    model = PPO.load(str(directory/'model.zip'),env=norm,device=checked_device(device))
    return model,norm,metadata


def paired_callback(destination,metadata,every=10000):
    from stable_baselines3.common.callbacks import CheckpointCallback
    class PairedCheckpoint(CheckpointCallback):
        def _on_step(self):
            if self.n_calls%self.save_freq==0:
                save_pair(self.model,self.training_env,Path(destination)/f'step_{self.num_timesteps}',metadata)
            return True
    return PairedCheckpoint(save_freq=every,save_path=str(destination),save_vecnormalize=True)


def progress_callback(requested_steps):
    from stable_baselines3.common.callbacks import BaseCallback
    class StepProgress(BaseCallback):
        def _on_training_start(self):
            self.started = time.monotonic()
            self.start_step = self.model.num_timesteps
            self.episode = 1
            self.episode_step = 0
            self.episode_return = 0.

        def _on_step(self):
            # Read the original reward, before VecNormalize scales it for PPO.
            reward = float(self.training_env.get_original_reward()[0])
            info = self.locals['infos'][0]
            done = bool(self.locals['dones'][0])
            self.episode_step += 1
            self.episode_return += reward
            elapsed = time.monotonic()-self.started
            completed = self.num_timesteps-self.start_step
            reason = info.get('termination_reason') or ('timeout' if done else '-')
            mass = f' bucket_kg={info.get("M_bucket_kg",0.):.3f} delivered_kg={info["M_t_kg"]:.3f}' if 'M_t_kg' in info else ''
            if 'stable_hold_steps' in info:
                mass+=f' stable_s={info["stable_hold_steps"]/I.CONTROL_HZ:.1f}'
            print(f'[PPO] step={self.num_timesteps} run={completed}/{requested_steps} '
                  f'episode={self.episode} ep_step={self.episode_step} '
                  f'reward={reward:+.4f} ep_return={self.episode_return:+.4f} '
                  f'deposited={info.get("D_t",0)} in_bucket={info.get("in_bucket",0)}{mass} '
                  f'elapsed={elapsed:.1f}s fps={completed/max(elapsed,1e-9):.2f} '
                  f'end={reason}',flush=True)
            if done:
                self.episode += 1
                self.episode_step = 0
                self.episode_return = 0.
            return True

        def _on_rollout_end(self):
            print(f'[PPO] rollout complete at step={self.num_timesteps}; updating policy...',flush=True)
    return StepProgress()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--headless',action='store_true')
    p.add_argument('--material',choices=('brick',),default='brick')
    p.add_argument('--objective',choices=('cycle',),default='cycle')
    p.add_argument('--device',choices=('cuda','cpu'),default='cpu',help='PPO device (default: cpu; explicit cuda requires a GPU)')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--init-checkpoint',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--train',action='store_true',help='explicit learning opt-in; also requires BB_ALLOW_TRAIN=1')
    p.add_argument('--steps',type=int,default=1000000)
    p.add_argument('--checkpoints',type=Path,default=None,help='default runs/brick_box_ppo')
    p.add_argument('--predict-steps',type=int,default=0,help='inference only (no updates)')
    p.add_argument('--max-wall-s',type=float,default=None,help='runtime bound; default 180s for inference, unlimited for explicit training')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    metadata = config(args.seed,args.material,args.objective)
    if args.checkpoints is None:
        args.checkpoints = ROOT/'runs/brick_box_ppo'
    print(json.dumps(metadata,indent=2),flush=True)
    if args.train and os.environ.get('BB_ALLOW_TRAIN')!='1':
        print('Learning refused: --train also requires BB_ALLOW_TRAIN=1.',file=sys.stderr)
        return 2
    if not args.train and not args.init_checkpoint and not args.resume and not args.predict_steps:
        print('Dry run: learning disabled. Use smoke_brick_box.py for bounded validation.')
        return 0
    if args.steps<1 or args.predict_steps<0:
        raise ValueError('invalid step count')
    if args.init_checkpoint and args.init_checkpoint.exists():
        raise FileExistsError(f'checkpoint already exists: {args.init_checkpoint}')
    if args.resume:
        checkpoint_compatibility(json.loads((args.resume/'config.json').read_text(encoding='utf-8')),args.material,objective=args.objective)
    device = checked_device(args.device)
    print(f'PPO device: {device}',flush=True)
    checkpoint_output = None
    if args.train:
        args.checkpoints.mkdir(parents=True,exist_ok=True)
        checkpoint_output = Path(tempfile.mkdtemp(prefix='run-',dir=args.checkpoints))
        print(f'Checkpoint run directory: {checkpoint_output}',flush=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless':args.headless})
    try:
        from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
        budget = args.max_wall_s if args.max_wall_s is not None else (float('inf') if args.train else 180.)
        from sim_isaac.brick_box_env import BrickBoxEnv
        env = BrickBoxEnv(app,headless=args.headless,max_wall_s=budget)
        raw = DummyVecEnv([lambda:env])
        if args.resume:
            model,norm,metadata = load_pair(args.resume,raw,inference=not args.train,device=device,material=args.material)
            if args.seed!=metadata['seed']:
                print(f'Resume uses checkpoint seed {metadata["seed"]}; CLI seed was {args.seed}.',flush=True)
        else:
            norm = VecNormalize(raw,norm_obs=True,norm_reward=True)
            model = make_model(norm,args.seed,device=device)
        metadata = dict(metadata,device=str(model.device))
        if args.init_checkpoint:
            save_pair(model,norm,args.init_checkpoint,metadata)
        if args.predict_steps:
            norm.training=False; norm.norm_reward=False
            obs = norm.reset()
            for _ in range(args.predict_steps):
                action,_ = model.predict(obs,deterministic=True)
                obs,_,_,_ = norm.step(action)
        if args.train:
            # The only learning call: unreachable without both explicit gates.
            model.learn(total_timesteps=args.steps,reset_num_timesteps=not bool(args.resume),
                        callback=[progress_callback(args.steps),paired_callback(checkpoint_output,metadata)])
            save_pair(model,norm,checkpoint_output/f'final_{model.num_timesteps}',metadata)
        norm.close()
        return 0
    finally:
        app.close()


if __name__=='__main__':
    sys.exit(main())
