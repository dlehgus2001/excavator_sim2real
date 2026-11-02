"""CPU-only real SB3 pair roundtrip; no simulator, learning or optimizer calls."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True,help='new pair directory; never overwrite')
    args=parser.parse_args(argv)
    import gymnasium as gym
    import numpy as np
    from stable_baselines3.common.vec_env import DummyVecEnv
    from learning.evaluation import checkpoint_material,forbid_learning,policy_hash,normalization_hash
    from learning.train_brick_box_ppo import load_pair,save_pair
    forbid_learning()
    metadata=json.loads((args.resume/'config.json').read_text(encoding='utf-8'))
    material=checkpoint_material(metadata)
    class ContractEnv(gym.Env):
        def __init__(self):
            self.n=metadata['n_bricks']
            self.action_space=gym.spaces.Box(-1.,1.,(4,),np.float32)
            self.observation_space=gym.spaces.Box(-np.inf,np.inf,(metadata['obs_dim'],),np.float32)
        def reset(self,seed=None,options=None):
            super().reset(seed=seed)
            return np.zeros(metadata['obs_dim'],np.float32),{}
        def step(self,action):
            raise AssertionError('contract roundtrip must not simulate or update anything')
    raw=DummyVecEnv([ContractEnv])
    model,norm,_=load_pair(args.resume,raw,inference=True,device='cpu',material=material)
    before=(policy_hash(model),normalization_hash(norm),int(model.num_timesteps))
    save_pair(model,norm,args.out,metadata)
    model,norm,reloaded=load_pair(args.out,raw,inference=True,device='cpu',material=material)
    after=(policy_hash(model),normalization_hash(norm),int(model.num_timesteps))
    assert before==after
    try:
        load_pair(args.resume,raw,inference=True,material='unknown')
    except ValueError as exc:
        assert 'material' in str(exc)
        rejection=str(exc)
    else:
        raise AssertionError('cross-material checkpoint load accepted')
    report=dict(status='passed',material=material,legacy_manifest='material' not in metadata,
        legacy_shape_preserved=('material' not in metadata)==('material' not in reloaded),
        policy_hash_before=before[0],policy_hash_after=after[0],normalization_unchanged=True,
        num_timesteps_before=before[2],num_timesteps_after=after[2],training=False,optimizer_steps=0,
        simulator_started=False,cross_material_rejected=rejection)
    (args.out/'roundtrip_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    norm.close()
    return 0


if __name__=='__main__': sys.exit(main())
