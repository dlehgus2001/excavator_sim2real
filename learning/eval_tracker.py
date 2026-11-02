"""Seeded task bank, numpy PPO/DLS evaluation; results are measurements, not gates."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from excavator_core import interface as I
from excavator_core.tracker import KinematicArmEnv, DlsTracker, MlpPolicy, fk_batch
from excavator_core.waypoints import PathState, pitch_error_deg


def task_bank(n, seed):
    env = KinematicArmEnv(1,seed)
    result = []
    for i in range(n):
        env.reset()
        result.append(dict(id=f'P{i+1:02d}',q0=env.q[0].tolist(),wps=env.paths[0].wps.tolist(),mode=env.modes[0]))
    return result


def evaluate(tasks, policy=None, max_steps=600):
    result = []
    for task in tasks:
        env = KinematicArmEnv(1,0,episode_steps=max_steps)
        env.q[0] = task['q0']
        env.paths[0],env.modes[0] = PathState(np.array(task['wps'])),task['mode']
        env.tau[:] = I.CX_ACTUATOR_TAU_S; env.vscale[:] = 1.
        # Evaluation can use the paper's 30 s deadline; training stays at 200 steps.
        # A terminal observation captures the final state before auto-reset.
        success, terminal_error, phi0 = False, np.inf, I.CX_PITCH_OFFSET_DEG+np.degrees(np.sum(env.q[0,:3]))
        for step in range(max_steps):
            a = policy.act(env.obs(0)) if policy is not None else DlsTracker().act(env.q[0],env.paths[0],env.modes[0])
            _,_,done,infos = env.step(a[None])
            if done[0]:
                success = infos[0]['success']
                terminal = infos[0]['terminal_observation']
                terminal_error = float(np.linalg.norm(terminal[15:18])*I.CX_DIST_NORM_M)
                phi = terminal[34]*180
                break
            terminal_error = float(np.linalg.norm(fk_batch(env.q)[0]-task['wps'][-1]))
            phi = I.CX_PITCH_OFFSET_DEG+np.degrees(np.sum(env.q[0,:3]))
        result.append(dict(id=task['id'],success=bool(success),tracking_s=(step+1)/I.CX_TRACKER_HZ,
                           terminal_error_m=terminal_error,pitch_change_deg=abs(float(pitch_error_deg(phi0,phi)))))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--dls',action='store_true'); g.add_argument('--policy',type=Path)
    p.add_argument('--tasks',type=int,default=50); p.add_argument('--seed',type=int,default=123)
    p.add_argument('--max-steps',type=int,default=600)
    p.add_argument('--write-tasks',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    tasks=task_bank(args.tasks,args.seed)
    if args.write_tasks:
        args.write_tasks.parent.mkdir(parents=True,exist_ok=True)
        args.write_tasks.write_text(json.dumps(tasks[:10],indent=2),encoding='utf-8')
    rows=evaluate(tasks,MlpPolicy.from_npz(args.policy) if args.policy else None,args.max_steps)
    result=dict(tracker='ppo' if args.policy else 'dls',seed=args.seed,tasks=rows,
                completion=float(np.mean([r['success'] for r in rows])),claim='brief error smoke only')
    print(json.dumps(result,indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
