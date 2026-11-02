"""Deterministic checkpoint evaluation only; learning and optimizer calls fail closed."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from excavator_core import interface as I
from learning.evaluation import checkpoint_material, evaluate_episodes, forbid_learning


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--resume', type=Path, required=True, help='paired checkpoint directory')
    p.add_argument('--material', choices=('brick',), default='brick')
    p.add_argument('--episodes', type=int, default=1)
    p.add_argument('--max-episode-steps', type=int, default=I.BB_EPISODE_STEPS,
                   help='smaller values produce explicitly bounded, incomplete episodes')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-wall-s', type=float, default=None,
                   help='bounded runtime including startup; default 3600 seconds per episode')
    p.add_argument('--out', type=Path, default=ROOT/'runs/material_eval/summary.json')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = dict(status='starting', training=False, optimizer_steps=0,
                  material=args.material, checkpoint=str(args.resume))
    app = None
    def publish():
        report['elapsed_s'] = time.monotonic()-started
        args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    publish()
    try:
        budget = args.max_wall_s if args.max_wall_s is not None else 3600.*args.episodes
        limit=I.BB_EPISODE_STEPS
        if args.episodes < 1 or not 1 <= args.max_episode_steps <= limit or budget <= 0:
            raise ValueError('invalid episodes, step bound, or wall time')
        metadata = json.loads((args.resume/'config.json').read_text(encoding='utf-8'))
        if checkpoint_material(metadata) != args.material:
            raise ValueError(f'checkpoint material {checkpoint_material(metadata)} differs from requested {args.material}')
        from learning.train_brick_box_ppo import load_pair, checked_device,checkpoint_compatibility
        checkpoint_compatibility(metadata,args.material)
        device = checked_device(args.device)
        forbid_learning()
        from isaacsim import SimulationApp
        app = SimulationApp({'headless': args.headless})
        from stable_baselines3.common.vec_env import DummyVecEnv
        from sim_isaac.brick_box_env import BrickBoxEnv
        env = BrickBoxEnv(app, headless=args.headless, n_bricks=metadata['n_bricks'],
                         seed=args.seed, max_wall_s=max(1., budget-(time.monotonic()-started)))
        raw = DummyVecEnv([lambda: env])
        model, norm, metadata = load_pair(args.resume, raw, inference=True, device=device,material=args.material)
        report.update(evaluate_episodes(env, model, norm, args.episodes, args.max_episode_steps, args.seed))
        report.update(status='passed', checkpoint_material=checkpoint_material(metadata),
                      legacy_checkpoint='material' not in metadata, device=str(model.device))
        norm.close()
        publish()
        return 0
    except Exception as exc:
        report.update(status='failed', error=repr(exc), traceback=traceback.format_exc())
        traceback.print_exc()
        publish()
        return 1
    finally:
        publish()
        print(json.dumps(report, indent=2), flush=True)
        if app is not None:
            app.close()


if __name__ == '__main__':
    sys.exit(main())
