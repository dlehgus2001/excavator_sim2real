"""Replay highest / spatial / temporal selectors from recorded terrain grids."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from excavator_core import kinematics as K,gridmap as G
from excavator_core.terrain_target import TerrainFrame,TemporalTargetSelector,candidates,select_highest


def metrics(values):
    pairs=[np.linalg.norm(a[:2]-b[:2]) for a,b in zip(values,values[1:]) if a is not None and b is not None]
    return dict(frames=len(values),output_fraction=sum(v is not None for v in values)/max(len(values),1),
                jumps_gt_01m=int(np.sum(np.array(pairs)>.1)),adjacent_valid_pairs=len(pairs),
                mean_adjacent_xy_m=float(np.mean(pairs)) if pairs else None)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('logs',type=Path,nargs='+')
    p.add_argument('--out',type=Path)
    args=p.parse_args(); results=[]
    for path in args.logs:
        with np.load(path,allow_pickle=False) as data:
            if 'terrain_height' not in data:
                results.append(dict(log=str(path),status='no_terrain_frames')); continue
            spec=G.GridSpec(float(data['terrain_res']),data['terrain_height'].shape[1],data['terrain_origin'])
            selector=TemporalTargetSelector(); values={k:[] for k in 'HSF'}
            last_t=-np.inf
            for i,height in enumerate(data['terrain_height']):
                t=float(data['terrain_t'][i])
                if t-last_t>1.: selector.reset()
                last_t=t
                frame=TerrainFrame(height,data['terrain_count'][i],data['terrain_conf'][i],spec)
                cs=candidates(frame,K.GEOM_V1,drop_xy=np.array([4.,3.]),drop_r=1.5)
                c=selector.update(cs)
                values['H'].append(select_highest(frame,K.GEOM_V1,drop_xy=np.array([4.,3.]),drop_r=1.5))
                values['S'].append(cs[0].xyz.copy() if cs else None)
                values['F'].append(c.xyz.copy() if c else None)
            results.append(dict(log=str(path),selectors={k:metrics(v) for k,v in values.items()}))
    output=json.dumps(results,indent=2); print(output)
    if args.out: args.out.write_text(output,encoding='utf-8')


if __name__=='__main__': main()
