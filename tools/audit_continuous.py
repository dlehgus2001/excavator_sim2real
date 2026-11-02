"""Read-only evidence/protection audit, writes a compact durable smoke manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs/continuous_audit.json'))
    args=p.parse_args()
    protected=['assets','demos','pyproject.toml','CLAUDE.md','SETUP.md','README.md','tests/test_core.py','tools/analyze_demo.py']
    protected += ['excavator_core/'+s+'.py' for s in ('__init__','kinematics','lidar','gridmap','sensors')]
    protected += ['sim_isaac/'+s+'.py' for s in ('_bootstrap','sim_sensors','collect_boulder_demo','probe_excavator','probe_sensors','scene_bringup','view_demo')]
    changed=git('diff','--name-only','50d3abd','--',*protected).decode().splitlines()
    path=ROOT/'excavator_core/interface.py'
    original=git('show','50d3abd:excavator_core/interface.py')
    actual=path.read_bytes()
    # Git and a Windows checkout may have different newline encodings.
    baseline=original.replace(b'\r\n',b'\n')
    current=actual.replace(b'\r\n',b'\n')
    prefix=current.startswith(baseline)
    added=current[len(baseline):].decode('utf-8') if prefix else ''
    import ast
    assignments=[t for t in ast.parse(added).body if isinstance(t,(ast.Assign,ast.AnnAssign))]
    names=[target.id for stmt in assignments for target in (stmt.targets if isinstance(stmt,ast.Assign) else [stmt.target]) if isinstance(target,ast.Name)]
    result=dict(base='50d3abd',protected_changed=changed,interface_original_prefix_identical=prefix,
                interface_added_names=names,interface_new_names_only_cx=bool(names) and all(n.startswith('CX_') for n in names),
                interface_numstat=git('diff','--numstat','50d3abd','--','excavator_core/interface.py').decode().strip(),runs={})
    for folder in ('tracker_smoke','isaac_ppo_lidar_smoke','isaac_ppo_tasks_final','isaac_gui_lidar_smoke','isaac_ppo_lidar_final','isaac_dls_tasks_smoke'):
        directory=ROOT/'runs'/folder
        entry={}
        for name in ('summary.json','smoke_status.json','export_status.json','process_status.json'):
            source=directory/name
            if source.exists(): entry[name]=json.loads(source.read_text(encoding='utf-8-sig'))
        log=directory/'log.npz'
        if log.exists():
            with np.load(log,allow_pickle=False) as data:
                numeric={k:v for k in data.files if np.issubdtype((v:=data[k]).dtype,np.number) and not k.startswith('terrain_')}
                entry['log_audit']=dict(control_ticks=len(data['t']) if 't' in data else 0,
                                        finite_numeric_control=all(np.isfinite(v).all() for v in numeric.values()),
                                        stages=np.unique(data['stage']).tolist() if 'stage' in data else [],
                                        max_abs_action=float(np.max(np.abs(data['a_raw']))) if 'a_raw' in data else None,
                                        max_abs_applied_cmd=float(np.max(np.abs(data['cmd']))) if 'cmd' in data else None)
        if entry: result['runs'][folder]=entry
    policy=ROOT/'runs/tracker_smoke/policy.npz'
    if policy.exists(): result['policy_sha256']=hashlib.sha256(policy.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},indent=2))
    assert not changed and prefix and result['interface_new_names_only_cx']
    assert all(r.get('log_audit',{}).get('finite_numeric_control',True) for r in result['runs'].values())


if __name__=='__main__': main()
