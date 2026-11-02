"""Reuse protected teleop helpers, without its parser/app/main side effects (D4)."""
import importlib.util
from pathlib import Path
import sys


def load_scene_helpers(simulation_app):
    import isaacsim
    original_argv, original_app = sys.argv, isaacsim.SimulationApp
    path = Path(__file__).with_name('collect_boulder_demo.py')
    try:
        sys.argv = [str(path)]
        isaacsim.SimulationApp = lambda *args, **kwargs: simulation_app
        spec = importlib.util.spec_from_file_location('_cx_existing_boulder_helpers',path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.simulation_app is simulation_app
        return mod
    finally:
        sys.argv, isaacsim.SimulationApp = original_argv, original_app
