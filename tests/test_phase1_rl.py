"""1차 연구 RL (phase1_rl) — Isaac 없이. torch 가 없는 파이썬에선 건너뛴다.
"""
import ast
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import phase1_rl  # noqa: E402,F401  (numpy OpenMP 를 torch 보다 먼저 — phase1_rl/__init__.py)

torch = pytest.importorskip("torch")

from excavator_core import interface as I  # noqa: E402
from excavator_core import kinematics as K  # noqa: E402
from excavator_core import soil_height as SH  # noqa: E402
from excavator_core.hydraulics import MeasuredValves  # noqa: E402
from phase1_rl.config import E_UNIT, Phase1Cfg, make_cfg  # noqa: E402
from phase1_rl.geometry import RealArm, wrap  # noqa: E402
from phase1_rl.ppo import PPO, HighBuffer, RolloutBuffer  # noqa: E402
from phase1_rl.task import D_DONE, DUMP, Phase1Env  # noqa: E402
from phase1_rl.terrain import fee_force  # noqa: E402
from phase1_rl.valves import ValveBank  # noqa: E402

DEV = "cpu"


def small_cfg(n=4, *sets):
    return make_cfg(overrides=[f"sim.num_envs={n}", f"sim.device={DEV}", "terrain.grid_n=64", "terrain.high_obs_n=32",
                               "terrain.bucket_window=16", "sim.relax_window=24", *sets])


# ── 설정 ──
def test_config_set_update_roundtrip(tmp_path):
    c = make_cfg(overrides=["low_ppo.learning_rate=1e-4", "terrain.n_mounds=[2,2]", "reward_low.mode=fill_time"])
    assert c.low_ppo.learning_rate == 1e-4 and c.terrain.n_mounds == (2, 2) and c.reward_low.mode == "fill_time"
    c.save(tmp_path / "c.json")
    c2 = Phase1Cfg.load(tmp_path / "c.json")
    assert c2.to_dict() == c.to_dict()
    with pytest.raises(KeyError):
        make_cfg(overrides=["low_ppo.no_such_key=1"])
    with pytest.raises(ValueError):
        make_cfg(overrides=["error.w_over=0.5"])          # 명세서: w_o > w_u


def test_rl_package_has_no_isaac_imports():
    """phase1_rl 은 Isaac 없이 돈다 (Isaac Lab 몸체는 sim_isaac/phase1_isaaclab_backend.py 에만)."""
    bad = []
    for py in (ROOT / "phase1_rl").glob("*.py"):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            bad += [f"{py.name}: {m}" for m in mods if m.split(".")[0] in ("isaacsim", "omni", "pxr", "carb", "isaaclab")]
    assert not bad


# ── 기구학·흙 수식이 core 와 같다 ──
def test_fk_matches_core():
    arm = RealArm(DEV)
    rng = np.random.default_rng(0)
    lo, hi = arm.lo.numpy(), arm.hi.numpy()
    q = rng.uniform(lo, hi, (64, 4))
    q[:, 3] = rng.uniform(-math.pi, math.pi, 64)
    tip = arm.tip(torch.tensor(q, dtype=torch.float32)).numpy()
    ref = K.forward(q, K.geom_real())
    assert np.abs(tip - ref).max() < 2e-6


def test_ik_pivot_roundtrip():
    arm = RealArm(DEV)
    r, z, p = torch.tensor([0.40, 0.55]), torch.tensor([0.25, 0.30]), torch.tensor([1.3, 2.9])
    q3 = arm.ik_pivot(r, z, p)
    fr = arm.fk(torch.cat([q3, torch.zeros(2, 1)], -1))
    assert torch.allclose(fr["bucket_pin"][:, 0], r, atol=1e-4) and torch.allclose(fr["bucket_pin"][:, 2], z, atol=1e-4)
    assert torch.allclose(q3.sum(-1), p, atol=1e-5)


def test_fee_force_matches_core():
    for name in ("dry", "default", "moist"):
        sp = SH.SoilParams.from_name(name)
        for d, rho in [(0.02, 60.0), (0.05, 90.0), (0.08, 110.0)]:
            ref, _ = SH.fee_blade_force(d, 0.12, math.radians(rho), sp)
            one = lambda v: torch.tensor([float(v)])  # noqa: E731
            got = fee_force(one(d), 0.12, one(math.radians(rho)), one(sp.density * 9.81), one(sp.cohesion_pa),
                            one(math.radians(sp.friction_deg)), one(math.radians(sp.wall_friction_deg)), n_beta=161)
            assert abs(float(got) - ref) <= 0.02 * ref + 1e-6, (name, d, rho, float(got), ref)


def test_valves_match_core_measured_model():
    """연속 행동 ±1 = 키보드 레버 끝 → core MeasuredValves 와 같은 관절 목표 (흙 없음, 랜덤화 끔)."""
    dt = 0.01
    q0 = np.array([-0.4, 1.4, 0.3, 0.0])
    core = MeasuredValves(q0, dt=dt, swing=True, stall_torque=I.TELEOP_STALL_FRACTION * np.array(
        [I.REAL_JOINT_MAX_TORQUE[n] for n in I.JOINT_NAMES]), lo=[I.REAL_JOINT_LIMITS[n][0] for n in I.JOINT_NAMES],
        hi=[I.REAL_JOINT_LIMITS[n][1] for n in I.JOINT_NAMES], stiffness=I.REAL_DRIVE_STIFFNESS)
    bank = ValveBank(1, dt, DEV, randomize=False)
    bank.reset(torch.tensor([0]), torch.tensor(q0[None], dtype=torch.float32))
    q = q0.copy()
    for k in range(150):
        lever = np.array([1.0, -1.0, 1.0, 0.0]) if k < 100 else np.zeros(4)     # boom, stick, bucket, cab
        tc = core.step(lever, q)
        spec = torch.tensor([[lever[3], lever[0], lever[1], lever[2]]], dtype=torch.float32)
        tb, _ = bank.step(spec, torch.tensor([q], dtype=torch.float32))
        assert np.abs(tb[0].numpy() - tc).max() < 2e-3, (k, tb[0].numpy(), tc)
        q = tc.copy()                                                     # 완벽 추종


# ── 지형 ──
@pytest.fixture(scope="module")
def env():
    return Phase1Env(small_cfg(6))


def test_cut_terrain_randomized_within_reach(env):
    t = env.terrain
    ids = torch.arange(env.N)
    t.generate_cut(ids)
    R = torch.hypot(t.X, t.Y)
    assert (t.h[:, R > env.cfg.terrain.reach_r_m + 0.02] < 1e-6).all()           # 닿지 않는 흙 없음
    assert (t.remaining_m3() > 1e-4).all()                                         # 깎을 흙이 있다
    hi_d = env.cfg.terrain.design_noise_m[1]                                       # 절토 목표면 0 ~ 3 cm, 흙 표면 위로는 안 둠 (12-11)
    assert ((t.design >= 0) & (t.design <= hi_d + 1e-6) & (t.design <= t.h + 1e-7)).all()
    g = I.REAL_SITE_GROUND
    pad = (t.X >= g["pad_x"][0]) & (t.X < g["pad_x"][1]) & (t.Y.abs() < g["pad_half_width"])
    assert (t.h[:, pad] < 1e-6).all()                                              # 굴착기 밑엔 흙 없음
    assert t.blocked.any(-1).any(-1).all()                                         # 덤프 상자 칸
    az = torch.rad2deg(t.box_az.abs())
    assert ((az >= 59.9) & (az <= 180.1)).all()
    assert len(set(np.round(t.soil.v["density"].numpy(), 3))) > 1                  # 흙 재질 랜덤
    moved = t.relax(5)
    assert (moved < 0.02 * t.remaining_m3() + 1e-6).all()                         # 처음부터 거의 안정


def test_trench_test_site(env):
    t = env.terrain
    t.make_trench(torch.tensor([0]))
    tr = I.REAL_TRENCH_SITE
    tgt = (t.X >= tr["target_x"][0]) & (t.X < tr["target_x"][1]) & (t.Y.abs() < tr["target_half_width"])
    assert torch.allclose(t.design[0, tgt], torch.tensor(-tr["target_depth"]))
    assert t.kind[0] == "trench" and float(t.error()[0]) > 0


def test_error_asymmetric_and_units(env):
    t = env.terrain
    t.make_trench(torch.tensor([0, 1]))
    t.design[:2] = 0.0
    t.h[0] = 0.0
    t.h[1] = 0.0
    cell = (5, 5)
    t.h[0][cell] = 0.01
    t.h[1][cell] = -0.01
    E = t.error()
    assert math.isclose(float(E[0]), t.area * 1e-4 / E_UNIT, rel_tol=1e-4)
    assert math.isclose(float(E[1] / E[0]), env.cfg.error.w_over / env.cfg.error.w_under, rel_tol=1e-4)


def test_volume_ledger_conserved_while_digging():
    """깎기·담기·밀기·쏟기·완화·트럭 리셋을 거쳐도 높이맵 + 버킷 + 상자 + 실어 보냄 − 부푼 양 = 처음."""
    e = Phase1Env(small_cfg(4, "low_task.scoop_timeout_s=1000", "low_task.tilt_limit_deg=89",
                            "low_task.slide_limit_m=10", "low_task.clear_height_m=10"))
    e.mode = "hrl"
    t = e.terrain
    for i in range(4):
        e.set_goal(torch.tensor([i]), torch.tensor([0.2]))
    L0 = t.ledger().clone()
    for k in range(160):
        a = torch.zeros(4, 4)
        ph = k % 80
        a[:, 1] = 1.0 if ph < 25 else (-1.0 if ph >= 55 else 0.0)
        a[:, 2] = 1.0 if 25 <= ph < 55 else 0.0
        a[:, 3] = 0.6 if ph >= 25 else 0.0
        a[:, 0] = 0.3
        out = e.step(a)
        assert not out.high_done.any()
    assert float(t.load.max() + t.pushed_m3.max()) > 1e-4                       # 실제로 흙을 건드렸다
    assert (t.ledger() - L0).abs().max() < 1e-6 * max(1.0, float(L0.abs().max()) * 1e3)


# ── 관측 (사용자 12-09) ──
def test_observations_actor_vs_critic(env):
    env.reset_all("low")
    lo, hi = env.low_obs(), env.high_obs()
    assert lo["map"].shape[1:] == (4, 32, 32) and hi["map"].shape[1:] == (2, 32, 32)   # (작은 격자 설정; 12-11 ΔH → 높이·목표면)
    h = env.cfg.low_task.action_history
    assert lo["vec"].shape[1] == 1 + 3 + 4 + 4 * h + 2                              # Δθ_goal·q(붐·암·버킷)·ω·a_{t−1}·IMU (날끝 수직 간격 2 개·절대 선회각은 뺐다, 사용자 12-10)
    assert lo["priv"].shape[1] == 5 + 3 + 1 + 2                                     # 물성 · 3 축 반력 · 적재량 · 밀림 속도
    env.terrain.load[:] = 0.5 * env.terrain.cap_struck                              # 적재량은 critic 에만
    lo2 = env.low_obs()
    assert torch.equal(lo2["vec"], lo["vec"]) and not torch.equal(lo2["priv"], lo["priv"])
    assert hi["vec"].shape[1] == 2
    assert hi["priv"].shape[1] == 5                                                # 상위 Critic = 토양 물성만 (사용자 12-10)
    assert torch.equal(hi["priv"], env.terrain.soil.privileged())


def test_default_mlp_widths():
    """사용자 12-10: 상·하위 모두 Actor MLP 256-256-128, Critic MLP 512-256-128."""
    from phase1_rl.config import Phase1Cfg
    from phase1_rl.networks import ActorCritic
    cfg = Phase1Cfg()
    dims = {"map": (1, 16, 16), "vec": (3,), "priv": (2,)}
    for net in (cfg.low_net, cfg.high_net):
        m = ActorCritic(dims, 2, net)
        widths = lambda b: [l.out_features for l in b.head if isinstance(l, torch.nn.Linear)]   # noqa: E731
        assert widths(m.actor) == [256, 256, 128, 2] and widths(m.critic) == [512, 256, 128, 1]


# ── 배토 (사용자 12-09: 룰 베이스 · 10 cm 간격 · 트럭 중앙 · 트럭 흙 리셋) ──
def test_rule_dump_keeps_clearance_and_resets_truck():
    e = Phase1Env(small_cfg(2))
    e.mode = "hrl"
    t = e.terrain
    e.set_goal(torch.arange(2), torch.zeros(2))
    q = e.machine.q.clone()
    q[:, :3] = e.arm.ik_pivot(torch.full((2,), 0.45), torch.full((2,), 0.12), torch.full((2,), 2.4))
    q[:, 3] = 0.0
    e.machine.reset(torch.arange(2), q)
    e.valves.reset(torch.arange(2), q)
    t.load[:] = 0.8 * t.cap_struck
    e.phase[:] = DUMP
    e.dphase[:] = 0
    e.dtimer[:] = 0
    e.clearance[:] = t.bucket_clearance(e.frames())
    shipped0 = t.shipped_m3.clone()
    lifted = torch.zeros(2, dtype=torch.bool)
    done = torch.zeros(2, dtype=torch.bool)
    for _ in range(400):
        out = e.step(torch.zeros(2, 4))
        c = t.bucket_clearance(e.frames())
        lifted |= c >= e.cfg.dump.clearance_m
        assert (c[lifted & ~done] >= e.cfg.dump.clearance_m - 0.01).all()           # 한 번 10 cm 뜨면 계속
        done |= out.cycle_done
        if done.all():
            break
    assert done.all()
    assert (t.box_m3 == 0).all()                                                     # 덤프 끝 → 트럭 흙 리셋
    assert ((t.shipped_m3 - shipped0) > 0.5 * 0.8 * t.cap_struck).all()             # 대부분 트럭으로


@pytest.mark.parametrize("yaw_deg,tilt_deg,roll,shift", [(0.0, 0.0, False, (0.0, 0.0)), (25.0, 0.0, False, (0.02, -0.015)),
                                                         (10.0, 8.0, False, (0.0, 0.01)), (0.0, 14.0, True, (0.0, 0.0))])
def test_dump_pose_over_truck_center(env, yaw_deg, tilt_deg, roll, shift):
    """배토 자세: 펼친 버킷 입술 가운데 = 트럭 중심 (world), 펴는 동안 버킷 최저점 ≥ 벽 위끝 + 10 cm − 오차.
    자유 차체가 돌고·밀리고·트럭 쪽으로 기울어도 실제 차체 자세로 (검토 지적)."""
    t, m = env.terrain, env.machine
    d = env.cfg.dump
    y = math.radians(yaw_deg)
    Rz = torch.tensor([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    ids = torch.arange(env.N)
    for i in range(env.N):                                       # 트럭 방향 축으로 tilt (트럭 쪽이 내려가게)
        a = float(t.box_az[i]) + y
        ax = (torch.tensor([math.cos(a), math.sin(a), 0.0]) if roll           # 트럭 방향 축 = 옆으로 기울기
              else torch.tensor([-math.sin(a), math.cos(a), 0.0]))            # 트럭 방향에 수직인 축 = 앞뒤 기울기
        th = math.radians(tilt_deg)
        K = torch.tensor([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        Rt = torch.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
        m.base_R[i] = Rt @ Rz
    m.base_p[:, 0], m.base_p[:, 1] = shift
    q3, az, alpha = env._dump_pose(ids)
    q = torch.cat([q3, az[:, None]], -1)
    lows = []
    for f in torch.linspace(0, 1, 9):                            # 실을 때 → 쏟을 때 피치
        qq = q.clone()
        qq[:, 2] = d.carry_pitch_rad + (d.open_pitch_rad - d.carry_pitch_rad) * f + alpha - q[:, 0] - q[:, 1]
        fr = env.arm.fk(qq, m.base_p, m.base_R)
        P = env.arm.bucket_to_world(fr, env.arm.poly)
        side = fr["R_bucket"][:, None, :, 1] * (env.arm.width / 2)              # 양 옆판
        lows.append(torch.cat([P + side, P - side], 1)[..., 2].min(1).values)
    lip = env.arm.bucket_to_world(fr, env.arm.lip.mean(0)[None])[:, 0]
    assert (lip[:, :2] - t.box_c).norm(dim=-1).max() < 0.01
    assert float(torch.stack(lows).min() - t.box_wall_top) > d.clearance_m - 0.01
    assert (q >= env.valves.lo - 1e-6).all() and (q <= env.valves.hi + 1e-6).all()
    env.reset_all("low")


def test_bucket_clearance_sees_peak_under_bucket_middle(env):
    """버킷 폭 가운데 밑 한 칸짜리 봉우리도 간격에 들어간다 (양 옆판만 재면 놓쳤다 — 검토 지적)."""
    t = env.terrain
    t.make_nominal_cut(torch.arange(env.N))
    t.h[:] = t.design                                        # 평평한 땅 — 버킷은 땅 위
    env.machine.q[:, 3] = t.box_az + math.pi                 # 덤프 상자 반대쪽 (상자 위면 '밑 땅' = 벽 위끝)
    fr = env.frames()
    before = t.bucket_clearance(fr)
    assert float(before[0]) > 0.03
    P = env.arm.bucket_to_world(fr, env.arm.poly)
    low = P[torch.arange(env.N), P[..., 2].argmin(1)]                    # 버킷 최저점 (가운데 면)
    i = int(((low[0, 0] - t.x0) / t.res).floor())
    j = int(((low[0, 1] - t.y0) / t.res).floor())
    hx = float(low[0, 2]) - 0.02                                         # 최저점 2 cm 밑까지 솟은 칸
    t.h[0, i, j] = max(float(t.h[0, i, j]), hx)                         # h[env, x 칸, y 칸]
    after = t.bucket_clearance(env.frames())
    assert float(after[0]) < min(float(before[0]), 0.03)
    env.reset_all("low")


def test_buried_bucket_swept_sideways_does_not_fill_like_core(env):
    """12-10: 버킷은 입만 열린 고체 — 거의 옆으로 쓸면 조금만, 입으로 끌면 찬다. core 오프라인 결과와 같은 수준."""
    t, arm = env.terrain, env.arm
    ids = torch.arange(env.N)
    t.make_nominal_cut(ids)
    t.h[:] = 0.0                                             # 평평한 원지반 (밑 0.2 m 까지 흙)
    psi = t.box_az + math.pi                                  # 덤프 상자 반대쪽
    mx, mz = float(arm.mouth_normal[0]), float(arm.mouth_normal[1])
    th = math.atan2(mz, mx)
    Ry = torch.tensor([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    c, s = torch.cos(psi), torch.sin(psi)
    Rz = torch.zeros(env.N, 3, 3)
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
    R = Rz @ Ry
    zmin = float((arm.poly @ torch.tensor([Ry[2, 0], Ry[2, 2]])).min())
    p0 = torch.stack([0.55 * c, 0.55 * s, torch.full_like(c, -0.04 - zmin)], -1)
    fwd_w, side_w = R[:, :, 0] * mx + R[:, :, 2] * mz, Rz[:, :, 1]
    loads = {}
    for name, d in (("side", 0.25 * fwd_w + side_w), ("fwd", fwd_w)):
        t.h[:] = 0.0
        t.reset_bucket(ids)
        d = d / d.norm(dim=-1, keepdim=True)
        dt = 1 / 60
        for k in range(60):
            t.bucket_step({"R_bucket": R, "bucket_pin": p0 + d * 0.3 * dt * k}, d * 0.3, dt)
        loads[name] = t.load.clone()
    cap = t.cap_struck
    assert (loads["side"] < 0.25 * cap).all()
    assert (loads["fwd"] > 2.5 * loads["side"]).all()
    env.reset_all("low")


def test_terrain_bucket_sweep_matches_core_soil():
    """12-10 사용자 "학습 흙을 텔레옵 흙에 맞춰": 같은 버킷 움직임(4 cm 묻고 0.6 s 끌기)에서 담는 양·저항이 core 와 가깝다.
    예전엔 옆판 폭(버킷 링크 x 길이 고정)과 완화 횟수(텔레옵의 1/10) 때문에 옆 저항이 23~38 % 컸다."""
    env1 = Phase1Env(small_cfg(1, "terrain.grid_n=128"))       # 학습과 같은 1.56 cm 격자
    t, arm, sim = env1.terrain, env1.arm, env1.cfg.sim
    th = math.atan2(float(arm.mouth_normal[1]), float(arm.mouth_normal[0]))
    R = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    zmin = float((arm.poly.numpy() @ np.array([R[2, 0], R[2, 2]])).min())
    p0, dt = np.array([0.55, -0.30, -0.04 - zmin]), 1 / 100
    Rt = torch.tensor(R, dtype=torch.float32)[None]
    for d in ((1.0, 0, 0), (0.25, 1.0, 0), (0, 1.0, 0)):
        d = np.array(d) / np.linalg.norm(d)
        soil = SH.BucketSoil(SH.make_site("trench"), SH.SoilParams.from_name("default"))
        t.make_nominal_cut(torch.arange(1))
        t.h[:] = 0.0
        t.loose[:] = 0.0
        t.reset_bucket(torch.arange(1))
        fc, ft = [], []
        for k in range(60):
            p = p0 + d * 0.3 * dt * k
            fc.append(np.linalg.norm(soil.step(R, p, d * 0.3, dt).cut_force))
            soil.relax()
            pt = torch.tensor(p, dtype=torch.float32)[None]
            o = t.bucket_step({"R_bucket": Rt, "bucket_pin": pt}, torch.tensor(d * 0.3, dtype=torch.float32)[None], dt)
            t.relax_local(pt[:, :2], sim.soil_relax_window, sim.soil_relax_iters)     # task.step 과 같은 흙 step 완화
            ft.append(float(o["force"][0].norm()))
        assert np.mean(ft[10:]) == pytest.approx(np.mean(fc[10:]), rel=0.15), d
        assert float(t.load[0]) == pytest.approx(soil.load, abs=0.06e-3), d


def test_relax_fields_fast_matches_reference(env):
    """빠른 완화(이웃 8 방향을 한 번 덧댄 배열의 조각으로)가 예전 구현과 같은 결과 (12-10)."""
    t = env.terrain
    g = torch.Generator().manual_seed(3)
    n = env.N
    h = torch.rand(n, 24, 24, generator=g) * 0.08
    lo = torch.rand(n, 24, 24, generator=g) * 0.02
    fl = torch.full_like(h, -0.2)
    cap = torch.where(torch.rand(n, 24, 24, generator=g) < 0.1, h, torch.full_like(h, float("inf")))
    a = t._relax_fields(h, lo, fl, cap, 3)
    b = t._relax_fields_reference(h, lo, fl, cap, 3)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-7, rtol=1e-6)
    assert float(a[2].sum()) > 0


def test_rmse_never_drops_by_adding_soil(env):
    """완료 RMSE 의 구역·분모는 에피소드 시작에 고정 — 흙을 더 쌓아 RMSE 가 내려가 완수가 되는 일은 없다 (검토 지적)."""
    t = env.terrain
    t.make_nominal_cut(torch.arange(env.N))
    r0 = t.rmse().clone()
    far = (~t.work[0]) & (~t.blocked[0]) & (t.X.hypot(t.Y) < 0.8)
    t.h[0][far] += 0.006
    assert float(t.rmse()[0]) >= float(r0[0]) - 1e-9                           # 고정 구역 RMSE 는 안 줄고
    assert float(t.outside_m3()[0]) > env.cfg.high_task.done_outside_m3        # 구역 밖 흙이 완수를 막는다
    # 구역 안 오차가 모두 9 mm 면 RMSE = 9 mm (구역 밖 0) — 분자·분모가 같은 구역 (재검토 지적: 13.8 mm 가 됐었다)
    t.h[0] = t.design[0] + 0.009 * t.work[0].float()
    assert abs(float(t.rmse()[0]) - 0.009) < 1e-6
    env.reset_all("low")


def test_validation_set_independent_of_parallel_envs(tmp_path):
    """고정 검증 세트(지형·물성·트럭·시작 선회각)는 병렬 env 수와 무관 (검토 지적)."""
    from phase1_rl.trainer import Trainer
    sets = []
    for n in (2, 3):
        cfg = small_cfg(n)
        cfg.terrain.validation_size = 5
        tr = Trainer(cfg, tmp_path / f"n{n}")
        sets.append(tr._validation_set())
        tr.log_f.close()
    a, b = sets
    assert torch.equal(a["h"], b["h"]) and torch.equal(a["az"], b["az"]) and torch.equal(a["cab"], b["cab"])
    assert all(torch.equal(a["soil"][k], b["soil"][k]) for k in a["soil"])


def test_rmse_counts_soil_moved_out_of_initial_work_area(env):
    """[SPEC 4.1 완료] 더미를 처음 작업 구역 밖 빈 땅으로 옮겨 놓으면 완수가 아니다 (구역 밖 흙 — 검토 지적)."""
    t = env.terrain
    t.make_nominal_cut(torch.arange(env.N))
    t.h[0] = t.design[0].clone()
    far = (~t.work[0]) & (~t.blocked[0]) & (t.X.hypot(t.Y) < 0.8) & (t.Y < -0.3)
    t.h[0][far] += 0.05
    assert float(t.remaining_m3()[0]) > 0
    assert float(t.outside_m3()[0]) > env.cfg.high_task.done_outside_m3        # 완수 아님 (구역 밖 흙)
    env.reset_all("low")


def test_nonfinite_state_is_failure_and_reported(env):
    """차체 속도만 NaN 이어도 실패이고, 자동 리셋 전 info['nonfinite'] 로 남는다 (검증이 무효로 빼는 근거 — 검토 지적)."""
    env.reset_all("low")
    env.machine.base_v[0, 0] = float("nan")                  # 물리 step 이 덮어쓰지 않게 종료 판정만 직접
    a = torch.zeros(env.N, 4)
    out = env._post_step(a, env.phase == 0, a)
    assert bool(out.info["fail"][0]) and bool(out.info["nonfinite"][0]) and not bool(out.low_exit[0])
    assert not bool(out.info["nonfinite"][1:].any())
    env.reset_all("low")


def test_critic_force_cleared_on_reset(env):
    t = env.terrain
    env.step(torch.zeros(env.N, 4))
    t.last["force"][:] = 50.0
    env.reset_envs(torch.tensor([0]))
    assert float(env.low_obs()["priv"][0, 5:8].abs().max()) == 0.0
    env.reset_all("low")


# ── PPO ──
def test_rollout_gae_matches_manual():
    from phase1_rl.config import PPOCfg
    c = PPOCfg(gamma=0.9, gae_lambda=0.8)
    b = RolloutBuffer(3, c)
    obs = {"map": torch.zeros(1, 1, 2, 2), "vec": torch.zeros(1, 1), "priv": torch.zeros(1, 1)}
    r, v, d = [1.0, 0.0, 2.0], [0.5, 0.2, 0.1], [0, 1, 0]
    for k in range(3):
        b.add(obs, torch.zeros(1, 1), torch.zeros(1), torch.tensor([v[k]]), torch.tensor([r[k]]), torch.tensor([d[k]]))
    out = b.batch(torch.tensor([0.3]))
    d2 = 2.0 + 0.9 * 0.3 - 0.1
    d1 = 0.0 - 0.2
    d0 = 1.0 + 0.9 * 0.2 - 0.5
    a = [d0 + 0.9 * 0.8 * d1, d1, d2]
    assert torch.allclose(out["advantages"], torch.tensor(a), atol=1e-6)


def test_high_buffer_async_chains():
    from phase1_rl.config import PPOCfg
    c = PPOCfg(gamma=0.5, gae_lambda=1.0, transitions_per_update=3)
    hb = HighBuffer(2, c)
    o = lambda: {"map": torch.zeros(1, 1, 2, 2), "vec": torch.zeros(1, 1), "priv": torch.zeros(1, 1)}  # noqa: E731
    z = torch.zeros(1)
    hb.begin(torch.tensor([0]), o(), torch.zeros(1, 1), z, torch.tensor([1.0]))
    hb.finish(torch.tensor([0]), torch.tensor([2.0]), torch.tensor([False]), torch.tensor([False]), torch.tensor([4.0]))
    hb.begin(torch.tensor([1]), o(), torch.zeros(1, 1), z, torch.tensor([0.0]))
    hb.begin(torch.tensor([0]), o(), torch.zeros(1, 1), z, torch.tensor([4.0]))
    hb.finish(torch.tensor([0]), torch.tensor([1.0]), torch.tensor([True]), torch.tensor([True]), torch.tensor([9.0]))
    assert not hb.ready()
    hb.finish(torch.tensor([1]), torch.tensor([3.0]), torch.tensor([False]), torch.tensor([True]), torch.tensor([2.0]))
    assert hb.ready()
    out = hb.pop_batch()
    # env 0: δ1 = 1 − 4 = −3 (종료), δ0 = 2 + 0.5·4 − 1 = 3 → A0 = 3 + 0.5·(−3) = 1.5 ; env 1: time-out bootstrap 3 + 0.5·2 − 0 = 4
    assert torch.allclose(out["advantages"], torch.tensor([1.5, -3.0, 4.0]))


def test_ppo_update_runs_and_learns_bandit():
    from phase1_rl.config import NetCfg, PPOCfg
    from phase1_rl.networks import ActorCritic
    torch.manual_seed(0)
    dims = {"map": (1, 8, 8), "vec": (2,), "priv": (1,)}
    m = ActorCritic(dims, 1, NetCfg(cnn_channels=(4,), cnn_kernels=(3,), cnn_strides=(2,), map_feat_dim=8,
                                    actor_hidden=(16,), critic_hidden=(16,)))
    algo = PPO(m, PPOCfg(num_epochs=4, num_minibatches=2, learning_rate=3e-3, lr_schedule="fixed"))
    obs = {"map": torch.zeros(256, 1, 8, 8), "vec": torch.zeros(256, 2), "priv": torch.zeros(256, 1)}
    for _ in range(30):                                     # 보상 = −(a − 0.5)²
        a, logp, v = m.act(obs)
        r = -(a[:, 0] - 0.5) ** 2
        adv = r - v
        algo.update(dict(obs=obs, actions=a, logp=logp, values=v, advantages=adv, returns=r))
    assert abs(float(m.dist(obs).mean[0, 0].detach()) - 0.5) < 0.15


def test_adaptive_lr_rises_when_kl_small():
    """적응 학습률: KL 이 작으면 올라간다 (KL 추정이 음수가 돼 내리기만 하던 결함 — 늘 1e-5 바닥에 붙었다)."""
    from phase1_rl.config import NetCfg, PPOCfg
    from phase1_rl.networks import ActorCritic
    torch.manual_seed(0)
    dims = {"map": (1, 8, 8), "vec": (2,), "priv": (1,)}
    model = ActorCritic(dims, 1, NetCfg(cnn_channels=(4,), cnn_kernels=(3,), cnn_strides=(2,), map_feat_dim=8,
                                        actor_hidden=(16,), critic_hidden=(16,)))
    c = PPOCfg(learning_rate=1e-4, num_epochs=2, num_minibatches=2, desired_kl=0.01, lr_schedule="adaptive")
    algo = PPO(model, c)
    B = 64
    obs = {"map": torch.randn(B, 1, 8, 8), "vec": torch.randn(B, 2), "priv": torch.randn(B, 1)}
    with torch.no_grad():
        act, logp, v = model.act(obs)
    out = algo.update(dict(obs=obs, actions=act, logp=logp, values=v, advantages=torch.randn(B) * 1e-3,
                           returns=v.clone()))
    assert out["kl"] >= 0.0
    assert out["lr"] > 1e-4


def test_adaptive_lr_capped():
    """사용자 12-10: 적응 학습률 상한 lr_max (기본 1e-3). pilot 에선 1e-2 근처까지 올랐다가 KL 110 으로 정책이 망가졌다."""
    from phase1_rl.config import NetCfg, PPOCfg
    from phase1_rl.networks import ActorCritic
    assert PPOCfg().lr_max == 1e-3 and Phase1Cfg().low_ppo.lr_max == 1e-3 and Phase1Cfg().high_ppo.lr_max == 1e-3
    torch.manual_seed(0)
    dims = {"map": (1, 8, 8), "vec": (2,), "priv": (1,)}
    model = ActorCritic(dims, 1, NetCfg(cnn_channels=(4,), cnn_kernels=(3,), cnn_strides=(2,), map_feat_dim=8,
                                        actor_hidden=(16,), critic_hidden=(16,)))
    algo = PPO(model, PPOCfg(learning_rate=5e-4, num_epochs=10, num_minibatches=4, desired_kl=0.01, lr_schedule="adaptive"))
    B = 64
    obs = {"map": torch.randn(B, 1, 8, 8), "vec": torch.randn(B, 2), "priv": torch.randn(B, 1)}
    with torch.no_grad():
        act, logp, v = model.act(obs)
    out = algo.update(dict(obs=obs, actions=act, logp=logp, values=v, advantages=torch.randn(B) * 1e-3,
                           returns=v.clone()))
    assert out["lr"] == pytest.approx(1e-3)           # 40 번 × 1.5 배여도 상한에서 멈춘다


def test_actor_mean_squashed_by_tanh():
    """사용자 12-10: 행동 평균 = tanh(MLP 출력). pilot 에선 평균이 40~140 으로 튀어 행동이 늘 +1 로 잘렸다."""
    from phase1_rl.config import NetCfg
    from phase1_rl.networks import ActorCritic
    dims = {"map": (1, 8, 8), "vec": (2,), "priv": (1,)}
    net = dict(cnn_channels=(4,), cnn_kernels=(3,), cnn_strides=(2,), map_feat_dim=8, actor_hidden=(16,), critic_hidden=(16,))
    obs = {"map": torch.randn(5, 1, 8, 8), "vec": torch.randn(5, 2), "priv": torch.randn(5, 1)}
    assert Phase1Cfg().low_net.squash_mean and Phase1Cfg().high_net.squash_mean
    for squash in (True, False):
        m = ActorCritic(dims, 3, NetCfg(squash_mean=squash, **net))
        with torch.no_grad():
            m.actor.head[-1].bias.fill_(100.0)         # 출력층이 튄 상태
            mu = m.dist(obs).mean
        assert (bool((mu.abs() <= 1).all()) and bool((mu > 0.99).all())) if squash else bool((mu > 50).all())   # float32 tanh(100) = 1


def test_old_checkpoint_cfg_keeps_unsquashed_actor():
    """squash_mean 이 생기기 전 체크포인트는 tanh 없이 학습됐으니 불러올 때 끈다. 새 체크포인트는 저장된 값 그대로."""
    old = Phase1Cfg().to_dict()
    for sec in ("low_net", "high_net"):
        del old[sec]["squash_mean"]
    c = Phase1Cfg.from_checkpoint(old)
    assert not c.low_net.squash_mean and not c.high_net.squash_mean
    assert Phase1Cfg.from_checkpoint(Phase1Cfg().to_dict()).low_net.squash_mean


def test_replay_saved_inside_stage_checkpoint(tmp_path):
    """Terrain Replay 는 단계 체크포인트 안에 — 옆 파일이 없어 다른 실행·다른 저장과 짝이 어긋날 수 없다.
    예전 형식(옆 파일 + id)은 읽기만 하고, id 가 다르면 재개를 멈춘다 (검토 지적)."""
    from phase1_rl.trainer import Trainer
    tr = Trainer(small_cfg(2), tmp_path / "a")
    tr.replay.add(tr.env.terrain.snapshot(torch.arange(2)))
    tr.save("step2")
    tr.save("low_best")
    tr.close()
    assert sorted(f.name for f in (tmp_path / "a").glob("*.pt")) == ["low_best.pt", "step2.pt"]
    c = Trainer(small_cfg(2), tmp_path / "c")
    c.load(tmp_path / "a" / "step2.pt")
    assert len(c.replay) == 2
    # 예전 형식 (format 3): 옆 파일 + id
    ck = torch.load(tmp_path / "a" / "step2.pt", weights_only=False)
    r = ck.pop("replay")
    torch.save({**r, "replay_id": "x" * 32}, tmp_path / "a" / "step2_replay_old.pt")
    ck.update(replay_file="step2_replay_old.pt", replay_id="y" * 32, format=3)
    torch.save(ck, tmp_path / "a" / "old.pt")
    with pytest.raises(SystemExit):
        c.load(tmp_path / "a" / "old.pt")
    ck["replay_id"] = "x" * 32
    torch.save(ck, tmp_path / "a" / "old.pt")
    c.replay.items = []
    c.load(tmp_path / "a" / "old.pt")
    assert len(c.replay) == 2
    c.close()


def test_resume_low_only_checkpoint_with_old_high_critic(tmp_path):
    """사용자 12-10: 상위 Critic 정답 11 → 5 개. 상위를 학습한 적 없는 체크포인트(step1)는 상위 망만 새로 만들고 하위는 그대로;
    상위를 학습한 체크포인트는 학습 재개를 멈춘다."""
    from phase1_rl.networks import ActorCritic
    from phase1_rl.trainer import Trainer
    tr = Trainer(small_cfg(2), tmp_path / "a")
    dims = tr.env.obs_dims()["high"]
    old_high = ActorCritic({**dims, "priv": (11,)}, 1, tr.cfg.high_net)       # 예전 형식 (정답 11 개)
    tr.save("step1")
    ck = torch.load(tmp_path / "a" / "step1.pt", weights_only=False)
    ck["high"] = old_high.state_dict()
    ck["iters"] = {"low": 300, "high": 0}
    torch.save(ck, tmp_path / "a" / "step1.pt")
    low_w = {k: v.clone() for k, v in tr.low.state_dict().items()}
    tr.close()
    c = Trainer(small_cfg(2), tmp_path / "c")
    c.load(tmp_path / "a" / "step1.pt")
    assert all(torch.equal(c.low.state_dict()[k].cpu(), v.cpu()) for k, v in low_w.items())
    assert c.iters["low"] == 300 and c.high.critic.head[0].in_features == c.cfg.high_net.map_feat_dim + 2 + 5
    ck["iters"] = {"low": 300, "high": 6}
    torch.save(ck, tmp_path / "a" / "trained_high.pt")
    with pytest.raises(SystemExit):
        c.load(tmp_path / "a" / "trained_high.pt")
    c.close()


def test_low_validation_measures_goal_following(tmp_path):
    """12-11 사용자: Step 1 검증 지시가 흙 무게중심 방향뿐이라 지시 추종을 못 쟀다. 남는 슬롯에 같은 지형·시작 자세 + 흙 있는
    방위의 고정 무작위 지시 사본을 돌려 기울기를 재고, 점수·성공률은 무게중심 몫만 (예전 검증과 같은 값). 전환은 기울기도 넘어야."""
    from phase1_rl.trainer import Trainer
    tr = Trainer(small_cfg(10, "terrain.validation_size=2"), tmp_path / "a")
    val = tr._validation_set()
    assert val["u"].shape == (2, 4)
    tr._val_copy = torch.tensor([0, 1, 2, 3, 4])
    tr._val_grel = torch.zeros(10)
    saved, g = tr._with_validation("low", 0, 2)
    env = tr.env
    goals1 = env.goal.clone()
    th, L = env.soil_sectors(torch.arange(10))
    for c in range(5):
        for j in range(2):
            s_ = c * 2 + j
            assert torch.equal(env.terrain.h[s_], env.terrain.h[j])
            assert abs(float(env.goal[s_] - env.goal[j] - tr._val_grel[s_])) < 1e-6       # grel = 지시 − 무게중심 방향
            if c >= 1:                                                                    # 무작위 지시 = 흙 있는 방위
                k = int(torch.argmin((th - env.goal[s_]).abs()))
                assert float(L[s_, k]) >= tr.cfg.low_task.goal_soil_min_l
    assert float(tr._val_grel[2:].abs().max()) > math.radians(5)                          # 무게중심과 다른 지시가 있다
    tr._restore(saved, g)
    saved, g = tr._with_validation("low", 0, 2)                                           # 다시 해도 같은 지시 (고정)
    assert torch.equal(env.goal, goals1)
    tr._restore(saved, g)
    tr._val_copy = None
    v = tr.validate_low()
    assert v["follow_n"] == 2 * 4 and {"follow_slope", "follow_err_deg", "follow_success", "follow_fill"} <= set(v)
    tr.close()
    base = Trainer(small_cfg(10, "terrain.validation_size=2", "protocol.val_follow_goals=0"), tmp_path / "b")
    base.low.load_state_dict(tr.low.state_dict())
    vb = base.validate_low()
    base.close()
    for k in ("success", "fill", "score", "dE", "goal_err_deg"):
        assert vb[k] == v[k] or abs(vb[k] - v[k]) < 1e-5, k                       # 무게중심 몫은 사본이 있어도 같다
    assert vb["follow_n"] == 0 and vb["follow_slope"] is None
    # 기울기 = 진입 방위를 지시에 회귀한 값
    grel = torch.tensor([0.0, 0.3, -0.3, 0.6, -0.6])
    f = dict(grel=grel, erel=0.5 * grel + 0.01, aerr=(0.5 * grel).abs(), exit=torch.ones(5), fill=torch.full((5,), 0.7),
             valid=torch.ones(5, dtype=torch.bool), off=grel != 0)
    st = Trainer._follow_stats(f)
    assert abs(st["follow_slope"] - 0.5) < 1e-9 and st["follow_success"] == 1.0 and st["follow_n"] == 4
    # 전환 기준엔 기울기를 안 쓴다 (12-11 사용자 "보기만") — 성공률·수치 실패만
    t2 = Trainer(small_cfg(2), tmp_path / "c")
    ok = {"invalid": 0, "success": 1.0, "follow_slope": 0.1}
    assert t2._low_passed(ok) and t2._low_passed({**ok, "follow_slope": None})
    assert not t2._low_passed({**ok, "success": 0.8}) and not t2._low_passed({**ok, "invalid": 1})
    t2.close()


def test_step_in_inference_mode_then_set_goal_outside():
    """12-11: view_phase1 은 env.step 을 inference_mode 안에서 부르고 set_goal 은 밖에서 — 상태 텐서를 step 안에서 새로 만들어
    끼우면 inference 텐서가 되어 다음 스쿱 set_goal 의 제자리 대입이 RuntimeError (보기 창이 첫 사이클 뒤 닫혔다)."""
    e = Phase1Env(small_cfg(2))
    e.reset_all("hrl")
    for _ in range(3):
        need = torch.nonzero(e.need_high).flatten()
        if len(need):
            e.set_goal(need, torch.zeros(len(need)))
        with torch.inference_mode():
            e.step(torch.zeros(e.N, 4))
    e.set_goal(torch.arange(e.N), torch.zeros(e.N))             # (리셋은 step 안 — 보기 창도 밖에서 리셋하지 않는다)


def test_cut_soil_keeps_clear_of_machine():
    """12-11 사용자: 절토 더미가 굴착기에 너무 가까웠다 (81 % 지형에서 흙이 선회축 0.30 m 안, 궤도 옆 0.18 m 까지).
    흙은 선회축 terrain.soil_clear_r_m 밖부터 (박층·기존 원뿔 포함)."""
    e = Phase1Env(small_cfg(16, "terrain.thin_layer_prob=0.5", "terrain.nominal_prob=0.3"))
    e.reset_all("low")
    t = e.terrain
    R = torch.hypot(t.X, t.Y)[None].expand_as(t.h)
    soil = torch.relu(t.h - t.design) * ~t.blocked
    assert float(soil[R < t.cfg.soil_clear_r_m].max()) < 1e-6
    assert bool((soil.flatten(1).max(1).values > 0.01).all())                    # 더미는 남아 있다


def test_cut_soil_starts_beyond_undiggable_front():
    """12-13 사용자: 가까운 더미를 파면 흙이 굴착기 바로 앞(못 파는 곳)에 떨어져 오차가 남았다 → 흙은 선회축 0.50 m 밖부터.
    기존 절토장 원뿔(꼭대기 x 0.50)은 흙 띠 가운데로 옮겨 다 깎이지 않는다."""
    assert Phase1Cfg().terrain.soil_clear_r_m >= 0.50
    e = Phase1Env(small_cfg(8, "terrain.nominal_prob=1.0", "terrain.thin_layer_prob=0.0"))
    e.reset_all("low")
    t = e.terrain
    R = torch.hypot(t.X, t.Y)[None].expand_as(t.h)
    soil = torch.relu(t.h - t.design) * ~t.blocked
    assert float(soil[R < 0.50].max()) < 1e-6
    assert float(soil.flatten(1).max(1).values.min()) > 0.06                   # 원뿔 꼭대기가 남는다 (흙 띠 상한 ≈ 0.10 m − 목표면 굴곡)


def test_work_start_follows_soil_edge_and_preserves_truck_pose():
    """트럭 방향과 예전 35 cm 지형의 자세·난수 순서는 그대로, 작업 방향만 흙 경계 밖에서 시작한다."""
    e = Phase1Env(small_cfg(32))
    t, ids = e.terrain, torch.arange(e.N)
    truck = ids % 2 == 0
    cab = torch.where(truck, wrap(t.box_az - t.yaw0), torch.zeros(e.N))
    rng = e.gen.get_state()
    t.cfg.soil_clear_r_m = 0.35
    old = e.ready_pose(ids, cab)
    after = e.gen.get_state()
    e.gen.set_state(rng)
    t.cfg.soil_clear_r_m = 0.50
    q = e.ready_pose(ids, cab)
    assert torch.equal(e.gen.get_state(), after)
    assert torch.equal(q[truck], old[truck]) and torch.equal(q[:, 3], cab)
    fr = e.arm.fk(q)
    r = fr["bucket_pin"][~truck, :2].norm(dim=1)
    assert bool(((r >= 0.50 - 1e-5) & (r <= 0.60 + 1e-5)).all())
    assert float(t.bucket_clearance(fr)[~truck].min()) >= 0.005 - 1e-5
    for edge, expected in ((0.35, 0.40), (0.45, 0.50), (0.50, 0.55)):
        t.cfg.soil_clear_r_m = edge
        fixed = e.arm.fk(e.ready_pose(ids, cab, jitter=False))
        pin = fixed["bucket_pin"][:, :2].norm(dim=1)
        assert torch.allclose(pin, torch.where(truck, 0.40, expected), atol=1e-5)
    e.close()


def test_work_start_checks_bucket_width_in_reset_world_frame():
    """검증에서 지정한 선회각과 리셋할 지형의 yaw를 사용한다. 버킷 한쪽 아래만 높은 경우도 피한다."""
    e = Phase1Env(small_cfg(4, "low_task.start_near_dump_prob=1", "terrain.grid_n=192", "terrain.extent_m=1.92"))
    t = e.terrain
    t.h.zero_()
    t.yaw0[:] = torch.tensor([0., 0., math.pi / 2, -math.pi / 2])
    t.place_box(torch.arange(e.N), torch.full((e.N,), -math.pi / 2))
    t.h[2, (t.X - 0.05).square() + (t.Y - 0.595).square() < 0.015 ** 2] = 0.12
    e.start_cab_source = lambda ids: torch.zeros(len(ids))
    e.valves.randomize = False
    untouched = e.machine.q[1].clone()
    e.reset_envs(torch.tensor([2, 0, 3]), new_terrain=False)
    assert torch.equal(e.machine.q[1], untouched)
    fr = e.frames()
    assert torch.allclose(fr["bucket_pin"][0], torch.tensor([0.55, 0., 0.25]), atol=1e-5)
    assert torch.allclose(fr["bucket_pin"][3], torch.tensor([0., -0.40, 0.25]), atol=1e-5)
    assert float(fr["bucket_pin"][2, 2]) > 0.25
    assert float(t.bucket_clearance(fr)[2]) == pytest.approx(0.005, abs=1e-5)
    e.close()


def test_empty_bucket_exit_skips_dump_and_continues_in_place():
    """12-11 사용자: 흙을 못 담고 정상 이탈해도 트럭까지 배토하러 갔다. 채움 < dump.min_fill 이면 hrl 은 배토 없이 그 자리에서
    사이클을 끝내 상위가 바로 다음 지시를 내고, low 모드는 지형·자세를 그대로 두고 새 지시로 다음 스쿱."""
    from phase1_rl.task import DUMP, LOW
    for min_fill in (0.1, 0.0):
        e = Phase1Env(small_cfg(2, f"dump.min_fill={min_fill}"))
        e.valves.randomize = False
        e.reset_all("hrl")
        e.set_goal(torch.arange(2), torch.zeros(2))
        e.entered[:] = True                                   # 흙에 들어갔다 나온 셈 (든 시작 자세 = 흙 위 3 cm 넘음, 버킷 빔)
        out = e.step(torch.zeros(2, 4))
        assert bool(out.low_exit.all()) and float(out.info["fill"].max()) < 0.1
        if min_fill > 0:
            assert bool(out.info["dump_skipped"].all()) and bool(out.cycle_done.all())
            assert bool((e.phase == LOW).all()) and bool(e.need_high.all())
        else:
            assert not bool(out.info["dump_skipped"].any()) and not bool(out.cycle_done.any())
            assert bool((e.phase == DUMP).all())
        e.close()
    for cont in (True, False):
        e = Phase1Env(small_cfg(2, f"low_task.empty_exit_continue={str(cont).lower()}"))
        e.valves.randomize = False
        e.reset_all("low")
        h0, q0 = e.terrain.h.clone(), e.machine.q.clone()
        e.entered[:] = True
        out = e.step(torch.zeros(2, 4))
        assert bool(out.low_exit.all()) and bool(out.low_done.all())
        same = torch.equal(e.terrain.h, h0)
        assert same == cont and not bool(e.entered.any()) and bool((e.scoop_steps == 0).all())
        if cont:
            assert float((e.machine.q - q0).abs().max()) < 0.05             # 자세 그대로 (한 step 움직임만)
        e.close()


def test_height_and_design_maps_replace_delta_h_and_old_checkpoints_convert():
    """12-11 사용자: 맵 관측의 ΔH 한 장을 흙 높이·목표면 높이 두 장으로 (하위 4 × 32², 상위 2 × 64²). 두 장의 차 = 예전 ΔH
    (상위 트럭 자리는 0), 예전 체크포인트의 첫 conv·Adam 상태를 옮기면 actor 평균·critic 값이 그대로."""
    from phase1_rl.networks import ActorCritic, split_height_adam, split_height_channels
    e = Phase1Env(small_cfg(3))
    e.reset_all("low")
    t, k = e.terrain, e.cfg.high_net.map_scale_m
    lo, hi = e.low_obs(), e.high_obs()
    assert lo["map"].shape[1] == 4 and hi["map"].shape[1] == 2
    f = t.cfg.grid_n // e.cfg.terrain.high_obs_n
    dH = (t.h - t.design).masked_fill(t.blocked, 0.0)                       # 예전 상위 관측 (차체 = 원점·yaw 0 → 원본 격자)
    old_hi = torch.nn.functional.avg_pool2d(dH.unsqueeze(1), f) / k
    assert torch.allclose(hi["map"][:, :1] - hi["map"][:, 1:], old_hi, atol=1e-5)
    olds = {"low": torch.stack([lo["map"][:, 0], lo["map"][:, 1] - lo["map"][:, 2], lo["map"][:, 3]], 1),
            "high": hi["map"][:, :1] - hi["map"][:, 1:]}
    torch.manual_seed(0)
    for name, obs, act, ncfg in (("low", lo, 4, e.cfg.low_net), ("high", hi, 1, e.cfg.high_net)):
        nd = {kk: tuple(v.shape[1:]) for kk, v in obs.items()}
        old_obs = dict(obs, map=olds[name])
        old_m = ActorCritic(dict(nd, map=tuple(olds[name].shape[1:])), act, ncfg)
        new_m = ActorCritic(nd, act, ncfg)
        opt = torch.optim.Adam(old_m.parameters(), lr=1e-3)
        (old_m.value(old_obs).sum() + old_m.dist(old_obs).mean.sum()).backward()
        opt.step()
        sd, ch = split_height_channels(old_m.state_dict(), new_m.actor.enc.conv[0].in_channels)
        assert len(ch) == 2
        new_m.load_state_dict(sd)
        with torch.no_grad():
            assert torch.allclose(new_m.dist(obs).mean, old_m.dist(old_obs).mean, atol=1e-5)
            assert torch.allclose(new_m.value(obs), old_m.value(old_obs), atol=1e-4)
        new_opt = torch.optim.Adam(new_m.parameters(), lr=1e-3)
        new_opt.load_state_dict(split_height_adam(opt.state_dict(), new_m, ch))
        (new_m.value(obs).sum()).backward()
        new_opt.step()                                                           # 모양이 맞아 갱신된다
        assert split_height_channels(new_m.state_dict(), new_m.actor.enc.conv[0].in_channels)[1] == {}   # 새 형식은 그대로


def test_cut_design_surface_smooth_random_below_soil():
    """12-11 사용자: 절토 목표면을 0 ~ 3 cm 매끄러운 무작위 면으로 (늘 z 0 이면 목표면 맵 채널이 상수; 칸마다 따로 뽑으면 버킷으로
    못 맞추는 1.6 cm 요철). 흙 표면 위로는 안 둔다 — 맨땅은 0 그대로 (아니면 맨땅 전체가 과굴착·구역 밖 흙)."""
    e = Phase1Env(small_cfg(8))
    e.reset_all("low")
    t = e.terrain
    ok = ~t.blocked
    d, h = t.design[ok], t.h[ok]
    assert float(d.min()) >= 0.0 and float(d.max()) <= 0.03 + 1e-6 and bool((d <= h + 1e-7).all())
    assert bool((d[h <= 1e-9] == 0).all())
    f = t.smooth_design(64)                                                      # 흙 표면으로 자르기 전 면
    assert float(f.min()) >= -1e-7 and float(f.max()) <= 0.03 + 1e-6
    span = f.amax((1, 2)) - f.amin((1, 2))
    assert float(span.min()) < 0.005 and float(span.max()) > 0.02              # 거의 평평한 것 ~ 3 cm 굴곡
    step = t.cfg.extent_m / t.n
    slope = (f[:, 1:] - f[:, :-1]).abs().amax((1, 2)) / step
    assert float(slope.max()) < 0.5                                              # 매끄럽다 (칸마다 따로면 ≈ 2)
    e2 = Phase1Env(small_cfg(4, "terrain.design_noise_m=[0,0]"))
    e2.reset_all("low")
    assert bool((e2.terrain.design[~e2.terrain.blocked] == 0).all())         # 끄면 예전 z 0


def test_guidance_bridge_shows_phase1_terrain_on_core_monitor():
    """12-11 사용자: 학습 정책 보기(view_phase1)에 teleop_real 과 같은 작업 모니터. 날끝 = 학습 FK, 목표면 = 학습 지형의 목표면
    (절토 z 0 이 아님), 덤프 상자 = 학습 지형의 상자 자리, 그림이 그려진다."""
    import numpy as np
    from phase1_rl.guidance_bridge import Phase1Guidance
    e = Phase1Env(small_cfg(2))
    e.reset_all("hrl")
    t = e.terrain
    g = Phase1Guidance(e, 1)
    r = g.read()
    assert np.abs(r.tip - e.frames()["tip"][1].numpy()).max() < 1e-6
    assert np.array_equal(g.guide.design, t.design[1].double().numpy())
    assert float(np.abs(g.guide.design).max()) > 0                         # 매끄러운 무작위 목표면이 그대로
    box = g.site.box
    assert np.allclose(box.center, t.box_c[1].numpy(), atol=1e-6)
    assert np.isclose(box.yaw, float(t.box_az[1]), atol=1e-6)
    blocked = t.blocked[1].numpy()
    X, Y = t.X.numpy()[blocked], t.Y.numpy()[blocked]                      # 학습 지형의 상자 칸 = core 상자 바깥 테두리 안
    u, v = box.to_local(X, Y)
    (ua, ub), (va, vb) = box.outer
    assert ((u >= ua - 1e-6) & (u <= ub + 1e-6) & (v >= va - 1e-6) & (v <= vb + 1e-6)).all()
    imgs = g.guide.render(r)
    assert imgs["top"].shape[-1] == 4 and imgs["plan"].shape[-1] == 4
    t.h[1] += 0.01                                                            # sync 가 흙을 다시 읽는다
    g.sync()
    assert np.allclose(g.field.h, t.h[1].double().numpy())


def test_training_goals_avoid_empty_ground():
    """12-11 사용자: 학습 지시의 ≈ 10 % 가 흙 없는 빈 땅이었다 (따르면 팔 흙이 없고 안 따르면 지시 묶음으로 보상 0).
    goal_soil_only 면 지시 ±10° 부채꼴에 흙이 있는 방위만; 고르게 뽑는 몫도 흙 있는 방위 안에서 퍼진다."""
    e = Phase1Env(small_cfg(16, "low_task.goal_uniform_prob=1.0"))
    e.reset_all("low")
    ids = torch.arange(e.N)
    th, L = e.soil_sectors(ids)
    has = (L >= e.cfg.low_task.goal_soil_min_l).any(1)
    gs = torch.stack([e.sample_goal(ids) for _ in range(20)], 1)                 # [N, 20]
    k = torch.round((gs - th[0]) / (th[1] - th[0])).long().clamp(0, len(th) - 1)
    Lg = L.gather(1, k)
    assert bool((Lg[has] >= e.cfg.low_task.goal_soil_min_l).all())
    assert float(gs[has].std(1).median()) > math.radians(8)                       # 한 방위로 몰리지 않는다
    e.cfg.low_task.goal_soil_only = False
    g_old = torch.stack([e.sample_goal(ids) for _ in range(20)], 1)
    k = torch.round((g_old - th[0]) / (th[1] - th[0])).long().clamp(0, len(th) - 1)
    assert float((L.gather(1, k) < e.cfg.low_task.goal_soil_min_l).float().mean()) > 0.05   # 예전엔 빈 땅이 섞였다


def test_resume_with_changed_reward_clears_plateau_history(tmp_path):
    """12-11 lab5: 지시 묶음을 켜고 재개했더니 예전 보상의 검증 최고점과 비교해 하위가 아직 오르는데 '정체'로 Step 2 에 넘어갔다.
    보상 설정이 바뀌면 그 쪽 검증 기록을 비우고, 같으면 그대로 이어 쓴다."""
    from phase1_rl.trainer import Trainer
    tr = Trainer(small_cfg(2, "reward_low.goal_gate=false"), tmp_path / "a")
    tr.history = {"low": [0.3, 1.5, 2.2, 2.25], "high": [0.1]}
    tr.save("low_200")
    tr.close()
    same = Trainer(small_cfg(2, "reward_low.goal_gate=false"), tmp_path / "b")
    same.load(tmp_path / "a" / "low_200.pt")
    assert same.history["low"] == [0.3, 1.5, 2.2, 2.25] and same.history["high"] == [0.1]
    same.close()
    changed = Trainer(small_cfg(2, "reward_low.goal_gate=true"), tmp_path / "c")
    changed.load(tmp_path / "a" / "low_200.pt")
    assert changed.history["low"] == [] and changed.history["high"] == [0.1]
    changed.history["low"] += [1.79, 1.84, 2.13]                               # 묶음 뒤 검증 3 번 — 아직 정체 아님
    assert not changed._plateau("low")
    changed.close()


def test_interrupted_saves_keep_checkpoints_and_never_touch_other_files(tmp_path, monkeypatch):
    """저장이 교체 전·직후에 끊겨도 체크포인트는 재개되고, 임시 파일만 치우며, 폴더의 다른 .pt 는 읽지도 않는다;
    같은 폴더에 두 번째 Trainer 는 거부 (검토 지적)."""
    import os

    from phase1_rl import trainer as trmod
    d = tmp_path / "a"
    tr = trmod.Trainer(small_cfg(2), d)
    tr.replay.add(tr.env.terrain.snapshot(torch.arange(2)))
    tr.save("step2")
    (d / "other_project.pt").write_bytes(b"not a checkpoint")
    loaded = []
    real_load, real_replace = torch.load, os.replace
    monkeypatch.setattr(trmod.torch, "load", lambda f, *a, **k: (loaded.append(str(f)), real_load(f, *a, **k))[1])

    def fail(*a, **k):
        raise OSError("디스크 가득 (주입)")
    monkeypatch.setattr(trmod.os, "replace", fail)
    for _ in range(3):
        with pytest.raises(OSError):
            tr.save("step2")
    assert not list(d.glob(".*.tmp"))

    def replace_then_interrupt(a, b):
        real_replace(a, b)
        raise KeyboardInterrupt
    monkeypatch.setattr(trmod.os, "replace", replace_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        tr.save("final")
    monkeypatch.setattr(trmod.os, "replace", real_replace)
    with pytest.raises(SystemExit):
        trmod.Trainer(small_cfg(2), d)
    tr.close()
    (d / ".step2.deadbeef0000.pt.tmp").write_bytes(b"x")                    # 강제 종료 잔여물
    t2 = trmod.Trainer(small_cfg(2), d)
    assert not (d / ".step2.deadbeef0000.pt.tmp").exists() and (d / "other_project.pt").exists()
    for tag in ("step2", "final"):
        t2.replay.items = []
        t2.load(d / f"{tag}.pt")
        assert len(t2.replay) == 2
    assert not [f for f in loaded if f.endswith("other_project.pt")]
    t2.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA 필요")
def test_gpu_resume_mixes_old_and_new_replay_terrains(tmp_path):
    """GPU 에서 format 4 체크포인트를 재개한 뒤 새 지형을 더해 예전·새 지형을 한 배치로 뽑아 복원한다 —
    Replay 는 CPU 에 있어야 장치가 안 어긋난다 (검토 지적: torch.cat 장치 불일치로 Step 3 중단)."""
    from phase1_rl.trainer import Trainer
    cfg = small_cfg(2)
    cfg.sim.device = "cuda:0"
    tr = Trainer(cfg, tmp_path / "a")
    tr.replay.add(tr.env.terrain.snapshot(torch.arange(2, device=tr.dev)))
    tr.save("step2")
    tr.close()
    c = Trainer(cfg, tmp_path / "c")
    pre = torch.load(tmp_path / "a" / "step2.pt", map_location="cuda:0", weights_only=False)   # 호출자가 GPU 로 미리 읽은 dict
    c.load(tmp_path / "a" / "step2.pt", ck=pre)
    c.replay.add(c.env.terrain.snapshot(torch.arange(2, device=c.dev)))
    assert len(c.replay) == 4
    assert all(t.device.type == "cpu" for it in c.replay.items for t in it.values() if torch.is_tensor(t))
    class Pick:                                          # 예전 지형 0 과 새 지형 2 를 같은 배치로
        def integers(self, lo, hi, m):
            return np.array([0, 2])
    c.replay.rng = Pick()
    snap = c.replay.sample(2)
    c.env.terrain.restore(torch.arange(2, device=c.dev), snap)
    c.close()


def test_isaaclab_cab_joint_gets_finite_multi_turn_limits(tmp_path):
    """12-10: 실기 URDF 의 선회 관절은 continuous 라 PhysX 가 ±360° 에서 되감고 목표 [−2π, 2π] 만 받아, 누적 밸브 목표와
    어긋나 상부가 한 바퀴 넘게 돌았다 → 학습 백엔드는 복사본만 revolute ±CAB_TURNS 바퀴로 (원본은 그대로)."""
    import shutil
    import xml.etree.ElementTree as ET
    sys.path.insert(0, str(ROOT / "sim_isaac"))
    from phase1_isaaclab_backend import URDF, limit_cab_joint
    before = URDF.read_bytes()
    dst = tmp_path / URDF.name
    shutil.copy(URDF, dst)
    limit_cab_joint(dst)
    assert URDF.read_bytes() == before                                   # 공용 원본은 안 바뀐다
    joints = {j.get("name"): j for j in ET.parse(dst).getroot().iter("joint")}
    orig = {j.get("name"): j for j in ET.parse(URDF).getroot().iter("joint")}
    cab = joints["cab_joint"]
    assert orig["cab_joint"].get("type") == "continuous" and cab.get("type") == "revolute"
    lim = cab.find("limit")
    assert float(lim.get("upper")) == pytest.approx(2 * math.pi * I.CAB_TURNS, abs=1e-5)
    assert float(lim.get("lower")) == pytest.approx(-2 * math.pi * I.CAB_TURNS, abs=1e-5)
    assert float(lim.get("upper")) > 2 * math.pi                         # 2π 보다 넓어야 PhysX 가 감지 않는다
    assert lim.get("effort") == orig["cab_joint"].find("limit").get("effort")
    for name in ("boom_joint", "stick_joint", "bucket_joint"):          # 다른 관절은 그대로
        assert joints[name].get("type") == orig[name].get("type")
        assert joints[name].find("limit").attrib == orig[name].find("limit").attrib


# ── 지시 추종 (사용자 12-10: 절대 선회각 빼기 · 목표 섞기 · 진입 벌점) ──
def test_low_actor_sees_no_absolute_swing_angle():
    """반사실 시험(12-10)에서 하위가 θ_goal 을 무시했다(기울기 0.04) — 더미가 늘 정면이라 절대 선회각만으로 흙을 찾았다.
    이제 방향은 Δθ_goal 로만: 선회각과 목표를 같이 돌리면 actor 관측이 같아야 한다 (지형 크롭은 상부 기준)."""
    e = Phase1Env(small_cfg(2))
    e.valves.randomize = False
    e.reset_all("low")
    v0 = e.low_obs()["vec"].clone()
    e.goal += 0.7
    e.machine.q[:, 3] += 0.7
    e.q_prev[:, 3] += 0.7
    v1 = e.low_obs()["vec"]
    assert torch.allclose(v0, v1, atol=1e-5)
    old = Phase1Cfg.from_checkpoint(Phase1Cfg().to_dict() | {"low_task": {}, "reward_low": {}})
    assert old.low_task.obs_abs_swing and old.low_task.goal_uniform_prob == 0 and old.reward_low.w_entry == 0
    e2 = Phase1Env(small_cfg(2, "low_task.obs_abs_swing=true"))
    assert e2.low_obs()["vec"].shape[1] == v0.shape[1] + 1                       # 예전 체크포인트 관측 (보기·평가용)


def test_goal_mixture_covers_directions_away_from_soil():
    gm = math.radians(Phase1Cfg().low_task.goal_max_deg)
    e = Phase1Env(small_cfg(6, "low_task.goal_uniform_prob=1.0"))
    ids = torch.arange(e.N, device=e.device)
    g = torch.cat([e.sample_goal(ids) for _ in range(60)]).cpu()
    assert float(g.min()) < -0.75 * gm and float(g.max()) > 0.75 * gm
    assert abs(float(g.abs().mean()) - gm / 2) < 0.15 * gm                     # 고른 분포 |θ| 평균 = gm/2
    e0 = Phase1Env(small_cfg(6, "low_task.goal_uniform_prob=0.0", "low_task.goal_sigma_deg=0.0"))
    t = e0.terrain
    w = torch.relu(t.h - t.design) * ~t.blocked
    g0 = e0.sample_goal(ids)                                                    # 흙이 있는 칸 방위 그대로
    k_ok = []
    for i in range(e0.N):
        ang = e0.az_in_base(t.X[None], t.Y[None], torch.tensor([i], device=e0.device))[0]
        hit = (wrap(ang - g0[i]).abs() < math.radians(3)) & (w[i] > 0)
        k_ok.append(bool(hit.any()))
    assert all(k_ok)


def test_entry_heading_penalty_once_at_soil_entry():
    """같은 행동(규칙 하위)으로 w_entry 만 다른 두 env: 보상 차이는 흙에 처음 들어간 step 에만, 크기 = w (|Δθ| − tol)²/scale²."""
    from phase1_rl.baselines import RuleLow
    sets = ("low_task.goal_uniform_prob=0.0", "reward_low.entry_tol_deg=0.0", "reward_low.entry_scale_deg=90.0",
            "low_task.goal_soil_only=false", "terrain.soil_clear_r_m=0.0", "terrain.mound_r_m=[0.30,0.75]")   # 12-11 전 지형·지시 분포 (규칙 하위가 어긋나게 진입하는 궤적)
    outs = []
    for w in (0.5, 0.0):
        e = Phase1Env(small_cfg(4, *sets, f"reward_low.w_entry={w}"))
        e.valves.randomize = False
        e.reset_all("low")
        rl = RuleLow(e)
        rs, en, er = [], [], []
        for _ in range(200):
            out = e.step(rl())
            rs.append(out.low_reward.clone()); en.append(out.info["entry_now"].clone()); er.append(out.info["entry_err"].clone())
        outs.append((torch.stack(rs), torch.stack(en), torch.stack(er)))
    (ra, ena, era), (rb, enb, _) = outs
    assert torch.equal(ena, enb) and bool(ena.any())                           # 같은 궤적, 진입이 있었다
    pen = 0.5 * ((era / math.radians(90.0)) ** 2).clamp(max=Phase1Cfg().reward_low.entry_cap)   # 상한 = w_entry × entry_cap
    d = ra - rb
    assert float(pen[ena].max()) > 1e-3                                       # 어긋난 진입이 있었다
    assert torch.allclose(d[ena], -pen[ena], atol=1e-4)
    assert float(d[~ena].abs().max()) < 1e-5


def test_entry_penalty_capped_and_ramped_in(tmp_path):
    """12-10 lab3: 상한 없는 진입 벌점에 학습 초기 아무 데나 박은 진입이 −6 ~ −10 을 받아 "흙에 안 들어가기" 로 굳었다
    → 벌점 상한 + 커리큘럼(warmup 동안 0, ramp 동안 0 → 1). 검증은 늘 다 켠 벌점, 다 켜지기 전엔 Step 1 → 2 전환 안 함."""
    from phase1_rl.trainer import Trainer, entry_weight
    rw = Phase1Cfg().reward_low
    assert rw.entry_cap == 1.0
    w0, wr = rw.entry_warmup_iters, rw.entry_ramp_iters
    assert entry_weight(0, rw) == 0.0 and entry_weight(w0 - 1, rw) == 0.0
    assert entry_weight(w0 + wr // 2, rw) == pytest.approx(0.5) and entry_weight(w0 + wr, rw) == 1.0
    assert entry_weight(10 ** 6, rw) == 1.0
    # 120° 어긋난 진입도 벌점은 w_entry × cap 까지만
    e = Phase1Env(small_cfg(2))
    over = (math.radians(120) - math.radians(rw.entry_tol_deg)) / math.radians(rw.entry_scale_deg)
    assert min(over ** 2, rw.entry_cap) * rw.w_entry == rw.w_entry
    # 학습: 반복마다 배율을 env 에 걸고, 검증은 1 로 잰 뒤 되돌린다. 전환은 다 켜진 뒤에만.
    cfg = small_cfg(2, "low_ppo.rollout_steps=4", "protocol.validate_every=1", "terrain.validation_size=2",
                    "reward_low.entry_warmup_iters=2", "reward_low.entry_ramp_iters=2",
                    "reward_low.pitch_over_warmup_iters=0", "reward_low.pitch_over_ramp_iters=0",   # (피치 커리큘럼은 따로)
                    "protocol.low_success_rate=0.0", "protocol.plateau_window=1", "protocol.plateau_rel=1e9",
                    "protocol.low_follow_slope=0", "protocol.val_follow_goals=0")   # (지시 추종 시험은 따로 — 여기선 느려지기만)
    tr = Trainer(cfg, tmp_path / "r")
    seen = []
    orig = tr.validate_low

    def spy():
        seen.append(("val_before", tr.env.entry_weight))
        r = orig()
        seen.append(("val_after", tr.env.entry_weight))
        return r
    tr.validate_low = spy
    import phase1_rl.task as T
    real_post = T.Phase1Env._post_step
    weights_in_val = []

    def post(self, *a, **k):
        if seen and seen[-1][0] == "val_before":
            weights_in_val.append(self.entry_weight)
        return real_post(self, *a, **k)
    T.Phase1Env._post_step = post
    try:
        r = tr.train_low(10, phase="step1")
    finally:
        T.Phase1Env._post_step = real_post
    tr.close()
    assert weights_in_val and all(w == 1.0 for w in weights_in_val)          # 검증 중엔 늘 1
    assert [w for k, w in seen if k == "val_before"][:2] == [0.0, 0.0]        # 학습 배율은 그대로 되돌아온다
    assert all(b == a for (_, b), (_, a) in zip(seen[0::2], seen[1::2]))
    assert r["passed"] and r["iters"] >= 4                                     # 다 켜진(반복 4) 뒤에야 전환


def test_timeout_penalty_ends_hovering_and_std_floor():
    """12-10: 공중에서 15 s 버티기(스쿱당 ≈ −0.3, 시간 초과는 bootstrap)가 함정이라 4 번 중 3 번 굳었다 →
    시간 초과 벌점 r_timeout(시간 초과 = 종료, bootstrap 안 함, r_fail 보다 작게) + 행동 표준편차 하한. 예전 체크포인트는 예전대로."""
    from phase1_rl.networks import ActorCritic
    rw = Phase1Cfg().reward_low
    assert 0 < rw.r_timeout < rw.r_fail
    outs = []
    for rt in (1.0, 0.0):
        e = Phase1Env(small_cfg(2, "low_task.scoop_timeout_s=0.5", f"reward_low.r_timeout={rt}"))
        e.valves.randomize = False
        e.reset_all("low")
        a = torch.tensor([[0.0, -1.0, -1.0, 1.0]], device=e.device).expand(e.N, 4)   # 굳은 정책: 들고 접고 말고 버티기
        rs, to, bt = [], [], []
        for _ in range(12):
            out = e.step(a)
            rs.append(out.low_reward.clone()); to.append(out.info["timeout"].clone()); bt.append(out.low_timeout.clone())
        outs.append((torch.stack(rs), torch.stack(to), torch.stack(bt)))
    (ra, ta, ba), (rb, tb, bb) = outs
    assert torch.equal(ta, tb) and bool(ta.any())
    assert torch.allclose((ra - rb)[ta], torch.full_like(ra[ta], -1.0), atol=1e-5)
    assert float((ra - rb)[~ta].abs().max()) < 1e-6
    assert not bool(ba.any()) and torch.equal(bb, tb)                        # 벌점이 있으면 bootstrap 안 함
    # 표준편차 하한
    e = Phase1Env(small_cfg(2))
    obs = e.low_obs()
    ac = ActorCritic(e.obs_dims()["low"], 4, Phase1Cfg().low_net).to(e.device)
    with torch.no_grad():
        ac.log_std.fill_(-4.0)
    assert torch.allclose(ac.dist(obs).scale, torch.full((2, 4), math.exp(-1.5), device=e.device))
    old = Phase1Cfg.from_checkpoint(Phase1Cfg().to_dict() | {"reward_low": {}, "low_net": {}, "high_net": {}})
    assert old.reward_low.r_timeout == 0.0 and old.low_net.log_std_min == -5.0 and old.high_net.log_std_min == -5.0


def test_goal_gate_ties_dig_reward_to_instruction():
    """12-11: lab4 200 반복 반사실 기울기 0.06 — 진입 벌점(상한 1)보다 파는 보상(≈ 2)이 커서 지시를 무시하고 흙으로 갔다.
    → 파는 보상(+ΔE·채움)에 진입 순간 |Δθ_goal| 의 gate(tol 안 1 → zero_deg 에서 0)를 곱한다. 지형을 망친 몫(−ΔE)은 그대로."""
    from phase1_rl.baselines import RuleLow
    sets = ("low_task.goal_uniform_prob=0.0", "reward_low.entry_tol_deg=0.0", "reward_low.goal_gate_zero_deg=3.0",
            "reward_low.w_entry=0.0", "low_task.goal_soil_only=false", "terrain.soil_clear_r_m=0.0", "terrain.mound_r_m=[0.30,0.75]")   # 12-11 전 지형·지시 분포
    runs = []
    for on in ("true", "false"):
        e = Phase1Env(small_cfg(4, *sets, f"reward_low.goal_gate={on}"))
        e.valves.randomize = False
        e.reset_all("low")
        rl = RuleLow(e)
        rs, gs, dEs, ex, fl = [], [], [], [], []
        for _ in range(200):
            E0 = e.E_prev.clone()
            out = e.step(rl())
            rs.append(out.low_reward.clone()); gs.append(out.info["gate"].clone())
            dEs.append(E0 - out.info["E"]); ex.append(out.low_exit.float()); fl.append(out.info["fill"].clone())
        runs.append([torch.stack(x) for x in (rs, gs, dEs, ex, fl)])
    (ra, ga, dEa, exa, fla), (rb, gb, _, exb, _) = runs
    assert torch.equal(exa, exb) and bool(exa.any())                         # 같은 궤적, 정상 이탈이 있었다
    assert bool((gb == 1).all()) and bool((ga < 0.999).any()) and bool((ga > 0.001).any())
    rw = Phase1Cfg().reward_low
    lost = (1 - ga) * (rw.w_g * torch.relu(dEa) + exa * rw.w_f * fla)
    live = (ra.abs() < rw.reward_clip - 1e-3) & (rb.abs() < rw.reward_clip - 1e-3) & (ra != -rw.r_fail)
    assert torch.allclose((rb - ra)[live], lost[live], atol=1e-4)
    assert float(lost.max()) > 1e-3
    # 예전 체크포인트(필드 없음) = 묶음 없음
    assert not Phase1Cfg.from_checkpoint(Phase1Cfg().to_dict() | {"reward_low": {}}).reward_low.goal_gate


def test_validation_adds_mid_dig_terrains(tmp_path):
    """protocol.val_mid_cases (12-13 사용자 — 검증이 첫 스쿱 지형뿐): 이어 파던 지형을 남은 흙 구간별로 모아 하위 검증에 고정해 더한다.
    상위 검증 세트는 그대로, 체크포인트로 이어 가면 같은 사례."""
    from phase1_rl.trainer import Trainer
    cfg = small_cfg(4, "low_task.continue_terrain=1", "protocol.val_mid_cases=3", "terrain.validation_size=2",
                    "protocol.val_follow_goals=1", "low_task.scoop_timeout_s=1.0", "protocol.val_mid_after=0")
    tr = Trainer(cfg, tmp_path / "a")
    env, t = tr.env, tr.env.terrain
    env.reset_all("low")
    ids = torch.arange(3, device=env.device)
    for i, k in zip(ids.tolist(), (0.4, 0.75, 0.93)):               # 남은 흙 E/E0 ≈ 0.16 · 0.56 · 0.86 → 세 구간에 하나씩
        t.h[i] = t.design[i] + (t.h[i] - t.design[i]) * k
    env.E = t.error()
    env.continue_terrain(ids)
    tr.history["low"] = [1.0]
    tr._freeze_mid()
    assert tr._val_mid["h"].shape[0] == 3 and tr.history["low"] == []
    assert tr._validation_set()["h"].shape[0] == 2                       # 상위 검증 = 첫 스쿱 지형 그대로
    r = tr.validate_low()
    assert r["n"] == 5 and r["n_mid"] == 3 and "score_mid" in r and "success_first" in r
    tr.save("x")
    tr2 = Trainer(cfg, tmp_path / "b")
    tr2.load(tmp_path / "a" / "x.pt")
    assert torch.equal(tr2._val_mid["h"], tr._val_mid["h"]) and torch.equal(tr2._val_mid["cab"], tr._val_mid["cab"])


def test_mid_dig_validation_waits_for_trained_policy(tmp_path):
    """12-13 사용자: 처음부터 학습하면 첫 50 반복의 정책은 거의 못 판다 → 이어 파던 지형은 val_mid_after − validate_every 부터 모으고,
    val_mid_after 뒤 구간마다 몫이 찬 첫 검증에 고정 (못 채우면 val_mid_wait 뒤 있는 만큼)."""
    from phase1_rl.trainer import Trainer
    cfg = small_cfg(4, "low_task.continue_terrain=1", "protocol.val_mid_cases=3", "terrain.validation_size=2",
                    "protocol.val_mid_after=300", "protocol.validate_every=50", "protocol.val_mid_wait=200")
    tr = Trainer(cfg, tmp_path / "a")
    env, t = tr.env, tr.env.terrain
    env.reset_all("low")
    ids = torch.arange(3, device=env.device)

    def dig(ks):
        for i, k in zip(ids.tolist(), ks):
            t.h[i] = t.design[i] + (t.h[i] - t.design[i]) * k
        env.E = t.error()
        env.continue_terrain(ids[:len(ks)])

    tr.iters["low"] = 100
    dig((0.4, 0.75, 0.93))
    assert tr._mid_pool is None                                         # 아직 안 모은다
    tr.iters["low"] = 260
    env.reset_all("low")                                                # 위에서 바꾼 지형을 새로
    dig((0.4, 0.75))                                                    # 두 구간만
    tr._freeze_mid()
    assert tr._val_mid is None                                          # 300 전엔 고정 안 함
    tr.iters["low"] = 300
    tr._freeze_mid()
    assert tr._val_mid is None                                          # 셋째 구간이 비어 기다린다
    tr.iters["low"] = 500
    tr._freeze_mid()
    assert tr._val_mid["h"].shape[0] == 2                               # 기다림 끝 — 있는 만큼


def test_pitch_over_soft_limit_penalized():
    """12-13 사용자: 차체 피치 2° 까지는 예전 벌점(w_p) 그대로, 넘는 부분에 −w_pitch_over·(|피치| − 2°)² 를 더한다.
    같은 궤적(붐으로 눌러 앞을 든다)에서 보상 차 = 그 항 (실패 step 은 −r_fail 로 같다). 예전 체크포인트는 0 으로 읽는다."""
    import math
    rs = []
    for w in (0.0, 10.0):
        torch.manual_seed(0)
        e = Phase1Env(small_cfg(2, "sim.device=cpu", f"reward_low.w_pitch_over={w}", "low_task.tilt_limit_deg=40"))
        e.valves.randomize = False
        e.reset_all("low")
        r, pit = [], []
        for _ in range(60):
            o = e.step(torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 2))
            r.append(o.low_reward.clone()); pit.append(o.info["pitch"].clone())
        rs.append((torch.stack(r), torch.stack(pit)))
    (r0, p0), (r1, p1) = rs
    assert torch.allclose(p0, p1)
    extra = -10.0 * torch.relu(p0.abs() - math.radians(2.0)) ** 2
    ok = r0 > -1.99                                                      # 실패 step 제외
    assert float(extra[ok].abs().max()) > 1e-4                           # 2° 를 넘는 step 이 있다
    assert torch.allclose((r1 - r0)[ok], extra[ok], atol=1e-5)
    assert Phase1Cfg.from_checkpoint({"reward_low": {"w_p": 0.5}}).reward_low.w_pitch_over == 0.0


def test_pitch_over_penalty_ramped_in():
    """12-14 사용자: 2° 넘는 피치 벌점은 처음부터 세면 학습이 안 된다 → 하위 반복 200 까지 0, 300 까지 0 → 1 선형.
    배율 0 이면 그 항이 없고, 0.5 면 절반이다."""
    import math
    from phase1_rl.trainer import pitch_over_weight
    rw = Phase1Cfg().reward_low
    assert (rw.pitch_over_warmup_iters, rw.pitch_over_ramp_iters) == (200, 100)
    assert pitch_over_weight(0, rw) == 0.0 and pitch_over_weight(199, rw) == 0.0
    assert pitch_over_weight(250, rw) == pytest.approx(0.5) and pitch_over_weight(300, rw) == 1.0
    assert pitch_over_weight(10 ** 6, rw) == 1.0
    rs = []
    for k in (0.0, 0.5, 1.0):
        torch.manual_seed(0)
        e = Phase1Env(small_cfg(2, "sim.device=cpu", "reward_low.w_pitch_over=10", "low_task.tilt_limit_deg=40"))
        e.pitch_over_weight = k
        e.valves.randomize = False
        e.reset_all("low")
        r, pit = [], []
        for _ in range(60):
            o = e.step(torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 2))
            r.append(o.low_reward.clone()); pit.append(o.info["pitch"].clone())
        rs.append((torch.stack(r), torch.stack(pit)))
    (r0, p0), (rh, _), (r1, _) = rs
    extra = -10.0 * torch.relu(p0.abs() - math.radians(2.0)) ** 2
    ok = r0 > -1.99
    assert float(extra[ok].abs().max()) > 1e-4
    assert torch.allclose((rh - r0)[ok], 0.5 * extra[ok], atol=1e-5)
    assert torch.allclose((r1 - r0)[ok], extra[ok], atol=1e-5)


def test_low_mode_terrain_continuation_rules():
    """low 모드 스쿱 끝 분류 (12-13 사용자): 빈 버킷 정상 이탈도 이 지형의 스쿱 수·연속 무진전·완수 판정을 거친다 (예전엔 안 거쳐
    흙 없는 지형에 머물렀다). 흙을 담은 이탈은 continue_terrain 확률로 이어 파기. 최대 스쿱 40."""
    cfg = small_cfg(5, "low_task.continue_terrain=1")
    assert cfg.high_task.max_scoops == 40
    env = Phase1Env(cfg)
    env.reset_all("low")
    N, dev = env.N, env.device
    done = torch.ones(N, dtype=torch.bool, device=dev)
    out = {"low_exit": torch.ones(N, dtype=torch.bool, device=dev)}
    fill = torch.tensor([0.0, 0.0, 0.0, 0.8, 0.8], device=dev)          # 0·1·2 빈 버킷, 3·4 흙 담음
    rmse = torch.tensor([0.05, 0.005, 0.05, 0.05, 0.05], device=dev)   # 1 = 완수
    info = {"fill": fill, "rmse": rmse, "outside_m3": torch.zeros(N, device=dev)}
    env.cycle_E0 = torch.full((N,), 10.0, device=dev)
    env.E = torch.tensor([5.0, 5.0, 10.0, 5.0, 5.0], device=dev)        # 2 = 진전 없음
    env.stall = torch.tensor([0, 0, 2, 0, 0], device=dev)               # 2 → 3 번째 무진전 = 끝
    env.scoop_idx = torch.tensor([0, 0, 0, 39, 0], device=dev)          # 3 → 40 번째 = 끝
    fail = torch.zeros(N, dtype=torch.bool, device=dev)
    keep, cont = env._continue_masks(done, out, info, fail)
    assert keep.tolist() == [True, False, False, False, False]
    assert cont.tolist() == [False, False, False, False, True]
    assert env.scoop_idx.tolist() == [1, 1, 1, 40, 1] and env.stall.tolist() == [0, 0, 3, 0, 0]
