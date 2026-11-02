"""Deterministic Eq.1 terrain scoring and temporal hysteresis (numpy only)."""
from dataclasses import dataclass, replace
from collections import deque
import numpy as np
from . import interface as I, gridmap as G, lidar as LD


@dataclass
class TerrainFrame:
    height: np.ndarray
    count: np.ndarray
    conf: np.ndarray
    spec: G.GridSpec


@dataclass
class Candidate:
    xyz: np.ndarray
    cell: tuple
    score: float
    comp: int
    feats: dict


class TerrainMap:
    def __init__(self, spec, conf_window=I.CX_SEL_CONF_WINDOW):
        self.spec, self.window = spec, conf_window
        self.reset()

    @staticmethod
    def for_machine(geom):
        return TerrainMap(LD.lidar_grid_spec(geom))

    def reset(self):
        shape = (self.spec.n,self.spec.n)
        self.height = np.full(shape,np.nan)
        self.count = np.zeros(shape,int)
        self.seen = np.zeros((self.window,*shape),bool)
        self.index = 0

    def add_scan(self, scan, q, geom, base_yaw=0.):
        pts, stats = LD.filter_scan(scan,q,geom,base_yaw)
        stats.update(self.add_points(pts))
        return pts, stats

    def add_points(self, pts_world):
        pts = np.asarray(pts_world,float).reshape(-1,3)
        pts = pts[np.isfinite(pts).all(1)]
        ij = self.spec.world_to_cell(pts[:,:2])
        valid = ((ij>=0)&(ij<self.spec.n)).all(1)
        ij, pts = ij[valid], pts[valid]
        height = np.full_like(self.height,-np.inf)
        count = np.zeros_like(self.count)
        if len(pts):
            np.maximum.at(height,(ij[:,0],ij[:,1]),pts[:,2])
            np.add.at(count,(ij[:,0],ij[:,1]),1)
        observed = count>0
        self.height[observed] = height[observed]
        self.count[observed] = count[observed]
        self.seen[self.index%self.window] = observed
        self.index += 1
        return dict(points=int(len(pts)), observed_cells=int(observed.sum()))

    def frame(self):
        return TerrainFrame(self.height.copy(),self.count.copy(),self.seen.mean(0),self.spec)


def _morph(mask, dilate):
    p = np.pad(mask,1,constant_values=False)
    patches = [p[i:i+mask.shape[0],j:j+mask.shape[1]] for i in range(3) for j in range(3)]
    return np.logical_or.reduce(patches) if dilate else np.logical_and.reduce(patches)


def _components(mask):
    seen = np.zeros_like(mask)
    for start in map(tuple,np.argwhere(mask)):
        if seen[start]:
            continue
        seen[start] = True
        queue, cells = deque([start]), []
        while queue:
            i,j = queue.popleft(); cells.append((i,j))
            for ni,nj in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
                if 0<=ni<mask.shape[0] and 0<=nj<mask.shape[1] and mask[ni,nj] and not seen[ni,nj]:
                    seen[ni,nj] = True; queue.append((ni,nj))
        yield cells


def _valid(frame, geom, ground_z, drop_xy, drop_r):
    xy = frame.spec.cell_centers()
    radius = np.linalg.norm(xy-LD.cab_origin(geom)[:2],axis=2)
    mask = (np.isfinite(frame.height)&(frame.height-ground_z>=I.CX_SEL_MIN_SOIL_M)&
            (frame.conf>=I.CX_SEL_MIN_CONF)&(frame.count>=I.CX_SEL_MIN_POINTS)&
            (radius>=I.CX_WORK_R_M[0])&(radius<=I.CX_WORK_R_M[1]))
    if drop_xy is not None:
        mask &= np.linalg.norm(xy-drop_xy,axis=2)>drop_r+I.CX_SEL_DROP_MARGIN_M
    return mask


def candidates(frame, geom, ground_z=0., drop_xy=None, drop_r=1.5, stats=None):
    raw = _valid(frame,geom,ground_z,drop_xy,drop_r)
    opened = _morph(_morph(raw,False),True)
    mask = _morph(_morph(opened,True),False)
    counts = dict(raw=int(raw.sum()), morphology=int(mask.sum()), small=0, relative=0,
                  neighborhood=0, slope=0, score=0)
    xy = frame.spec.cell_centers()
    result = []
    for comp_id,cells in enumerate(_components(mask)):
        if len(cells)<I.CX_SEL_MIN_CELLS:
            counts['small'] += len(cells); continue
        cmask = np.zeros_like(mask)
        ii,jj = np.array(cells).T; cmask[ii,jj] = True
        # Chebyshev distance to the component boundary, via repeated erosion.
        clearance = np.zeros_like(frame.height)
        eroded = cmask.copy()
        while eroded.any():
            eroded = _morph(eroded,False)
            clearance += eroded*frame.spec.res_m
        peak = np.nanmax(frame.height[ii,jj]-ground_z)
        for i,j in cells:
            rh = (frame.height[i,j]-ground_z)/peak
            if not I.CX_SEL_RELH[0]<=rh<=I.CX_SEL_RELH[1]:
                counts['relative'] += 1; continue
            patch = frame.height[i-1:i+2,j-1:j+2]
            conf = frame.conf[i-1:i+2,j-1:j+2]
            if patch.shape!=(3,3) or not np.isfinite(patch).all() or np.any(conf<I.CX_SEL_MIN_CONF):
                counts['neighborhood'] += 1; continue
            local = xy[i-1:i+2,j-1:j+2].reshape(-1,2)-xy[i,j]
            mat = np.c_[local,np.ones(9)]
            fit = np.linalg.lstsq(mat,patch.ravel(),rcond=None)[0]
            slope = np.degrees(np.arctan(np.linalg.norm(fit[:2])))
            if not I.CX_SEL_SLOPE_DEG[0]<=slope<=I.CX_SEL_SLOPE_DEG[1]:
                counts['slope'] += 1; continue
            rough = np.sqrt(np.mean((mat@fit-patch.ravel())**2))
            h = np.clip(np.mean(patch-ground_z)/I.CX_SEL_H_REF_M,0,1)
            c = np.clip(np.mean(conf),0,1)
            e = np.clip(clearance[i,j]/I.CX_SEL_E_REF_M,0,1)
            rel = np.clip(1-abs(rh-.475)/.325,0,1)
            r = np.clip(rough/I.CX_SEL_R_REF_M,0,1)
            score = float(np.clip(np.dot(I.CX_SEL_W,[h,c,e,rel,-r]),0,1))
            if score<I.CX_SEL_MIN_SCORE:
                counts['score'] += 1; continue
            result.append(Candidate(np.r_[xy[i,j],fit[2]],(int(i),int(j)),score,comp_id,
                                    dict(height=h,confidence=c,clearance=e,relh=rh,roughness=rough,slope=slope)))
    if stats is not None:
        stats.update(counts,accepted=len(result))
    return sorted(result,key=lambda c:(-c.score,c.cell))


def select_highest(frame, geom, ground_z=0., drop_xy=None, drop_r=1.5):
    mask = _valid(frame,geom,ground_z,drop_xy,drop_r)
    if not mask.any():
        return None
    cell = np.unravel_index(np.argmax(np.where(mask,frame.height,-np.inf)),mask.shape)
    return np.r_[frame.spec.cell_centers()[cell],frame.height[cell]]


def select_spatial(frame, geom, **kwargs):
    cs = candidates(frame,geom,**kwargs)
    return cs[0] if cs else None


class TemporalTargetSelector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.tracked = self.pending = None
        self.tracked_score = 0.
        self.pending_count = self.dropout = 0

    @staticmethod
    def distance(a,b):
        return max(abs(x-y) for x,y in zip(a.cell,b.cell))

    def _confirm(self, c):
        self.pending_count = self.pending_count+1 if self.pending is not None and self.distance(c,self.pending)<=I.CX_SEL_ASSOC_CELLS else 1
        self.pending = c
        if self.pending_count>=I.CX_SEL_CONFIRM:
            self.tracked = replace(c,xyz=c.xyz.copy(),feats=c.feats.copy())
            self.tracked_score, self.dropout = c.score, 0
            self.pending, self.pending_count = None, 0

    def update(self, cands):
        best = cands[0] if cands else None
        if self.tracked is None:
            if best is None:
                self.pending, self.pending_count = None,0
            else:
                self._confirm(best)
            return self.tracked
        assoc = [c for c in cands if self.distance(c,self.tracked)<=I.CX_SEL_ASSOC_CELLS]
        if assoc:
            c = max(assoc,key=lambda c:c.score)
            self.tracked_score = c.score
            self.tracked.xyz[2], self.dropout = c.xyz[2],0
        else:
            self.dropout += 1
            if self.dropout>I.CX_SEL_DROPOUT:
                self.tracked = self.pending = None
                self.pending_count = 0
                return None
        if best is not None and self.distance(best,self.tracked)>I.CX_SEL_ASSOC_CELLS and best.score>self.tracked_score+I.CX_SEL_MARGIN:
            self._confirm(best)
        else:
            self.pending, self.pending_count = None,0
        return self.tracked
