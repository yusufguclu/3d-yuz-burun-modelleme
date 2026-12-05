"""FLAME 5.023 köşeli şablon için dikişsiz (yüz tek parça) UV haritası ve raster önbelleği.

Bu modül:
1. Öncelikli olarak repo kökündeki `assets/flame_uv.json` (`vt`, `ft`, `glb_to_flame`)
   dosyasını okur; böylece A, B ve C tek ortak UV topolojisini kullanır.
2. `assets/flame_uv.json` yoksa (veya yeniden üretim istenirse) yüz + yanaklar + çene +
   kulaklar + boyun önünü tek kesintisiz adada tutan 4 adalı Mean-Value Tutte harmonik
   UV açılımını üretir.
3. `size × size` (varsayılan 2048×2048) barisentrik rasterleştirme önbelleğini oluşturur.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_OBJ = ROOT / "assets" / "flame_base.obj"
DEFAULT_UV_JSON = ROOT / "assets" / "flame_uv.json"
DEFAULT_CACHE_DIR = ROOT / "backend" / "cache"
CACHE_VERSION = "v3_harmonic"

_MEM_TEMPLATE_CACHE: dict[tuple[str, str], UVTemplate] = {}
_MEM_RASTER_CACHE: dict[tuple[int, str], UVRasterCache] = {}
_MEM_BASE_GEOM: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_MEM_BASE_POS_NRM: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_MEM_GPU_RASTER: dict[int, tuple[object, object]] = {}

try:
    import torch as _torch  # type: ignore
except Exception:
    _torch = None


@dataclass(frozen=True)
class UVTemplate:
    """Sabit FLAME topolojisi için bölünmüş UV şablonu."""

    vmapping: np.ndarray    # (M,) uint32: UV köşesi -> FLAME köşesi (0..5022)
    uv_faces: np.ndarray    # (F, 3) uint32: UV köşelerine indeksler
    uvs: np.ndarray         # (M, 2) float32: [0, 1] aralığında (u, v), v=0 alt / v=1 üst
    base_faces: np.ndarray  # (F, 3) uint32: orijinal 5023 köşe indeksleri


@dataclass(frozen=True)
class UVRasterCache:
    """UV ızgarasındaki geçerli texel'ler için barisentrik rasterleştirme tablosu."""

    size: int
    py: np.ndarray       # (N,) uint16: görüntü satırı (0 = üst, size-1 = alt)
    px: np.ndarray       # (N,) uint16: görüntü sütunu (0 = sol, size-1 = sağ)
    tri_idx: np.ndarray  # (N,) int32: üçgen indeksi (0..F-1)
    bary: np.ndarray     # (N, 3) float32: (w0, w1, w2) barisentrik ağırlıklar


def load_obj_geometry(obj_path: Path = DEFAULT_BASE_OBJ) -> tuple[np.ndarray, np.ndarray]:
    """OBJ dosyasından köşe (N, 3) ve üçgen (F, 3) dizilerini okur (RAM önbellekli)."""
    key = str(obj_path.resolve())
    if key in _MEM_BASE_GEOM:
        return _MEM_BASE_GEOM[key]
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with obj_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:4]
                faces.append([int(p.split("/")[0]) - 1 for p in parts])
    res = (np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.uint32))
    _MEM_BASE_GEOM[key] = res
    return res


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Alan ağırlıklı birim köşe normalleri hesaplar."""
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices, dtype=np.float32)
    for i in range(3):
        np.add.at(normals, faces[:, i], fn)
    norms = np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1e-12)
    return (normals / norms).astype(np.float32)


def _split_connected_components(faces: np.ndarray, n_verts: int) -> list[set[int]]:
    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        adj[ia].update((ib, ic))
        adj[ib].update((ia, ic))
        adj[ic].update((ia, ib))
    vis = [False] * n_verts
    comps: list[set[int]] = []
    for i in range(n_verts):
        if not vis[i]:
            stack = [i]
            vis[i] = True
            comp: set[int] = set()
            while stack:
                u = stack.pop()
                comp.add(u)
                for w in adj[u]:
                    if not vis[w]:
                        vis[w] = True
                        stack.append(w)
            comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def _solve_harmonic_disk(
    verts_3d: np.ndarray,
    tris: np.ndarray,
    box: tuple[float, float, float, float],
    flip_boundary: bool = False,
    cap_inner_loops: bool = False,
    is_front_face: bool = False,
    center_zoom_gamma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Topolojik diski Mean-Value Tutte harmonik gömme ile [u0, v0, u1, v1] kutusuna açar."""
    uniq = np.unique(tris)
    g2l = np.full(len(verts_3d), -1, dtype=np.int32)
    g2l[uniq] = np.arange(len(uniq), dtype=np.int32)
    ltris = g2l[tris]

    n_orig = len(uniq)
    lv = verts_3d[uniq].astype(np.float64)

    edges = np.vstack([ltris[:, [0, 1]], ltris[:, [1, 2]], ltris[:, [2, 0]]])
    sedges = np.sort(edges, axis=1)
    ue, cnt = np.unique(sedges, axis=0, return_counts=True)
    be = ue[cnt == 1]

    badj: dict[int, list[int]] = {}
    for a, b in be:
        badj.setdefault(int(a), []).append(int(b))
        badj.setdefault(int(b), []).append(int(a))

    vis: set[int] = set()
    loops: list[list[int]] = []
    for k in badj:
        if k not in vis:
            lp = [k]
            vis.add(k)
            prev = -1
            cur = k
            while True:
                nxts = [w for w in badj[cur] if w != prev and w not in vis]
                if not nxts:
                    break
                prev, cur = cur, nxts[0]
                vis.add(cur)
                lp.append(cur)
            loops.append(lp)
    loops.sort(key=len, reverse=True)
    outer = loops[0]

    n = n_orig
    solve_tris = ltris
    if cap_inner_loops and len(loops) > 1:
        extra = []
        for iloop in loops[1:]:
            vid = n
            n += 1
            lv = np.vstack([lv, lv[iloop].mean(axis=0, keepdims=True)])
            for j in range(len(iloop)):
                extra.append([vid, iloop[j], iloop[(j + 1) % len(iloop)]])
        solve_tris = np.vstack([ltris, np.asarray(extra, dtype=np.int32)])

    op = lv[outer]
    start_idx = int(np.argmax(op[:, 1] - 0.5 * np.abs(op[:, 0])))
    outer = outer[start_idx:] + outer[:start_idx]
    op = lv[outer]

    ox = np.arctan2(op[:, 0], op[:, 2] - (-0.045))
    if flip_boundary:
        ox = np.arctan2(-op[:, 0], -(op[:, 2] - (-0.045)))
    oy = op[:, 1]
    area2 = float(np.sum(ox * np.roll(oy, -1) - np.roll(ox, -1) * oy))
    sign = 1.0 if area2 > 0 else -1.0

    seg_len = np.linalg.norm(np.roll(op, -1, axis=0) - op, axis=1)
    seg_len = np.maximum(seg_len, 1e-4)
    cum = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
    frac = cum / float(np.sum(seg_len))
    angles = np.pi * 0.5 + sign * (2.0 * np.pi * frac)

    u0, v0, u1, v1 = box
    cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    ru, rv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
    b_uv = np.stack([cu + ru * np.cos(angles), cv + rv * np.sin(angles)], axis=1)

    nbr_weights: list[dict[int, float]] = [{} for _ in range(n)]
    for a, b, c in solve_tris:
        for p, q, r in ((int(a), int(b), int(c)), (int(b), int(c), int(a)), (int(c), int(a), int(b))):
            vp, vq, vr = lv[p], lv[q], lv[r]
            epq = vq - vp
            epr = vr - vp
            len_pq = float(np.linalg.norm(epq))
            len_pr = float(np.linalg.norm(epr))
            if len_pq < 1e-9 or len_pr < 1e-9:
                continue
            cos_a = np.clip(float(np.dot(epq, epr)) / (len_pq * len_pr), -0.9999, 0.9999)
            tan_half = float(np.sqrt((1.0 - cos_a) / (1.0 + cos_a)))
            nbr_weights[p][q] = nbr_weights[p].get(q, 0.0) + tan_half / len_pq
            nbr_weights[p][r] = nbr_weights[p].get(r, 0.0) + tan_half / len_pr

    is_b = np.zeros(n, dtype=bool)
    is_b[outer] = True
    rows, cols, vals = [], [], []
    for i in range(n):
        if is_b[i]:
            rows.append(i)
            cols.append(i)
            vals.append(1.0)
        else:
            total_w = 0.0
            for j, w in nbr_weights[i].items():
                w_safe = max(w, 1e-6)
                rows.append(i)
                cols.append(j)
                vals.append(-w_safe)
                total_w += w_safe
            rows.append(i)
            cols.append(i)
            vals.append(max(total_w, 1e-6))

    A = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
    rhs = np.zeros((n, 2), dtype=np.float64)
    rhs[outer] = b_uv
    uv = spla.spsolve(A, rhs)[:n_orig]

    if is_front_face:
        x_corr = np.corrcoef(lv[:n_orig, 0], uv[:, 0])[0, 1]
        y_corr = np.corrcoef(lv[:n_orig, 1], uv[:, 1])[0, 1]
        if x_corr < 0:
            uv[:, 0] = u0 + u1 - uv[:, 0]
        if y_corr < 0:
            uv[:, 1] = v0 + v1 - uv[:, 1]

    # Merkez (burun/göz) yoğunluğunu yön bozmadan artır: r -> r^gamma (gamma < 1)
    if center_zoom_gamma != 1.0:
        du = (uv[:, 0] - cu) / ru
        dv = (uv[:, 1] - cv) / rv
        r = np.sqrt(du * du + dv * dv)
        scale = np.where(r > 1e-7, np.power(np.clip(r, 1e-7, 1.0), center_zoom_gamma - 1.0), 1.0)
        uv[:, 0] = cu + ru * du * scale
        uv[:, 1] = cv + rv * dv * scale

    # Pozitif UV sarımını garanti et
    p = uv[ltris]
    areas = 0.5 * (
        (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    )
    if np.mean(areas) < 0:
        uv[:, 0] = u0 + u1 - uv[:, 0]

    return uniq.astype(np.uint32), ltris.astype(np.uint32), uv.astype(np.float32)


def _unwrap_sphere_half(
    verts_3d: np.ndarray,
    tris: np.ndarray,
    box_front: tuple[float, float, float, float],
    box_back: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Göz küresini ön/arka iki diske açar."""
    uniq_all = np.unique(tris)
    center = verts_3d[uniq_all].mean(axis=0)
    radius = float(np.max(np.linalg.norm(verts_3d[uniq_all] - center[None, :], axis=1))) + 1e-6
    is_front = np.mean(verts_3d[tris, 2], axis=1) >= center[2]

    vm_list, tf_list, uv_list = [], [], []
    offset = 0
    for mask, box, x_sign in ((is_front, box_front, 1.0), (np.logical_not(is_front), box_back, -1.0)):
        sub_tris = tris[mask]
        if len(sub_tris) == 0:
            continue
        u_idx = np.unique(sub_tris)
        g2l = np.full(len(verts_3d), -1, dtype=np.int32)
        g2l[u_idx] = np.arange(len(u_idx), dtype=np.int32)
        lt = g2l[sub_tris] + offset
        rel = (verts_3d[u_idx] - center[None, :]) / radius
        u0, v0, u1, v1 = box
        cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        ru, rv = 0.48 * (u1 - u0), 0.48 * (v1 - v0)
        sub_uv = np.stack([cu + x_sign * ru * rel[:, 0], cv + rv * rel[:, 1]], axis=1).astype(np.float32)
        vm_list.append(u_idx.astype(np.uint32))
        tf_list.append(lt.astype(np.uint32))
        uv_list.append(sub_uv)
        offset += len(u_idx)

    return np.concatenate(vm_list), np.vstack(tf_list), np.vstack(uv_list)


def generate_seam_free_flame_uv(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FLAME 5.023 köşeli mesh için yüz üzerinde 0 dikişli 4 adalı UV düzeni üretir.

    Dönen `ft` dizisi orijinal `faces` (0..9975) ile birebir aynı üçgen sırasındadır:
    `vmapping[ft] == faces`.
    """
    comps = _split_connected_components(faces, len(verts))
    head_set = comps[0]
    head_idx = np.array([i for i, tri in enumerate(faces) if int(tri[0]) in head_set], dtype=np.int64)
    f_head = faces[head_idx]

    theta = np.arctan2(verts[:, 0], verts[:, 2] - (-0.045))
    is_front = np.mean(np.abs(theta[f_head]), axis=1) < 2.20
    front_tri_idx = head_idx[is_front]
    back_tri_idx = head_idx[~is_front]

    vm_f, tf_f, uv_f = _solve_harmonic_disk(
        verts, faces[front_tri_idx], box=(0.025, 0.03, 0.765, 0.97),
        flip_boundary=False, cap_inner_loops=True, is_front_face=True, center_zoom_gamma=0.60,
    )
    vm_b, tf_b, uv_b = _solve_harmonic_disk(
        verts, faces[back_tri_idx], box=(0.80, 0.34, 0.975, 0.96),
        flip_boundary=True, cap_inner_loops=False, is_front_face=False,
    )

    ft_ordered = np.zeros_like(faces, dtype=np.uint32)
    ft_ordered[front_tri_idx] = tf_f
    ft_ordered[back_tri_idx] = tf_b + len(vm_f)

    vm_parts = [vm_f, vm_b]
    uv_parts = [uv_f, uv_b]
    offset = len(vm_f) + len(vm_b)

    eye_boxes = [
        ((0.80, 0.18, 0.88, 0.30), (0.89, 0.18, 0.97, 0.30)),
        ((0.80, 0.03, 0.88, 0.15), (0.89, 0.03, 0.97, 0.15)),
    ]
    for e_i, e_set in enumerate(comps[1:3]):
        e_idx = np.array([i for i, tri in enumerate(faces) if int(tri[0]) in e_set], dtype=np.int64)
        e_tris = faces[e_idx]
        # _unwrap_sphere_half ön/arka sırayı korur; orijinal e_idx sırasına geri eşle
        uniq_all = np.unique(e_tris)
        center = verts[uniq_all].mean(axis=0)
        is_e_front = np.mean(verts[e_tris, 2], axis=1) >= center[2]
        vm_e, tf_e, uv_e = _unwrap_sphere_half(verts, e_tris, *eye_boxes[e_i])
        e_front_idx = e_idx[is_e_front]
        e_back_idx = e_idx[~is_e_front]
        n_ef = len(e_front_idx)
        ft_ordered[e_front_idx] = tf_e[:n_ef] + offset
        ft_ordered[e_back_idx] = tf_e[n_ef:] + offset
        vm_parts.append(vm_e)
        uv_parts.append(uv_e)
        offset += len(vm_e)

    vmapping = np.concatenate(vm_parts)
    uvs = np.vstack(uv_parts)
    assert np.array_equal(vmapping[ft_ordered], faces), "UV üçgen sırası FLAME faces ile uyuşmuyor!"
    return vmapping, ft_ordered, uvs


def write_flame_uv_json(
    uv_json_path: Path = DEFAULT_UV_JSON,
    base_obj: Path = DEFAULT_BASE_OBJ,
) -> dict:
    """B'nin dikişsiz harmonik UV şablonunu `assets/flame_uv.json` sözleşmesiyle yazar."""
    base_verts, base_faces = load_obj_geometry(base_obj)
    vmapping, uv_faces, uvs = generate_seam_free_flame_uv(base_verts, base_faces)
    payload = {
        "source": "harmonic_v3: yuz+yanak+kulak+boyun tek ada (Mean-Value Tutte + merkez yogunlastirma), arka bas + gozler; 2048",
        "flame_vertices": int(len(base_verts)),
        "faces": int(len(base_faces)),
        "uv_count": int(len(uvs)),
        "glb_vertices": int(len(vmapping)),
        "vt": np.round(uvs, 6).tolist(),
        "ft": uv_faces.tolist(),
        "glb_to_flame": vmapping.tolist(),
    }
    uv_json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def _load_uv_from_json(uv_json_path: Path, base_faces: np.ndarray) -> UVTemplate | None:
    if not uv_json_path.exists():
        return None
    data = json.loads(uv_json_path.read_text(encoding="utf-8"))
    vt = np.asarray(data["vt"], dtype=np.float32)
    ft = np.asarray(data["ft"], dtype=np.uint32)
    g2f = np.asarray(data["glb_to_flame"], dtype=np.uint32)
    if len(vt) != len(g2f) or ft.max() >= len(vt):
        return None
    if not np.array_equal(g2f[ft], base_faces):
        raise ValueError(f"{uv_json_path} içindeki glb_to_flame[ft] dizisi FLAME faces ile uyuşmuyor!")
    return UVTemplate(vmapping=g2f, uv_faces=ft, uvs=vt, base_faces=base_faces)


def build_or_load_uv_template(
    base_obj: Path = DEFAULT_BASE_OBJ,
    uv_json: Path = DEFAULT_UV_JSON,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    resolution: int = 2048,
    padding: int = 8,
) -> UVTemplate:
    """Ortak UV şablonunu önce `assets/flame_uv.json`'dan yükler, yoksa harmonik UV üretir."""
    del resolution, padding
    mem_key = (str(base_obj.resolve()), str(uv_json.resolve()))
    if mem_key in _MEM_TEMPLATE_CACHE:
        return _MEM_TEMPLATE_CACHE[mem_key]

    base_verts, base_faces = load_obj_geometry(base_obj)

    from_json = _load_uv_from_json(uv_json, base_faces)
    if from_json is not None:
        _MEM_TEMPLATE_CACHE[mem_key] = from_json
        return from_json

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"uv_template_{CACHE_VERSION}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        tpl = UVTemplate(
            vmapping=data["vmapping"],
            uv_faces=data["uv_faces"],
            uvs=data["uvs"],
            base_faces=base_faces,
        )
        _MEM_TEMPLATE_CACHE[mem_key] = tpl
        return tpl

    vmapping, uv_faces, uvs = generate_seam_free_flame_uv(base_verts, base_faces)
    np.savez_compressed(cache_path, vmapping=vmapping, uv_faces=uv_faces, uvs=uvs)
    tpl = UVTemplate(
        vmapping=vmapping,
        uv_faces=uv_faces,
        uvs=uvs,
        base_faces=base_faces,
    )
    _MEM_TEMPLATE_CACHE[mem_key] = tpl
    return tpl


def build_or_load_uv_raster_cache(
    uv_template: UVTemplate,
    size: int = 2048,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    uv_json: Path = DEFAULT_UV_JSON,
) -> UVRasterCache:
    """`size × size` UV ızgarası için barisentrik rasterleştirme önbelleğini üretir/yükler."""
    del uv_json
    sig = f"{len(uv_template.uvs)}_{int(uv_template.uv_faces[0].sum())}_{round(float(uv_template.uvs[0, 0]), 4)}"
    mem_key = (size, sig)
    if mem_key in _MEM_RASTER_CACHE:
        return _MEM_RASTER_CACHE[mem_key]

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"uv_raster_{CACHE_VERSION}_{size}_{sig}.npz"

    if cache_path.exists():
        data = np.load(cache_path)
        rc = UVRasterCache(
            size=int(data["size"]),
            py=data["py"],
            px=data["px"],
            tri_idx=data["tri_idx"],
            bary=data["bary"],
        )
        _MEM_RASTER_CACHE[mem_key] = rc
        return rc

    uvs = uv_template.uvs
    faces = uv_template.uv_faces

    px_coords = uvs[:, 0] * (size - 1)
    py_coords = (1.0 - uvs[:, 1]) * (size - 1)
    tri_2d = np.stack([px_coords, py_coords], axis=-1)[faces]

    tri_map = np.full((size, size), -1, dtype=np.int32)
    w0_map = np.zeros((size, size), dtype=np.float32)
    w1_map = np.zeros((size, size), dtype=np.float32)

    eps = -1e-4
    for t_idx in range(len(tri_2d)):
        p0, p1, p2 = tri_2d[t_idx]
        x_min = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
        x_max = min(size - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
        y_min = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
        y_max = min(size - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
        if x_min > x_max or y_min > y_max:
            continue

        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-8:
            continue

        xs = np.arange(x_min, x_max + 1, dtype=np.float32)
        ys = np.arange(y_min, y_max + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not np.any(inside):
            continue

        sub_tri = tri_map[y_min : y_max + 1, x_min : x_max + 1]
        sub_w0 = w0_map[y_min : y_max + 1, x_min : x_max + 1]
        sub_w1 = w1_map[y_min : y_max + 1, x_min : x_max + 1]

        sub_tri[inside] = t_idx
        sub_w0[inside] = np.clip(w0[inside], 0.0, 1.0)
        sub_w1[inside] = np.clip(w1[inside], 0.0, 1.0)

    valid_y, valid_x = np.nonzero(tri_map >= 0)
    tri_idx = tri_map[valid_y, valid_x]
    w0 = w0_map[valid_y, valid_x]
    w1 = w1_map[valid_y, valid_x]
    w2 = np.clip(1.0 - w0 - w1, 0.0, 1.0)
    bary = np.stack([w0, w1, w2], axis=-1).astype(np.float32)

    py = valid_y.astype(np.uint16)
    px = valid_x.astype(np.uint16)
    np.savez(cache_path, size=np.int32(size), py=py, px=px, tri_idx=tri_idx, bary=bary)
    rc = UVRasterCache(size=size, py=py, px=px, tri_idx=tri_idx, bary=bary)
    _MEM_RASTER_CACHE[mem_key] = rc
    return rc


def sample_texel_geometry(
    vertices_5023: np.ndarray,
    uv_template: UVTemplate,
    raster_cache: UVRasterCache,
) -> tuple[np.ndarray, np.ndarray]:
    """5.023 köşeli mesh için her geçerli texel'in 3D konum ve normalini döndürür."""
    base_v = _MEM_BASE_GEOM.get(str(DEFAULT_BASE_OBJ.resolve()))
    if base_v is None and DEFAULT_BASE_OBJ.exists():
        base_v = load_obj_geometry(DEFAULT_BASE_OBJ)
    if (
        base_v is not None
        and raster_cache.size in _MEM_BASE_POS_NRM
        and vertices_5023.shape == base_v[0].shape
        and np.array_equal(vertices_5023, base_v[0])
    ):
        return _MEM_BASE_POS_NRM[raster_cache.size]

    normals_5023 = compute_vertex_normals(vertices_5023, uv_template.base_faces)
    uv_verts = vertices_5023[uv_template.vmapping]
    uv_norms = normals_5023[uv_template.vmapping]

    if _torch is not None and _torch.cuda.is_available():
        if raster_cache.size not in _MEM_GPU_RASTER:
            tris_np = uv_template.uv_faces[raster_cache.tri_idx].astype(np.int64)
            _MEM_GPU_RASTER[raster_cache.size] = (
                _torch.from_numpy(tris_np).to("cuda", non_blocking=True),
                _torch.from_numpy(raster_cache.bary).to("cuda", non_blocking=True),
            )
        tris_t, b_t = _MEM_GPU_RASTER[raster_cache.size]
        uv_v_t = _torch.from_numpy(np.ascontiguousarray(uv_verts, dtype=np.float32)).to("cuda")
        uv_n_t = _torch.from_numpy(np.ascontiguousarray(uv_norms, dtype=np.float32)).to("cuda")
        pos_t = (
            b_t[:, 0:1] * uv_v_t[tris_t[:, 0]]
            + b_t[:, 1:2] * uv_v_t[tris_t[:, 1]]
            + b_t[:, 2:3] * uv_v_t[tris_t[:, 2]]
        )
        nrm_t = (
            b_t[:, 0:1] * uv_n_t[tris_t[:, 0]]
            + b_t[:, 1:2] * uv_n_t[tris_t[:, 1]]
            + b_t[:, 2:3] * uv_n_t[tris_t[:, 2]]
        )
        nrm_t = nrm_t / _torch.linalg.norm(nrm_t, dim=1, keepdim=True).clamp_min(1e-12)
        pos = pos_t.cpu().numpy()
        nrm = nrm_t.cpu().numpy()
    else:
        tris = uv_template.uv_faces[raster_cache.tri_idx]
        b = raster_cache.bary

        pos = (
            b[:, 0:1] * uv_verts[tris[:, 0]]
            + b[:, 1:2] * uv_verts[tris[:, 1]]
            + b[:, 2:3] * uv_verts[tris[:, 2]]
        ).astype(np.float32)
        nrm = (
            b[:, 0:1] * uv_norms[tris[:, 0]]
            + b[:, 1:2] * uv_norms[tris[:, 1]]
            + b[:, 2:3] * uv_norms[tris[:, 2]]
        )
        nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True).clip(min=1e-12)
        nrm = (nrm / nrm_len).astype(np.float32)
    if base_v is not None and vertices_5023.shape == base_v[0].shape and np.array_equal(vertices_5023, base_v[0]):
        _MEM_BASE_POS_NRM[raster_cache.size] = (pos, nrm)
    return pos, nrm
