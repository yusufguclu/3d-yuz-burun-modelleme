"""BURUN İNCE AYARI — Kişi A'nın giriş noktası (silhouettes.json okur).

Siluet sözleşmesi (PLAN 4. bölüm): her görünüm için view_id, görüntü yolu, tahmini yaw,
taraf (sağ/sol) ve nasion → pronasale → subnazale boyunca 40 noktalık 2D kontur.
Güvenli modda çağrılmaz.
"""
from __future__ import annotations

from .context import Context, Geometry, View


def refine_nose(geometry: Geometry, views: list[View], ctx: Context) -> Geometry:
    # TODO(A): burna özel FLAME modları, sonra köşe bazlı serbest düzeltme.
    return geometry
