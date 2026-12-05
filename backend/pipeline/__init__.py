"""Burun simülasyonu arka uç akışı.

Modüller: io (girdi), qc (kalite + yuva), landmarks (MediaPipe), fit (A), nose (A),
texture + uv_cache (B), export (B: dokulu GLB/OBJ/model.json), fallback (D: şablon ve
yer tutucu GLB), runner (D: akış ve süreler), config (ortak sabitler).
Bu paketteki dosyaları betik olarak çalıştırmayın (io.py standart modülü gölgeler);
komut satırı araçları backend/scripts/ altında.
"""
