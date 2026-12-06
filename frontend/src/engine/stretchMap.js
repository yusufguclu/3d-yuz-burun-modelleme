// Deri gerilme haritası: her köşenin çevresindeki yüzey alanının öncesine göre değişimi (%).
// Turuncu-kırmızı: deri geriliyor (alan artıyor), mavi: sıkışıyor (alan azalıyor), beyaz: değişmedi.
// Fark haritası şekli (mm) gösterir; bu harita derinin o şekle uyarken ne kadar zorlandığını gösterir.
import { BufferAttribute, Color, FrontSide, MeshStandardMaterial } from 'three'

export const STRETCH_RANGE = 0.2   // ±%20 tam renk
const STRETCH = new Color('#dc4a1f')
const SQUEEZE = new Color('#2563eb')

export function vertexAreas(position, index, out) {
  out.fill(0)
  const n = index ? index.count : position.count
  const get = index ? i => index.getX(i) : i => i
  for (let t = 0; t < n; t += 3) {
    const a = get(t), b = get(t + 1), c = get(t + 2)
    const ax = position.getX(a), ay = position.getY(a), az = position.getZ(a)
    const ux = position.getX(b) - ax, uy = position.getY(b) - ay, uz = position.getZ(b) - az
    const vx = position.getX(c) - ax, vy = position.getY(c) - ay, vz = position.getZ(c) - az
    const area = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 3
    out[a] += area
    out[b] += area
    out[c] += area
  }
  return out
}

export class StretchMap {
  constructor(before, after) {
    this.mesh = after
    this.after = after.geometry.getAttribute('position')
    this.index = after.geometry.getIndex()
    this.baseArea = vertexAreas(before.geometry.getAttribute('position'), before.geometry.getIndex(),
      new Float64Array(this.after.count))
    this.area = new Float64Array(this.after.count)
    this.geometry = after.geometry.clone()
    this.displayPositions = this.geometry.getAttribute('position')
    this.colors = new BufferAttribute(new Float32Array(this.after.count * 3), 3)
    this.geometry.setAttribute('color', this.colors)
    const material = Array.isArray(after.material) ? after.material[0] : after.material
    this.material = new MeshStandardMaterial({ vertexColors: true, roughness: 0.9, metalness: 0, side: material?.side ?? FrontSide })
    this.version = -1
    this.stats = { maxStretch: 0, maxSqueeze: 0 }
  }

  update() {
    const version = this.after.data?.version ?? this.after.version
    if (this.version === version) return this.stats
    this.version = version
    const { after, colors, displayPositions, baseArea, area } = this
    vertexAreas(after, this.index, area)
    let maxStretch = 0
    let maxSqueeze = 0
    for (let i = 0; i < after.count; i++) {
      displayPositions.setXYZ(i, after.getX(i), after.getY(i), after.getZ(i))
      const change = baseArea[i] > 1e-12 ? area[i] / baseArea[i] - 1 : 0
      if (change > maxStretch) maxStretch = change
      if (-change > maxSqueeze) maxSqueeze = -change
      const strength = Math.min(1, Math.abs(change) / STRETCH_RANGE)
      const color = change >= 0 ? STRETCH : SQUEEZE
      colors.setXYZ(i, 1 + (color.r - 1) * strength, 1 + (color.g - 1) * strength, 1 + (color.b - 1) * strength)
    }
    colors.needsUpdate = true
    displayPositions.needsUpdate = true
    this.stats = { maxStretch, maxSqueeze }
    return this.stats
  }

  render(draw) {
    this.update()
    const mesh = this.mesh
    const { geometry, material } = mesh
    mesh.geometry = this.geometry
    mesh.material = this.material
    try {
      draw()
    } finally {
      mesh.material = material
      mesh.geometry = geometry
    }
  }

  dispose() {
    this.geometry.dispose()
    this.material.dispose()
  }
}
