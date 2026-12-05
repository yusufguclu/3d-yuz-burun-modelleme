import { BufferGeometry, Group, Line, LineBasicMaterial, Vector3 } from 'three'
import { midlineX } from './measurements.js'

function angleGuide(center, first, second) {
  if (!center || !first || !second) return null
  const a = first.clone().sub(center)
  const b = second.clone().sub(center)
  a.x = b.x = 0
  const radius = Math.min(a.length(), b.length()) * 0.55
  if (!radius) return null
  const start = Math.atan2(a.z, a.y)
  const sweep = Math.atan2(a.y * b.z - a.z * b.y, a.y * b.y + a.z * b.z)
  const point = t => center.clone().add(new Vector3(0, radius * Math.cos(start + t * sweep), radius * Math.sin(start + t * sweep)))
  const points = [center.clone().add(a), center, center.clone().add(b)]
  // Yay ile kollar aynı çizgiye ait, aradaki dönüş merkezden ilk kola gider.
  points.push(center, point(0))
  for (let i = 1; i <= 24; i++) points.push(point(i / 24))
  return { points, label: point(0.5) }
}

function distanceGuide(first, second, offset = new Vector3()) {
  if (!first || !second) return null
  const a = first.clone().add(offset)
  const b = second.clone().add(offset)
  return { points: [first, a, b, second], label: a.clone().lerp(b, 0.5) }
}

function guidesFor(sample) {
  const p = sample.points
  const base = p.alar_base_r && p.alar_base_l ? p.alar_base_r.clone().lerp(p.alar_base_l, 0.5) : null
  // Orta hat (glabella → labrale superius) üzerinde, burun ucu yüksekliğindeki nokta.
  const midX = p.pronasale ? midlineX(p.glabella, p.labrale_superius, p.pronasale.y) : null
  const midline = midX === null ? null : new Vector3(midX, p.pronasale.y, p.pronasale.z)
  return {
    nasofrontal_deg: angleGuide(p.nasion, p.glabella, p.rhinion),
    nasolabial_deg: angleGuide(p.subnasale, p.columella, p.labrale_superius),
    tip_projection_mm: base && p.pronasale && distanceGuide(
      base, new Vector3(base.x, base.y, p.pronasale.z), new Vector3(0, -0.009, 0)),
    nose_length_mm: distanceGuide(p.nasion, p.pronasale, new Vector3(0, 0.006, -0.010)),
    alar_width_mm: distanceGuide(p.alar_crest_r, p.alar_crest_l, new Vector3(0, 0.005, 0.007)),
    alar_base_width_mm: distanceGuide(p.alar_base_r, p.alar_base_l, new Vector3(0, -0.009, 0.004)),
    columella_length_mm: distanceGuide(p.subnasale, p.columella, new Vector3(0.006, 0, 0)),
    intercanthal_mm: distanceGuide(p.endocanthion_r, p.endocanthion_l, new Vector3(0, 0.004, 0.006)),
    midline_deviation_mm: midline && p.pronasale && distanceGuide(midline, p.pronasale, new Vector3(0, -0.004, 0.004)),
  }
}

const PROFILES = new Set(['nasofrontal_deg', 'nasolabial_deg', 'tip_projection_mm', 'nose_length_mm', 'columella_length_mm'])
const WIDTHS = new Set(['alar_width_mm', 'alar_base_width_mm', 'intercanthal_mm', 'midline_deviation_mm'])
const BOTTOM = new Set(['alar_width_mm', 'alar_base_width_mm', 'columella_length_mm'])
const cameraDirection = new Vector3()

export function visibleMeasurementIds(camera) {
  camera.getWorldDirection(cameraDirection).negate()
  if (cameraDirection.y < -0.55) return BOTTOM
  if (cameraDirection.z > 0.6 && Math.abs(cameraDirection.x) < 0.45) return WIDTHS
  if (Math.abs(cameraDirection.x) > 0.75) return PROFILES
  return null
}

export class MeasurementGuides {
  constructor(scene) {
    this.group = new Group()
    this.group.visible = false
    scene.add(this.group)
    this.material = new LineBasicMaterial({ color: 0x5a3fa0, depthTest: false, depthWrite: false, toneMapped: false })
    this.sides = { before: new Map(), after: new Map() }
  }

  update(snapshot) {
    for (const [side, lines] of Object.entries(this.sides)) {
      const sample = snapshot?.[side]
      const guides = sample ? guidesFor(sample) : {}
      for (const [id, line] of lines) {
        if (!guides[id] || !Number.isFinite(sample.values[id])) {
          line.removeFromParent()
          line.geometry.dispose()
          lines.delete(id)
        }
      }
      for (const [id, guide] of Object.entries(guides)) {
        if (!guide || !Number.isFinite(sample.values[id])) continue
        let line = lines.get(id)
        if (!line) {
          line = new Line(new BufferGeometry(), this.material)
          line.frustumCulled = false
          line.renderOrder = 20
          lines.set(id, line)
          this.group.add(line)
        }
        line.geometry.setFromPoints(guide.points)
        if (line.geometry.attributes.position) line.geometry.attributes.position.needsUpdate = true
        line.userData.label = guide.label
      }
    }
  }

  show(pass, camera, enabled) {
    this.group.visible = enabled
    if (!enabled) return
    const ids = visibleMeasurementIds(camera)
    const selected = pass.before ? 'before' : 'after'
    for (const [side, lines] of Object.entries(this.sides)) {
      for (const [id, line] of lines) line.visible = side === selected && (ids?.has(id) ?? false)
    }
  }
}
