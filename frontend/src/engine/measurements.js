import { Vector3 } from 'three'

export const MEASUREMENTS = [
  { id: 'nasofrontal_deg', label: 'Nazofrontal açı', unit: '°' },
  { id: 'nasolabial_deg', label: 'Nazolabial açı', unit: '°' },
  { id: 'tip_projection_mm', label: 'Burun ucu çıkıklığı', unit: 'mm' },
  { id: 'nose_length_mm', label: 'Burun uzunluğu', unit: 'mm' },
  { id: 'goode_ratio', label: 'Goode oranı', unit: '', digits: 2 },
  { id: 'alar_width_mm', label: 'Kanat genişliği', unit: 'mm' },
  { id: 'alar_base_width_mm', label: 'Kanat tabanı genişliği', unit: 'mm' },
  { id: 'columella_length_mm', label: 'Kolumella uzunluğu', unit: 'mm' },
  { id: 'intercanthal_mm', label: 'İç kantüs arası', unit: 'mm' },
  { id: 'midline_deviation_mm', label: 'Orta hattan sapma', unit: 'mm' },
]

const MM_PER_METRE = 1000
const ANCHORS = [
  'nasion', 'glabella', 'rhinion', 'subnasale', 'columella', 'labrale_superius',
  'pronasale', 'alar_base_r', 'alar_base_l', 'alar_crest_r', 'alar_crest_l',
  'endocanthion_r', 'endocanthion_l',
]

function sagittalAngle(center, first, second) {
  if (!center || !first || !second) return null
  const ay = first.y - center.y
  const az = first.z - center.z
  const by = second.y - center.y
  const bz = second.z - center.z
  if (!Math.hypot(ay, az) || !Math.hypot(by, bz)) return null
  return Math.atan2(Math.abs(ay * bz - az * by), ay * by + az * bz) * 180 / Math.PI
}

// Yüz orta hattının (glabella → labrale superius; Eğrilik düzeltme aracıyla aynı hat) verilen yükseklikteki x'i.
export function midlineX(glabella, labrale, y) {
  if (!glabella || !labrale) return null
  const span = labrale.y - glabella.y
  const t = Math.abs(span) > 1e-9 ? (y - glabella.y) / span : 0.5
  return glabella.x + (labrale.x - glabella.x) * t
}

function distanceMm(first, second) {
  return first && second ? first.distanceTo(second) * MM_PER_METRE : null
}

export function measureAnchors(points) {
  const { nasion, glabella, rhinion, subnasale, columella, labrale_superius, pronasale,
    alar_base_r, alar_base_l, alar_crest_r, alar_crest_l, endocanthion_r, endocanthion_l } = points
  const base = alar_base_r && alar_base_l ? alar_base_r.clone().lerp(alar_base_l, 0.5) : null
  const tipProjection = base && pronasale ? (pronasale.z - base.z) * MM_PER_METRE : null
  const noseLength = distanceMm(nasion, pronasale)
  const alarWidth = distanceMm(alar_crest_r, alar_crest_l)
  const intercanthal = distanceMm(endocanthion_r, endocanthion_l)
  return {
    nasofrontal_deg: sagittalAngle(nasion, glabella, rhinion),
    nasolabial_deg: sagittalAngle(subnasale, columella, labrale_superius),
    tip_projection_mm: tipProjection,
    nose_length_mm: noseLength,
    goode_ratio: tipProjection !== null && noseLength > 0 ? tipProjection / noseLength : null,
    alar_width_mm: alarWidth,
    alar_base_width_mm: distanceMm(alar_base_r, alar_base_l),
    // Subnazale ile kolumella–lobül birleşimi arası (Delikler arası köprü aracı bunu değiştirir).
    columella_length_mm: distanceMm(subnasale, columella),
    intercanthal_mm: intercanthal,
    // Burun ucunun yüz orta hattına yatay uzaklığı (yön önemsiz).
    midline_deviation_mm: pronasale && glabella && labrale_superius
      ? Math.abs(pronasale.x - midlineX(glabella, labrale_superius, pronasale.y)) * MM_PER_METRE : null,
  }
}

export class ModelMeasurements {
  constructor(beforeMesh, afterMesh, deformer) {
    this.indices = ANCHORS.flatMap(name => {
      const anchor = deformer.anchors[name]
      const index = anchor ? deformer.nearestVertex(anchor) : undefined
      return index === undefined ? [] : [[name, index]]
    })
    this.afterMesh = afterMesh
    this.before = this.sample(beforeMesh)
  }

  sample(mesh) {
    const position = mesh.geometry.getAttribute('position')
    mesh.updateWorldMatrix(true, false)
    const points = Object.fromEntries(this.indices.map(([name, index]) => [
      name, new Vector3().fromBufferAttribute(position, index).applyMatrix4(mesh.matrixWorld),
    ]))
    return { points, values: measureAnchors(points) }
  }

  read() {
    return { before: this.before, after: this.sample(this.afterMesh) }
  }
}
