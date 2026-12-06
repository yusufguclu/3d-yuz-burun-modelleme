import { Vector3 } from 'three'
import { captureBaseNormals } from './skinRelight.js'

const MM = 0.001
const FLAME_VERTEX_COUNT = 5023
const SEAM_TOLERANCE = 1e-6
const PROTECTED_ANCHORS = ['glabella', 'labrale_superius']

function compactWeight(distanceSquared, core, radius) {
  if (distanceSquared >= radius ** 2) return 0
  if (distanceSquared <= core ** 2) return 1
  const t = (Math.sqrt(distanceSquared) - core) / (radius - core)
  return (1 - t ** 2) ** 3
}

function projection(start, end) {
  if (!start || !end) return null
  const [dx, dy, dz] = end.map((value, i) => value - start[i])
  const lengthSquared = dx ** 2 + dy ** 2 + dz ** 2
  if (!lengthSquared) return null
  return {
    direction: [dx, dy, dz].map(value => value / Math.sqrt(lengthSquared)),
    at: (x, y, z) => ((x - start[0]) * dx + (y - start[1]) * dy + (z - start[2]) * dz) / lengthSquared,
    distanceSquared: (x, y, z, t) =>
      (x - start[0] - dx * t) ** 2 + (y - start[1] - dy * t) ** 2 + (z - start[2] - dz * t) ** 2,
  }
}

function faceNormal(out, u, v, a, b, c) {
  return out.crossVectors(u.subVectors(b, a), v.subVectors(c, a))
}


function findSeams(positions) {
  const cells = new Map()
  const groups = new Map()
  const parents = new Int32Array(positions.length / 3)

  function root(index) {
    while (parents[index] !== index) {
      parents[index] = parents[parents[index]]
      index = parents[index]
    }
    return index
  }

  for (let i = 0; i < parents.length; i++) {
    parents[i] = i
    const offset = i * 3
    const x = Math.floor(positions[offset] / SEAM_TOLERANCE)
    const y = Math.floor(positions[offset + 1] / SEAM_TOLERANCE)
    const z = Math.floor(positions[offset + 2] / SEAM_TOLERANCE)
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const neighbors = cells.get(`${x + dx},${y + dy},${z + dz}`)
          if (!neighbors) continue
          for (const j of neighbors) {
            const distance = Math.hypot(
              positions[offset] - positions[j * 3],
              positions[offset + 1] - positions[j * 3 + 1],
              positions[offset + 2] - positions[j * 3 + 2],
            )
            if (distance <= SEAM_TOLERANCE) parents[root(i)] = root(j)
          }
        }
      }
    }
    const key = `${x},${y},${z}`
    if (!cells.has(key)) cells.set(key, [])
    cells.get(key).push(i)
  }

  for (let i = 0; i < parents.length; i++) {
    const first = root(i)
    if (first === i) continue
    if (!groups.has(first)) groups.set(first, [first])
    groups.get(first).push(i)
  }
  return [...groups.values()]
}

export class NoseDeformer {
  constructor(mesh, toolsConfig, vertexMap = null, noseMask = null, modelAnchors = null, flameAnchors = null) {
    this.geometry = mesh.geometry
    this.position = mesh.geometry.getAttribute('position')
    const { count } = this.position
    this.originalPositions = new Float32Array(count * 3)
    for (let i = 0; i < count; i++) {
      this.originalPositions.set([
        this.position.getX(i), this.position.getY(i), this.position.getZ(i),
      ], i * 3)
    }
    this.vertexMap = vertexMap
    this.flameBase = vertexMap ? new Float32Array(FLAME_VERTEX_COUNT * 3) : this.originalPositions
    this.glbGroups = new Map()
    if (vertexMap) {
      for (let i = 0; i < count; i++) {
        const id = vertexMap[i]
        const group = this.glbGroups.get(id)
        if (group) {
          group.push(i)
        } else {
          this.glbGroups.set(id, [i])
          this.flameBase.set(this.originalPositions.subarray(i * 3, i * 3 + 3), id * 3)
        }
      }
    }
    this.flameIndices = vertexMap ? [...this.glbGroups.keys()] : Array.from({ length: count }, (_, i) => i)
    const configuredTip = toolsConfig.nose_tip_vertex
    const tipIndex = (vertexMap ? this.glbGroups.has(configuredTip) :
      Number.isInteger(configuredTip) && configuredTip >= 0 && configuredTip < count)
      ? configuredTip : this.findNoseTip()
    this.noseTip = this.flameBase.slice(tipIndex * 3, tipIndex * 3 + 3)
    this.anchors = Object.fromEntries(Object.entries(toolsConfig.fallback_anchors ?? {})
      .map(([name, offset]) => [name, this.offsetFromTip(offset)]))
    for (const [name, { vertex, offset_from_tip_mm: offset }] of Object.entries(flameAnchors?.anchors ?? {})) {
      const known = Number.isInteger(vertex) && (vertexMap ? this.glbGroups.has(vertex) : count === FLAME_VERTEX_COUNT && vertex >= 0 && vertex < count)
      if (known) {
        // FLAME numarasının bu mesh'teki güncel konumu (UV'li GLB'de vertexMap üzerinden).
        this.anchors[name] = Array.from(this.flameBase.subarray(vertex * 3, vertex * 3 + 3))
      } else if (Array.isArray(offset) && offset.length === 3 && offset.every(Number.isFinite)) {
        this.anchors[name] = this.offsetFromTip(offset)
      }
    }
    for (const [name, point] of Object.entries(modelAnchors ?? {})) {
      if (Array.isArray(point) && point.length === 3 && point.every(Number.isFinite)) {
        this.anchors[name] = point
      }
    }
    this.toolAnchors = this.anchors
    if (mesh.userData.proceduralPlaceholder) {
      // FLAME ofsetleri geçici kafaya yaklaşık uyar. Araç çekirdeklerini yüzeye oturt.
      this.toolAnchors = Object.fromEntries(Object.entries(this.anchors).map(([name, point]) => {
        if (modelAnchors?.[name]) return [name, point]
        const offset = this.nearestVertex(point) * 3
        return [name, Array.from(this.originalPositions.subarray(offset, offset + 3))]
      }))
    }
    this.seams = vertexMap
      ? [...this.glbGroups.values()].filter(group => group.length > 1)
      : findSeams(this.originalPositions)
    this.mask = noseMask && new Map(noseMask.vertex_ids.map((id, i) => [id, noseMask.weights[i]]))
    this.protectedVertices = Object.fromEntries(PROTECTED_ANCHORS
      .filter(name => this.anchors[name])
      .map(name => [name, this.nearestVertex(this.anchors[name])]))
    this.anchorProtection = this.protectionWeights()
    this.tools = toolsConfig.tools.map(tool => this.prepareTool(tool))
    this.affectedIndices = [...new Set(this.tools.flatMap(tool => tool.indices))]
    this.result = new Float64Array(this.flameBase)
    this.values = {}
    // Özgün yüzey yönleri, deformasyondan sonraki normallerle AYNI yöntemle (dikiş düzeltmeli) hesaplanır:
    // değişmeyen yerde ışık uyarlaması tam 1 kalsın (skinRelight.js).
    this.geometry.computeVertexNormals()
    this.smoothSeamNormals()
    captureBaseNormals(this.geometry)
  }

  findNoseTip() {
    const positions = this.flameBase
    let closestToCenter = this.flameIndices[0] * 3
    let tip = null
    for (const id of this.flameIndices) {
      const i = id * 3
      const absX = Math.abs(positions[i])
      if (absX < Math.abs(positions[closestToCenter]) ||
          (absX === Math.abs(positions[closestToCenter]) && positions[i + 2] > positions[closestToCenter + 2])) {
        closestToCenter = i
      }
      if (absX < 5 * MM && (tip === null || positions[i + 2] > positions[tip + 2])) tip = i
    }
    return (tip ?? closestToCenter) / 3
  }

  offsetFromTip(offset) {
    return offset.map((value, axis) => this.noseTip[axis] + value * MM)
  }

  protectionWeights() {
    const weights = new Float32Array(this.flameBase.length / 3).fill(1)
    for (const index of Object.values(this.protectedVertices)) {
      const anchor = (this.vertexMap ? this.vertexMap[index] : index) * 3
      for (const id of this.flameIndices) {
        const i = id * 3
        const distance = Math.hypot(
          this.flameBase[i] - this.flameBase[anchor],
          this.flameBase[i + 1] - this.flameBase[anchor + 1],
          this.flameBase[i + 2] - this.flameBase[anchor + 2],
        )
        // Çapanın çevresindeki 1 mm sabit kalır, dıştaki 4 mm yumuşakça açılır.
        const t = Math.min(1, Math.max(0, (distance / MM - 1) / 4))
        weights[id] *= t * t * (3 - 2 * t)
      }
    }
    return weights
  }

  prepareTool(tool) {
    const { region } = tool
    const offset = region.offset_mm ?? [0, 0, 0]
    let anchors = (region.anchors ?? [])
      .map(name => Array.isArray(name) ? this.offsetFromTip(name) : this.toolAnchors[name])
      .filter(Boolean)
      .map(point => point.map((value, axis) => value + offset[axis] * MM))
    const center = this.toolAnchors[region.center_on]
    if (center && region.width_mm > 0) {
      // Uç yanları, kanat tepelerinin yönünde orta hattan yarım genişlikte kurulur.
      anchors = anchors.map(point => {
        const dx = Math.abs(point[0] - center[0])
        if (!dx) return point
        const factor = region.width_mm * MM / (2 * dx)
        return point.map((value, axis) => center[axis] + (value - center[axis]) * factor)
      })
    }
    const [first, second] = anchors
    const width = region.width_mm ?? (second ? Math.hypot(...second.map((value, axis) => value - first[axis])) / MM : 0)
    const midline = tool.midline_from?.map(name => this.anchors[name])
    const [left, right] = midline ?? [first, second]
    const midX = left && right ? (left[0] + right[0]) / 2 : this.anchors.pronasale?.[0] ?? this.noseTip[0]
    const direction = tool.direction_from
      ? projection(...tool.direction_from.map(name => this.toolAnchors[name]))?.direction
      : tool.direction
    const regionData = this.regionWeights(region, anchors)
    const corrections = tool.type === 'straighten' && this.straighteningOffsets(tool, regionData.indices, midX)
    return {
      ...tool,
      ...regionData,
      anchors,
      width,
      midX,
      direction,
      corrections,
      pivot: Array.isArray(tool.pivot) ? this.offsetFromTip(tool.pivot) : this.toolAnchors[tool.pivot],
    }
  }

  straighteningOffsets(tool, indices, midX) {
    const points = (tool.centerline ?? []).map(name => this.toolAnchors[name]).filter(Boolean)
    const axis = projection(points[0], points.at(-1))
    if (!axis) return indices.map(id => this.flameBase[id * 3] - midX)
    const samples = points.map(point => ({ t: axis.at(...point), x: point[0] }))
      .sort((a, b) => a.t - b.t)
    // Kesitin tamamı orta hatta doğru ötelenir, kesit genişliği korunur.
    return indices.map(id => {
      const i = id * 3
      const t = axis.at(this.flameBase[i], this.flameBase[i + 1], this.flameBase[i + 2])
      const next = samples.findIndex(sample => sample.t > t)
      if (next < 0) return samples.at(-1).x - midX
      if (next === 0) return samples[0].x - midX
      const a = samples[next - 1]
      const b = samples[next]
      return a.x + (b.x - a.x) * (t - a.t) / (b.t - a.t) - midX
    })
  }

  regionWeights(region, anchors) {
    const indices = []
    const weights = []
    const explicit = region.vertex_ids && region.weights
    const byId = explicit && new Map(region.vertex_ids.map((id, i) => [id, region.weights[i]]))
    const core = (region.core_mm ?? 0) * MM
    const radius = region.radius_mm * MM
    const path = region.ramp ?? region.tube
    const corridor = path ? projection(...path.map(name => this.toolAnchors[name])) : null
    const [axisStart, axisEnd] = (region.along ?? []).map(name => this.toolAnchors[name])
    const axis = axisStart && axisEnd && axisEnd.map((value, i) => value - axisStart[i])
    const axisLength = axis ? Math.hypot(...axis) : 0
    const stretch = axisLength && region.axial_radius_mm
      ? ((region.radius_mm / region.axial_radius_mm) ** 2 - 1) / axisLength ** 2 : 0
    // Burun maskesi burnun dışını kilitler (0) ve kenarında 6 mm'de 0'a iner. Çapası bu geçişte kalan araç
    // (kanat tabanı ~0,56) çapasını tam hareket ettiremezdi; bu araç için geçiş dikleştirilir:
    // min(1, maske / çapa maskesi). Maskenin 0 olduğu köşeler yine kilitli kalır.
    const anchorMask = this.mask && anchors.length ? Math.min(...anchors.map(point => this.maskAt(point))) : 1
    const maskScale = anchorMask > 0 && anchorMask < 1 ? 1 / anchorMask : 1
    for (const i of this.flameIndices) {
      const maskValue = this.mask ? Math.min(1, (this.mask.get(i) ?? 0) * maskScale) : 1
      const maskWeight = maskValue * this.anchorProtection[i]
      if (!maskWeight) continue
      let weight = 0
      if (explicit) {
        weight = byId.get(i) ?? 0
      } else {
        const offset = i * 3
        for (const [x, y, z] of anchors) {
          const dx = this.flameBase[offset] - x
          const dy = this.flameBase[offset + 1] - y
          const dz = this.flameBase[offset + 2] - z
          const axial = stretch ? (dx * axis[0] + dy * axis[1] + dz * axis[2]) ** 2 * stretch : 0
          const distanceSquared = dx ** 2 + dy ** 2 + dz ** 2 + axial
          weight = Math.max(weight, compactWeight(distanceSquared, core, radius))
          if (weight === 1) break
        }
        if (corridor && weight < 1) {
          const x = this.flameBase[offset]
          const y = this.flameBase[offset + 1]
          const z = this.flameBase[offset + 2]
          const t = Math.max(0, Math.min(1, corridor.at(x, y, z)))
          const envelope = compactWeight(corridor.distanceSquared(x, y, z, t), core, radius)
          weight = Math.max(weight, envelope * (region.ramp ? t : 1))
        }
      }
      if (weight) {
        indices.push(i)
        weights.push(weight * maskWeight)
      }
    }
    return { indices, weights }
  }

  apply(values) {
    this.values = {}
    const original = this.flameBase
    const result = this.result
    for (const i of this.affectedIndices) {
      const offset = i * 3
      result[offset] = original[offset]
      result[offset + 1] = original[offset + 1]
      result[offset + 2] = original[offset + 2]
    }

    for (const tool of this.tools) {
      const value = Number(values[tool.id])
      if (!value || !Number.isFinite(value)) continue
      this.values[tool.id] = value
      const distance = value * MM
      // Yüz +Z'ye baktığı için pozitif slider değeri ucu +Y'ye kaldırır.
      const angle = -value * Math.PI / 180

      for (let j = 0; j < tool.indices.length; j++) {
        const offset = tool.indices[j] * 3
        const weight = tool.weights[j]
        switch (tool.type) {
          case 'translate':
            if (!tool.direction) break
            result[offset] += tool.direction[0] * distance * weight
            result[offset + 1] += tool.direction[1] * distance * weight
            result[offset + 2] += tool.direction[2] * distance * weight
            break
          case 'symmetric_x':
            if (tool.width > 0) result[offset] += (original[offset] - tool.midX) * value * weight / tool.width
            break
          case 'rotate': {
            if (!tool.pivot) break
            const y = original[offset + 1] - tool.pivot[1]
            const z = original[offset + 2] - tool.pivot[2]
            const sin = Math.sin(angle * weight)
            const cosMinusOne = Math.cos(angle * weight) - 1
            result[offset + 1] += y * cosMinusOne - z * sin
            result[offset + 2] += y * sin + z * cosMinusOne
            break
          }
          case 'straighten':
            result[offset] -= tool.corrections[j] * (value / 100) * weight
            break
        }
      }
    }

    if (this.vertexMap) {
      for (let i = 0; i < this.position.count; i++) {
        const id = this.vertexMap[i]
        // Kilitli vertex'in GLB'deki özgün konumunu koru.
        if ((this.mask && !this.mask.get(id)) || !this.anchorProtection[id]) continue
        const offset = id * 3
        this.position.setXYZ(i, result[offset], result[offset + 1], result[offset + 2])
      }
    } else {
      for (const i of this.affectedIndices) {
        const offset = i * 3
        this.position.setXYZ(i, result[offset], result[offset + 1], result[offset + 2])
      }
    }
    this.position.needsUpdate = true
    this.geometry.computeVertexNormals()
    this.smoothSeamNormals()
  }

  smoothSeamNormals() {
    const normal = this.geometry.getAttribute('normal')
    for (const group of this.seams) {
      let x = 0
      let y = 0
      let z = 0
      for (const i of group) {
        x += normal.getX(i)
        y += normal.getY(i)
        z += normal.getZ(i)
      }
      const length = Math.hypot(x, y, z) || 1
      for (const i of group) normal.setXYZ(i, x / length, y / length, z / length)
    }
    normal.needsUpdate = true
  }

  getChanges() {
    return Object.fromEntries(this.tools.filter(tool => this.values[tool.id]).map(tool => [
      tool.id, { name: tool.name, unit: tool.unit, value: this.values[tool.id] },
    ]))
  }

  nearestVertex(point) {
    let nearest
    let best = Infinity
    for (const id of this.flameIndices) {
      const i = id * 3
      const distance = (this.flameBase[i] - point[0]) ** 2 +
        (this.flameBase[i + 1] - point[1]) ** 2 + (this.flameBase[i + 2] - point[2]) ** 2
      if (distance < best) {
        best = distance
        nearest = id
      }
    }
    return this.vertexMap ? this.glbGroups.get(nearest)[0] : nearest
  }

  // Bir noktaya en yakın FLAME köşesinin maske ağırlığı (maske yoksa 1).
  maskAt(point) {
    if (!this.mask) return 1
    const i = this.nearestVertex(point)
    return this.mask.get(this.vertexMap ? this.vertexMap[i] : i) ?? 0
  }

  measureTool(tool) {
    if (tool.type === 'straighten') {
      let offset = 0
      let vertex
      for (const point of tool.anchors) {
        const i = this.nearestVertex(point)
        const probe = tool.indices.indexOf(this.vertexMap ? this.vertexMap[i] : i)
        const correction = tool.corrections[probe]
        if (Math.abs(correction) > Math.abs(offset)) {
          offset = correction
          vertex = i
        }
      }
      if (!offset) return NaN
      return -100 * (this.position.getX(vertex) - this.originalPositions[vertex * 3]) / offset
    }
    const [first, second] = tool.anchors
    const point = tool.type === 'rotate' ? this.toolAnchors.columella ?? first : first
    if (!point || (tool.type === 'rotate' && !tool.pivot) || (tool.type === 'translate' && !tool.direction)) return NaN
    const i = this.nearestVertex(point)
    const base = this.originalPositions
    const position = this.position
    if (tool.type === 'rotate') {
      const y0 = base[i * 3 + 1] - tool.pivot[1]
      const z0 = base[i * 3 + 2] - tool.pivot[2]
      const y = position.getY(i) - tool.pivot[1]
      const z = position.getZ(i) - tool.pivot[2]
      return Math.atan2(z0 * y - y0 * z, y0 * y + z0 * z) * 180 / Math.PI
    }
    if (tool.type === 'symmetric_x') {
      if (!second || !tool.width) return NaN
      const j = this.nearestVertex(second)
      const before = base[i * 3] - base[j * 3]
      if (!before) return NaN
      // Örneklenen iki köşenin ölçek değişimini bölgenin nominal genişliğine uygula.
      return ((position.getX(i) - position.getX(j)) / before - 1) * tool.width
    }
    const dx = position.getX(i) - base[i * 3]
    return (dx * tool.direction[0] +
      (position.getY(i) - base[i * 3 + 1]) * tool.direction[1] +
      (position.getZ(i) - base[i * 3 + 2]) * tool.direction[2]) / MM
  }

  verify() {
    const previous = this.values
    const faces = this.referenceFaces()
    try {
      return this.tools.map(tool => {
        const first = tool.min < 0 && tool.unit !== '°' ? tool.min : tool.max
        const second = first === tool.min ? tool.max : tool.min
        const symmetric = tool.type === 'straighten' && tool.corrections.length &&
          tool.corrections.every(offset => Math.abs(offset) < 1e-8)
        const unit = symmetric ? 'mm' : tool.unit
        let result
        let max_dönüş = 0
        let ters_dönen = 0
        let shapeOk = faces.some(face => face.measure)
        const protection_mm = Object.fromEntries(PROTECTED_ANCHORS.map(name => [name, 0]))
        for (const value of [first, second]) {
          this.apply({ [tool.id]: value })
          const beklenen = symmetric ? 0 : value
          const ölçülen = symmetric ? this.maximumHorizontalShift() : this.measureTool(tool)
          const hata = Math.abs(ölçülen - beklenen)
          if (!result || hata > result.hata || !Number.isFinite(hata)) result = { beklenen, ölçülen, hata }
          const shape = this.measureShape(faces)
          const limit = tool.type === 'rotate' ? Math.abs(value) + 20 : 35
          max_dönüş = Math.max(max_dönüş, shape.max_dönüş)
          ters_dönen = Math.max(ters_dönen, shape.ters_dönen)
          shapeOk = shapeOk && shape.max_dönüş < limit && shape.ters_dönen === 0
          for (const name of PROTECTED_ANCHORS) {
            const index = this.protectedVertices[name]
            if (index === undefined) {
              protection_mm[name] = NaN
              continue
            }
            const i = index * 3
            const mm = Math.hypot(
              this.position.getX(index) - this.originalPositions[i],
              this.position.getY(index) - this.originalPositions[i + 1],
              this.position.getZ(index) - this.originalPositions[i + 2],
            ) / MM
            protection_mm[name] = Math.max(protection_mm[name], mm)
          }
        }
        const ok = shapeOk && result.hata < (unit === '°' ? 0.5 : 0.05) &&
          Object.values(protection_mm).every(mm => mm < 0.1)
        return { tool_id: tool.id, ...result, unit, protection_mm, max_dönüş, ters_dönen, ok }
      })
    } finally {
      this.apply(previous)
    }
  }

  referenceFaces() {
    const index = this.geometry.getIndex()
    const faces = []
    const a = new Vector3(), b = new Vector3(), c = new Vector3()
    const u = new Vector3(), v = new Vector3(), normal = new Vector3()
    for (let i = 0; i + 2 < (index?.count ?? this.position.count); i += 3) {
      const ids = index ? [index.getX(i), index.getX(i + 1), index.getX(i + 2)] : [i, i + 1, i + 2]
      a.fromArray(this.originalPositions, ids[0] * 3)
      b.fromArray(this.originalPositions, ids[1] * 3)
      c.fromArray(this.originalPositions, ids[2] * 3)
      const doubleArea = faceNormal(normal, u, v, a, b, c).length()
      if (doubleArea < 1e-14) continue
      normal.divideScalar(doubleArea)
      faces.push({ ids, normal: normal.clone(), measure: normal.z > 0.2 && doubleArea > MM ** 2 })
    }
    return faces
  }

  measureShape(faces) {
    const a = new Vector3(), b = new Vector3(), c = new Vector3()
    const u = new Vector3(), v = new Vector3(), normal = new Vector3()
    let minCosine = 1
    let ters_dönen = 0
    for (const { ids, normal: before, measure } of faces) {
      a.fromBufferAttribute(this.position, ids[0])
      b.fromBufferAttribute(this.position, ids[1])
      c.fromBufferAttribute(this.position, ids[2])
      faceNormal(normal, u, v, a, b, c)
      const length = normal.length()
      const cosine = length < 1e-14 ? -1 : before.dot(normal) / length
      if (cosine <= 0) ters_dönen++
      if (measure) minCosine = Math.min(minCosine, cosine)
    }
    return { max_dönüş: Math.acos(Math.max(-1, minCosine)) * 180 / Math.PI, ters_dönen }
  }

  maximumHorizontalShift() {
    let maximum = 0
    for (let i = 0; i < this.position.count; i++) {
      maximum = Math.max(maximum, Math.abs(this.position.getX(i) - this.originalPositions[i * 3]))
    }
    return maximum / MM
  }

  reset() {
    this.apply({})
  }
}
