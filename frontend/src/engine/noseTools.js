const MM = 0.001
const FLAME_VERTEX_COUNT = 5023
const SEAM_TOLERANCE = 1e-6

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
  constructor(mesh, toolsConfig, vertexMap = null, noseMask = null) {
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
    this.seams = vertexMap
      ? [...this.glbGroups.values()].filter(group => group.length > 1)
      : findSeams(this.originalPositions)
    this.mask = noseMask && new Map(noseMask.vertex_ids.map((id, i) => [id, noseMask.weights[i]]))
    this.tools = toolsConfig.tools.map(tool => ({
      ...tool,
      ...this.regionWeights(tool.region),
      pivot: tool.pivot && this.offsetFromTip(tool.pivot),
    }))
    this.affectedIndices = [...new Set(this.tools.flatMap(tool => tool.indices))]
    this.result = new Float64Array(this.flameBase)
    this.values = {}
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

  regionWeights(region) {
    const indices = []
    const weights = []
    const explicit = region.vertex_ids && region.weights
    const byId = explicit && new Map(region.vertex_ids.map((id, i) => [id, region.weights[i]]))
    const anchors = explicit ? [] : region.anchors.map(anchor => this.offsetFromTip(anchor))
    const radiusSquared = (region.radius_mm * MM) ** 2
    for (const i of this.flameIndices) {
      const maskWeight = this.mask ? this.mask.get(i) ?? 0 : 1
      if (!maskWeight) continue
      let weight = 0
      if (explicit) {
        weight = byId.get(i) ?? 0
      } else {
        const offset = i * 3
        for (const [x, y, z] of anchors) {
          const distanceSquared = (this.flameBase[offset] - x) ** 2 +
            (this.flameBase[offset + 1] - y) ** 2 +
            (this.flameBase[offset + 2] - z) ** 2
          if (distanceSquared < radiusSquared) {
            weight = Math.max(weight, (1 - distanceSquared / radiusSquared) ** 3)
          }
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
      const sin = tool.type === 'rotate' ? Math.sin(angle) : 0
      const cosMinusOne = tool.type === 'rotate' ? Math.cos(angle) - 1 : 0

      for (let j = 0; j < tool.indices.length; j++) {
        const offset = tool.indices[j] * 3
        const weight = tool.weights[j]
        const fromCenter = original[offset] - this.noseTip[0]
        switch (tool.type) {
          case 'translate':
            result[offset] += tool.direction[0] * distance * weight
            result[offset + 1] += tool.direction[1] * distance * weight
            result[offset + 2] += tool.direction[2] * distance * weight
            break
          case 'symmetric_x':
            result[offset] += Math.sign(fromCenter) * distance * 0.5 * weight
            break
          case 'rotate': {
            const y = original[offset + 1] - tool.pivot[1]
            const z = original[offset + 2] - tool.pivot[2]
            result[offset + 1] += (y * cosMinusOne - z * sin) * weight
            result[offset + 2] += (y * sin + z * cosMinusOne) * weight
            break
          }
          case 'straighten':
            result[offset] -= fromCenter * (value / 100) * weight
            break
        }
      }
    }

    if (this.vertexMap) {
      for (let i = 0; i < this.position.count; i++) {
        const id = this.vertexMap[i]
        // Kilitli vertex'in GLB'deki özgün konumunu koru.
        if (this.mask && !this.mask.get(id)) continue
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

  reset() {
    this.apply({})
  }
}
