// "Kalem izi": seçili aracın etki bölgesini sonrası mesh'in üstünde cerrahi kalem
// moruyla gösterir. Yoğunluk NoseDeformer'ın gerçek ağırlıklarından gelir
// (motor yalnız OKUNUR). Konum attribute'u kafa mesh'iyle paylaşıldığı için
// deformasyon anında izlenir.
import { BufferAttribute, BufferGeometry, Color, Mesh, MeshBasicMaterial } from 'three'

const MARKER = new Color('#5A3FA0')
const MAX_ALPHA = 0.55
const FADE_SECONDS = 0.45

export class PenTrace {
  constructor() {
    this.mesh = null
    this.opacity = 0
    this.target = 0
    this.holdUntil = 0
    this.toolId = null
  }

  attach(headMesh) {
    this.detach()
    if (!headMesh) return
    const source = headMesh.geometry
    const geometry = new BufferGeometry()
    geometry.setAttribute('position', source.getAttribute('position'))
    if (source.index) geometry.setIndex(source.index)
    const count = source.getAttribute('position').count
    this.colors = new BufferAttribute(new Float32Array(count * 4), 4)
    geometry.setAttribute('color', this.colors)
    const material = new MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -2,
      toneMapped: false,
    })
    this.mesh = new Mesh(geometry, material)
    this.mesh.name = 'pen-trace'
    this.mesh.renderOrder = 5
    this.mesh.frustumCulled = false
    this.mesh.visible = false
    headMesh.add(this.mesh)
    this.toolId = null
  }

  detach() {
    if (!this.mesh) return
    this.mesh.removeFromParent()
    this.mesh.geometry.dispose()
    this.mesh.material.dispose()
    this.mesh = null
    this.toolId = null
  }

  // Aracın ağırlıklarını GLB vertex'lerine yazar (vertexMap varsa FLAME → GLB grupları).
  setTool(deformer, toolId) {
    if (!this.mesh || !deformer || this.toolId === toolId) return
    this.toolId = toolId
    const array = this.colors.array
    array.fill(0)
    const tool = deformer.tools?.find(item => item.id === toolId)
    if (tool) {
      for (let j = 0; j < tool.indices.length; j++) {
        const id = tool.indices[j]
        const weight = Math.min(1, Math.max(0, tool.weights[j]))
        const targets = deformer.vertexMap ? deformer.glbGroups.get(id) ?? [] : [id]
        for (const i of targets) {
          array[i * 4] = MARKER.r
          array[i * 4 + 1] = MARKER.g
          array[i * 4 + 2] = MARKER.b
          array[i * 4 + 3] = Math.max(array[i * 4 + 3], weight * MAX_ALPHA)
        }
      }
      // Aynı konumdaki dikiş kopyaları (vertexMap yoksa) aynı rengi almalı.
      for (const group of deformer.seams ?? []) {
        let alpha = 0
        for (const i of group) alpha = Math.max(alpha, array[i * 4 + 3])
        for (const i of group) {
          array[i * 4] = MARKER.r
          array[i * 4 + 1] = MARKER.g
          array[i * 4 + 2] = MARKER.b
          array[i * 4 + 3] = alpha
        }
      }
    }
    this.colors.needsUpdate = true
  }

  // Göster ve `seconds` sonra söndür (0 = elle söndürülene kadar açık).
  pulse(seconds = 1.2) {
    if (!this.mesh) return
    this.target = 1
    this.holdUntil = seconds ? performance.now() + seconds * 1000 : Infinity
  }

  hide() {
    this.target = 0
    this.holdUntil = 0
  }

  tick(dt, { reducedMotion = false, suppressed = false } = {}) {
    if (!this.mesh) return
    if (this.target && performance.now() > this.holdUntil) this.target = 0
    const goal = suppressed ? 0 : this.target
    if (reducedMotion) this.opacity = goal
    else {
      const step = dt / FADE_SECONDS
      this.opacity = goal > this.opacity ? Math.min(goal, this.opacity + step * 2) : Math.max(goal, this.opacity - step)
    }
    this.mesh.material.opacity = this.opacity
    this.mesh.visible = this.opacity > 0.01
  }
}
