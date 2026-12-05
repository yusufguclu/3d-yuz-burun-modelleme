import { BufferAttribute, Color, FrontSide, MeshStandardMaterial } from 'three'

const RANGE_METRES = 0.004
const BLUE = new Color('#2563eb')
const RED = new Color('#dc2626')

export class DifferenceMap {
  constructor(before, after) {
    this.mesh = after
    this.before = before.geometry.getAttribute('position')
    this.after = after.geometry.getAttribute('position')
    this.geometry = after.geometry.clone()
    this.displayPositions = this.geometry.getAttribute('position')
    this.normals = before.geometry.getAttribute('normal')
    if (!this.normals) {
      const geometry = before.geometry.clone()
      geometry.computeVertexNormals()
      this.normals = geometry.getAttribute('normal')
      geometry.dispose()
    }
    this.colors = new BufferAttribute(new Float32Array(this.after.count * 3), 3)
    this.geometry.setAttribute('color', this.colors)
    const material = Array.isArray(after.material) ? after.material[0] : after.material
    // Işıklı malzeme: renkler okunurken yüzün şekli de görünsün.
    this.material = new MeshStandardMaterial({ vertexColors: true, roughness: 0.9, metalness: 0, side: material?.side ?? FrontSide })
    this.version = -1
  }

  update() {
    const version = this.after.data?.version ?? this.after.version
    if (this.version === version) return
    this.version = version
    const { before, after, normals, colors, displayPositions } = this
    for (let i = 0; i < after.count; i++) {
      const x = after.getX(i)
      const y = after.getY(i)
      const z = after.getZ(i)
      displayPositions.setXYZ(i, x, y, z)
      const signedDistance = (x - before.getX(i)) * normals.getX(i) +
        (y - before.getY(i)) * normals.getY(i) + (z - before.getZ(i)) * normals.getZ(i)
      const strength = Math.min(1, Math.abs(signedDistance) / RANGE_METRES)
      const color = signedDistance < 0 ? BLUE : RED
      colors.setXYZ(i, 1 + (color.r - 1) * strength, 1 + (color.g - 1) * strength, 1 + (color.b - 1) * strength)
    }
    colors.needsUpdate = true
    displayPositions.needsUpdate = true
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
