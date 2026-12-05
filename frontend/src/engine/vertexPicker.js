import { Color, Group, Mesh, MeshBasicMaterial, Raycaster, SphereGeometry, Vector2, Vector3 } from 'three'

const MM_PER_M = 1000

export class VertexPicker {
  constructor(viewer) {
    this.viewer = viewer
    this.anchorsGroup = new Group()
    this.selectionGroup = new Group()
    this.geometry = new SphereGeometry(0.0013, 12, 8)
    this.raycaster = new Raycaster()
    this.markers = []
    viewer.scene.add(this.anchorsGroup, this.selectionGroup)
    viewer.onComparisonPass = pass => {
      this.anchorsGroup.visible = pass.before
      this.selectionGroup.visible = this.selected?.before === pass.before
    }
  }

  setModel(deformer, anchorFile) {
    this.deformer = deformer
    this.anchorFile = { ...(anchorFile ?? { version: 1 }), anchors: { ...anchorFile?.anchors } }
    this.selected = null
    this.assignedNames = new Set()
    this.showAnchors()
  }

  addMarker(position, color, name) {
    const material = new MeshBasicMaterial({ color, depthTest: false, depthWrite: false })
    const sphere = new Mesh(this.geometry, material)
    sphere.renderOrder = 10
    sphere.position.copy(position)
    const group = name ? this.anchorsGroup : this.selectionGroup
    group.add(sphere)
    this.markers.push({ sphere, name, color })
  }

  showAnchors() {
    for (const { sphere } of this.markers) {
      sphere.removeFromParent()
      sphere.material.dispose()
    }
    this.markers = []
    const head = this.viewer.beforeHeadMesh
    if (!head || !this.deformer) return
    for (const [index, [name, anchor]] of Object.entries(this.anchorFile.anchors).entries()) {
      const point = this.assignedNames.has(name) ? anchor.template_m : this.deformer.anchors[name]
      if (!point) continue
      const color = new Color().setHSL(index * 0.618034 % 1, 0.78, 0.51)
      this.addMarker(head.localToWorld(new Vector3(...point)), color, name)
    }
    if (this.selected) this.addMarker(new Vector3(...this.selected.world), 0xfbbf24)
  }

  getMarkers() {
    return this.markers
  }

  pick(clientX, clientY) {
    if (!this.deformer) return null
    const { viewer } = this
    const { left, top, width, height } = viewer.renderer.domElement.getBoundingClientRect()
    if (!width || !height) return null
    const x = (clientX - left) * viewer.width / width
    const pass = viewer.comparisonPasses().find(item => x >= item.clipX && x < item.clipX + item.clipWidth)
    if (!pass) return null
    const mesh = pass.before ? viewer.beforeHeadMesh : viewer.headMesh
    if (!mesh) return null
    const ndc = new Vector2(2 * (x - pass.x) / pass.width - 1, 1 - 2 * (clientY - top) / height)
    viewer.camera.updateMatrixWorld()
    mesh.updateWorldMatrix(true, false)
    this.raycaster.setFromCamera(ndc, viewer.camera)
    const hit = this.raycaster.intersectObject(mesh, false)[0]
    if (!hit?.face) return null

    const positions = mesh.geometry.getAttribute('position')
    const position = new Vector3()
    const closest = new Vector3()
    let glbIndex
    let minDistance = Infinity
    for (const index of [hit.face.a, hit.face.b, hit.face.c]) {
      mesh.localToWorld(position.fromBufferAttribute(positions, index))
      const distance = position.distanceToSquared(hit.point)
      if (distance < minDistance) {
        minDistance = distance
        glbIndex = index
        closest.copy(position)
      }
    }

    const tip = this.deformer.anchors.pronasale ?? this.deformer.noseTip
    const coordinates = Array.from(new Vector3().fromBufferAttribute(positions, glbIndex))
    const original = Array.from(this.deformer.originalPositions.subarray(glbIndex * 3, glbIndex * 3 + 3))
    this.selected = {
      before: pass.before,
      vertex: this.deformer.vertexMap?.[glbIndex] ?? glbIndex,
      coordinatesMm: coordinates.map(m => m * MM_PER_M),
      offsetMm: coordinates.map((m, axis) => (m - tip[axis]) * MM_PER_M),
      world: closest.toArray(),
      original,
    }
    this.showAnchors()
    return this.selected
  }

  assign(name) {
    if (!this.selected || !name) return
    const { vertex, original } = this.selected
    this.assignedNames.add(name)
    this.anchorFile.anchors[name] = { vertex, template_m: original, offset_from_tip_mm: [] }
    const tip = this.anchorFile.anchors.pronasale?.template_m ?? this.deformer.anchors.pronasale ?? this.deformer.noseTip
    for (const [anchorName, anchor] of Object.entries(this.anchorFile.anchors)) {
      if (name !== 'pronasale' && anchorName !== name) continue
      this.anchorFile.anchors[anchorName] = {
        ...anchor,
        offset_from_tip_mm: anchor.template_m.map((m, axis) => (m - tip[axis]) * MM_PER_M),
      }
    }
    this.showAnchors()
  }
}
