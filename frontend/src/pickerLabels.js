import { Vector3 } from 'three'

export function renderPickerLabels(viewer, picker, overlay) {
  const projected = new Vector3()
  let previousMarkers
  let annotations = []
  return () => {
    const markers = picker.getMarkers()
    if (markers !== previousMarkers) {
      previousMarkers = markers
      overlay.replaceChildren()
      annotations = markers.filter(marker => marker.name).map(marker => {
        const labels = Array.from({ length: 2 }, () => {
          const label = document.createElement('span')
          label.className = 'picker-label'
          label.textContent = marker.name
          label.style.borderColor = '#' + marker.color.getHexString()
          overlay.appendChild(label)
          return label
        })
        return { marker, labels }
      })
    }

    const { camera, height } = viewer
    const passes = viewer.comparisonPasses()
    for (const { marker, labels } of annotations) {
      projected.copy(marker.sphere.position).project(camera)
      for (const [index, label] of labels.entries()) {
        const pass = passes[index]
        const x = pass ? pass.x + (projected.x + 1) * pass.width / 2 : 0
        const y = (1 - projected.y) * height / 2
        const visible = pass && x >= pass.clipX && x < pass.clipX + pass.clipWidth &&
          y >= 0 && y <= height && projected.z >= -1 && projected.z <= 1
        label.hidden = !visible
        if (visible) {
          const flip = x + label.offsetWidth + 8 > pass.clipX + pass.clipWidth
          label.style.transform = `translate(${x + (flip ? -8 : 8)}px, ${y}px) translate(${flip ? '-100%' : '0'}, -50%)`
        }
      }
    }
  }
}
