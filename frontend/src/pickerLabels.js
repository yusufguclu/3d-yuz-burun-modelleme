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
        const label = document.createElement('span')
        label.className = 'picker-label'
        label.textContent = marker.name
        label.style.borderColor = '#' + marker.color.getHexString()
        overlay.appendChild(label)
        return { marker, label }
      })
    }

    const { camera, height, width } = viewer
    const pass = viewer.comparisonPasses().find(item => item.before)
    overlay.style.clipPath = `inset(0 ${width - (pass?.clipWidth ?? 0)}px 0 0)`
    for (const { marker, label } of annotations) {
      projected.copy(marker.sphere.position).project(camera)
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
