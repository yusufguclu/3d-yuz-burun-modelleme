import { Vector3 } from 'three'
import { visibleMeasurementIds } from './engine/measurementGuides.js'
import { MEASUREMENTS } from './engine/measurements.js'
import { formatMeasurement } from './measurementFormat.js'

export function renderMeasurementLabels(viewer, guides, overlay, state) {
  const point = new Vector3()
  const sides = Object.fromEntries(['before', 'after'].map(side => {
    const group = document.createElement('div')
    group.className = 'absolute inset-0'
    overlay.appendChild(group)
    const labels = MEASUREMENTS.map(({ id, label, unit, digits }) => {
      const element = document.createElement('span')
      element.className = 'absolute left-0 top-0 rounded bg-white/95 px-1.5 py-0.5 text-xs font-semibold whitespace-nowrap text-sky-900 shadow-sm'
      group.appendChild(element)
      return { id, label, unit, digits, element }
    })
    return [side, { group, labels }]
  }))
  return () => {
    if (!state.measurementsVisible) return
    const passes = viewer.comparisonPasses()
    const ids = visibleMeasurementIds(viewer.camera)
    for (const [side, { group, labels }] of Object.entries(sides)) {
      const pass = passes.find(item => item.before === (side === 'before'))
      group.hidden = !pass?.clipWidth
      if (!pass?.clipWidth) continue
      group.style.clipPath = `inset(0 ${viewer.width - pass.clipX - pass.clipWidth}px 0 ${pass.clipX}px)`
      const placed = []
      for (const { id, label, unit, digits, element } of labels) {
        const line = guides.sides[side].get(id)
        const value = state.measurementValues[side][id]
        element.hidden = !line || !ids?.has(id) || !Number.isFinite(value)
        if (element.hidden) continue
        point.copy(line.userData.label).project(viewer.camera)
        const x = pass.x + (point.x + 1) * pass.width / 2
        const y = (1 - point.y) * viewer.height / 2
        if (point.z < -1 || point.z > 1 || x < pass.clipX || x >= pass.clipX + pass.clipWidth || y < 0 || y > viewer.height) {
          element.hidden = true
          continue
        }
        const text = label + ' ' + formatMeasurement(value, unit, false, digits)
        if (element.textContent !== text) element.textContent = text
        const width = element.offsetWidth
        const height = element.offsetHeight
        const rightEdge = pass.clipX + pass.clipWidth
        const preferredX = x + width + 7 > rightEdge ? x - width - 7 : x + 7
        const left = Math.max(pass.clipX, Math.min(preferredX, rightEdge - width))
        const preferredY = y - height / 2
        const candidates = [0, 1, -1, 2, -2].map(step =>
          Math.min(viewer.height - height, Math.max(0, preferredY + step * (height + 4))))
        const top = candidates.find(candidate => placed.every(box =>
          left + width + 3 <= box.left || left >= box.right + 3 ||
          candidate + height + 3 <= box.top || candidate >= box.bottom + 3)) ?? candidates[0]
        placed.push({ left, top, right: left + width, bottom: top + height })
        element.style.transform = `translate(${left}px, ${top}px)`
      }
    }
  }
}
