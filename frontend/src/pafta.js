import { Color, NoToneMapping, PerspectiveCamera, Scene, SRGBColorSpace, WebGLRenderer } from 'three'
import { clone } from 'three/addons/utils/SkeletonUtils.js'
import { addStudioLights, standardViewPosition, VIEWS } from './engine/scene.js'
import { MEASUREMENTS } from './engine/measurements.js'
import { formatMeasurement, hasDisplayedDifference } from './measurementFormat.js'
import { stripOverlays } from './modelExport.js'

const WIDTH = 2806
const HEIGHT = 1984
const MARGIN = 76
const GAP = 24
const CARD_WIDTH = (WIDTH - MARGIN * 2 - GAP * 2) / 3
const CARD_HEIGHT = 532
const FRAME_WIDTH = Math.floor((CARD_WIDTH - 36) / 2)
const FRAME_HEIGHT = 418
const FRAME_Y = 202
const INK = '#1B2430'
const SECONDARY = '#5F6B7A'
const ACCENT = '#5A3FA0'
const BORDER = '#dbe3eb'
const LIGHT = '#f3f4f6'

function text(ctx, value, x, y, { size = 30, weight = 400, color = INK, maxWidth = WIDTH, align = 'left' } = {}) {
  ctx.font = `${weight} ${size}px Arial, sans-serif`
  ctx.textAlign = align
  ctx.fillStyle = color
  ctx.fillText(String(value), x, y, maxWidth)
}

function panel(ctx, x, y, width, height) {
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(x, y, width, height)
  ctx.strokeStyle = BORDER
  ctx.lineWidth = 2
  ctx.strokeRect(x, y, width, height)
}

function drawFrames(ctx, before, after, target) {
  const renderer = new WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
  try {
    renderer.setSize(FRAME_WIDTH, FRAME_HEIGHT, false)
    renderer.outputColorSpace = SRGBColorSpace
    renderer.toneMapping = NoToneMapping
    const scene = new Scene()
    scene.background = new Color(LIGHT)
    const camera = new PerspectiveCamera(30, FRAME_WIDTH / FRAME_HEIGHT, 0.005, 10)
    addStudioLights(scene, camera)
    const models = [clone(before), stripOverlays(clone(after))]
    scene.add(...models)
    for (const [index, [view, { label }]] of Object.entries(VIEWS).entries()) {
      const x = MARGIN + (index % 3) * (CARD_WIDTH + GAP)
      const y = FRAME_Y + Math.floor(index / 3) * (CARD_HEIGHT + GAP)
      panel(ctx, x, y, CARD_WIDTH, CARD_HEIGHT)
      text(ctx, label, x + 12, y + 38, { size: 29, weight: 700 })
      camera.position.copy(standardViewPosition(view, camera, target, 0.075))
      camera.lookAt(target)
      for (const [side, model] of models.entries()) {
        const left = x + 12 + side * (FRAME_WIDTH + 12)
        for (const candidate of models) candidate.visible = candidate === model
        renderer.render(scene, camera)
        ctx.drawImage(renderer.domElement, left, y + 56)
        text(ctx, side ? 'Sonrası' : 'Öncesi', left + FRAME_WIDTH / 2, y + 510,
          { size: 25, weight: 700, color: SECONDARY, align: 'center' })
      }
    }
  } finally {
    renderer.dispose()
    renderer.forceContextLoss()
  }
}

function drawMeasurements(ctx, x, y, width, height, values) {
  // Satır aralığı panele sığacak şekilde daralır (ölçüm sayısı arttıkça).
  const step = Math.min(51, Math.floor((height - 151 - 26) / Math.max(1, MEASUREMENTS.length - 1)))
  const size = step < 51 ? 24 : 26
  const columns = [x + 24, x + width * 0.53, x + width * 0.70, x + width * 0.86]
  text(ctx, 'Ölçümler', columns[0], y + 45, { size: 34, weight: 700 })
  ctx.fillStyle = LIGHT
  ctx.fillRect(x + 2, y + 66, width - 4, 51)
  for (const [index, label] of ['Ölçüm', 'Öncesi', 'Sonrası', 'Fark'].entries()) {
    text(ctx, label, columns[index], y + 100, { size: 26, weight: 700, color: SECONDARY })
  }
  for (const [index, { id, label, unit, digits }] of MEASUREMENTS.entries()) {
    const line = y + 151 + index * step
    const before = values.before[id]
    const after = values.after[id]
    const difference = Number.isFinite(before) && Number.isFinite(after) ? after - before : null
    text(ctx, label, columns[0], line, { size, maxWidth: columns[1] - columns[0] - 14 })
    text(ctx, formatMeasurement(before, unit, false, digits), columns[1], line, { size })
    text(ctx, formatMeasurement(after, unit, false, digits), columns[2], line, { size })
    text(ctx, formatMeasurement(difference, unit, true, digits), columns[3], line,
      { size, weight: 700, color: hasDisplayedDifference(difference, digits) ? ACCENT : SECONDARY })
    ctx.fillStyle = BORDER
    ctx.fillRect(x + 24, line + Math.round(step * 0.32), width - 48, 1)
  }
}

export function createPafta({ modelId, before, after, target, changes, measurements, scenario = null, date = new Date() }) {
  const canvas = document.createElement('canvas')
  canvas.width = WIDTH
  canvas.height = HEIGHT
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = '#f8fafc'
  ctx.fillRect(0, 0, WIDTH, HEIGHT)
  const dateLabel = new Intl.DateTimeFormat('tr-TR', { dateStyle: 'long', timeZone: 'Europe/Istanbul' }).format(date)
  text(ctx, '3D Burun Simülasyonu', MARGIN, 112, { size: 69, weight: 700 })
  const modelLabel = modelId ? `Model: ${modelId}` : 'FLAME şablonu'
  text(ctx, `${modelLabel}  ·  ${dateLabel}`, WIDTH - MARGIN, 113,
    { size: 32, color: SECONDARY, align: 'right', maxWidth: 1230 })
  drawFrames(ctx, before, after, target)

  const bottomY = FRAME_Y + 2 * (CARD_HEIGHT + GAP)
  const changesWidth = 770
  const measureX = MARGIN + changesWidth + GAP
  const measureWidth = WIDTH - MARGIN - measureX
  panel(ctx, MARGIN, bottomY, changesWidth, 494)
  panel(ctx, measureX, bottomY, measureWidth, 494)
  text(ctx, scenario ? `Uygulanan değişiklikler — ${scenario}` : 'Uygulanan değişiklikler', MARGIN + 24, bottomY + 45,
    { size: 34, weight: 700, maxWidth: changesWidth - 48 })
  const entries = Object.values(changes)
  if (!entries.length) text(ctx, 'Değişiklik yok', MARGIN + 24, bottomY + 97, { size: 26, color: SECONDARY })
  for (const [index, { name, value, unit }] of entries.entries()) {
    const line = bottomY + 89 + index * 33
    text(ctx, name, MARGIN + 24, line, { size: 26, maxWidth: changesWidth - 200 })
    text(ctx, formatMeasurement(value, unit, true), MARGIN + changesWidth - 24, line,
      { size: 26, align: 'right', weight: 700, color: ACCENT })
  }
  drawMeasurements(ctx, measureX, bottomY, measureWidth, 494, measurements)
  text(ctx, 'Bu bir simülasyondur, cerrahi sonuç garantisi değildir.', WIDTH / 2, HEIGHT - 83,
    { size: 28, color: SECONDARY, align: 'center' })
  return canvas
}

export async function encodePafta(canvas, format) {
  const png = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'))
  if (!png) throw new Error('Pafta PNG olarak hazırlanamadı.')
  if (format === 'pdf') {
    const { jsPDF } = await import('jspdf')
    const pdf = new jsPDF({ orientation: 'landscape', unit: 'mm', format: 'a4', compress: true })
    const bytes = new Uint8Array(await png.arrayBuffer())
    pdf.addImage(bytes, 'PNG', 0, 0, pdf.internal.pageSize.getWidth(), pdf.internal.pageSize.getHeight(), undefined, 'FAST')
    return pdf.output('blob')
  }
  return png
}
