import { clone } from 'three/addons/utils/SkeletonUtils.js'

const APP_VERSION = 'v1.0'
const TURKEY_OFFSET_MS = 3 * 60 * 60 * 1000

export function makeChangesDocument(modelId, changes, date = new Date(), measurements = { before: {}, after: {} }) {
  return {
    model_id: modelId,
    app_version: APP_VERSION,
    units: { length: 'mm', angle: 'deg' },
    changes: Object.entries(changes).map(([tool, { name, value, unit }]) => ({
      tool, label: name, value, unit: unit === '°' ? 'deg' : unit,
    })),
    measurements,
    created_at: new Date(date.getTime() + TURKEY_OFFSET_MS).toISOString().replace('Z', '+03:00'),
  }
}

export async function exportGlb(model) {
  const snapshot = clone(model)
  snapshot.visible = true
  snapshot.traverse(object => {
    if (object.isMesh) object.geometry = object.geometry.clone()
  })
  // Sahnedeki metre ölçeğini glTF'ye doğrudan aktar.
  snapshot.updateMatrixWorld(true)
  const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js')
  return new GLTFExporter().parseAsync(snapshot, { binary: true })
}

export async function exportObj(model) {
  const { OBJExporter } = await import('three/addons/exporters/OBJExporter.js')
  model.updateMatrixWorld(true)
  return new OBJExporter().parse(model)
}

export async function exportTexture(mesh) {
  const materials = Array.isArray(mesh?.material) ? mesh.material : [mesh?.material]
  const map = materials.find(material => material?.map?.image)?.map
  if (!map) return null
  const { image } = map
  const canvas = document.createElement('canvas')
  canvas.width = image.naturalWidth || image.videoWidth || image.width
  canvas.height = image.naturalHeight || image.videoHeight || image.height
  const context = canvas.getContext('2d')
  if (image.data) {
    context.putImageData(new ImageData(new Uint8ClampedArray(image.data), canvas.width, canvas.height), 0, 0)
  } else {
    context.drawImage(image, 0, 0)
  }
  const png = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'))
  if (!png) throw new Error('Doku PNG olarak hazırlanamadı.')
  return png
}

export function downloadFile(name, contents, type = 'application/octet-stream') {
  const url = URL.createObjectURL(new Blob([contents], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  document.body.appendChild(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function downloadJson(name, value) {
  downloadFile(name, JSON.stringify(value, null, 2) + '\n', 'application/json')
}
