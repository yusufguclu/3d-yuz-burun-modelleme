import { clone } from 'three/addons/utils/SkeletonUtils.js'

const APP_VERSION = 'v1.0'
const TURKEY_OFFSET_MS = 3 * 60 * 60 * 1000

// Ekrandaki yardımcı katmanlar (kalem izi vb.) dışa aktarılan modele girmez.
export function stripOverlays(object) {
  const overlays = []
  object.traverse(child => { if (child.name === 'pen-trace') overlays.push(child) })
  for (const child of overlays) child.removeFromParent()
  return object
}

export function makeChangesDocument(modelId, changes, date = new Date(), measurements = { before: {}, after: {} }, scenario = null) {
  return {
    model_id: modelId,
    ...(scenario ? { scenario } : {}),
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
  const snapshot = stripOverlays(clone(model))
  snapshot.visible = true
  snapshot.traverse(object => {
    if (!object.isMesh) return
    object.geometry = object.geometry.clone()
    object.geometry.deleteAttribute('normal0')       // ekran içi ışık uyarlaması, modele ait değil
    object.geometry.deleteAttribute('skinStretch')   // ekran içi deri gerilmesi
  })
  // Sahnedeki metre ölçeğini glTF'ye doğrudan aktar.
  snapshot.updateMatrixWorld(true)
  const { GLTFExporter } = await import('three/addons/exporters/GLTFExporter.js')
  return new GLTFExporter().parseAsync(snapshot, { binary: true })
}

export async function exportObj(model) {
  const { OBJExporter } = await import('three/addons/exporters/OBJExporter.js')
  const snapshot = stripOverlays(clone(model))
  snapshot.visible = true
  snapshot.updateMatrixWorld(true)
  return new OBJExporter().parse(snapshot)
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
