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

export async function exportObjZip(model) {
  const [{ OBJExporter }, { zipSync, strToU8 }] = await Promise.all([
    import('three/addons/exporters/OBJExporter.js'),
    import('fflate'),
  ])
  const snapshot = stripOverlays(clone(model))
  const materials = new Map()
  const textures = new Map()
  snapshot.visible = true
  snapshot.traverse(mesh => {
    if (!mesh.isMesh) return
    const material = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material
    const map = material?.map
    const uv = mesh.geometry.getAttribute('uv')
    if (!materials.has(material)) {
      const name = `malzeme-${materials.size + 1}`
      const color = material?.color?.toArray() ?? [1, 1, 1]
      materials.set(material, { name, color })
    }
    const entry = materials.get(material)
    if (map?.image && uv) {
      if (!textures.has(map)) textures.set(map, `doku-${textures.size + 1}.png`)
      entry.texture = textures.get(map)
      // glTF üstten, OBJ alttan başlayan doku koordinatları kullanır.
      if (!map.flipY) {
        const flipped = uv.clone()
        for (let index = 0; index < flipped.count; index++) flipped.setY(index, 1 - flipped.getY(index))
        mesh.geometry = mesh.geometry.clone()
        mesh.geometry.setAttribute('uv', flipped)
      }
    }
    mesh.material = { name: entry.name }
  })
  snapshot.updateMatrixWorld(true)
  const obj = 'mtllib model.mtl\n' + new OBJExporter().parse(snapshot)
  const mtl = [...materials.values()].map(({ name, color, texture }) =>
    `newmtl ${name}\nKd ${color.join(' ')}\n` + (texture ? `map_Kd ${texture}\n` : '')).join('\n')
  const files = { 'model.obj': strToU8(obj), 'model.mtl': strToU8(mtl) }
  for (const [map, filename] of textures) {
    const png = await exportTexture(map)
    files[filename] = [new Uint8Array(await png.arrayBuffer()), { level: 0 }]
  }
  return zipSync(files)
}

async function exportTexture(map) {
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
