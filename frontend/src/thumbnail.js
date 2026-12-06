// Yüklü modeller kartı için modelin önden küçük resmi (pafta.js:drawFrames ile aynı geçici sahne yöntemi).
import { Color, NoToneMapping, PerspectiveCamera, Scene, SRGBColorSpace, WebGLRenderer } from 'three'
import { clone } from 'three/addons/utils/SkeletonUtils.js'
import { addStudioLights, standardViewPosition } from './engine/scene.js'
import { stripOverlays } from './modelExport.js'

const BACKDROP = '#DCE3EA' // --backdrop: klinik fotoğraf fonu

// model: öncesi modeli (deforme edilmemiş); target: yüz kadrajının merkezi. Çizilemezse null döner.
export async function renderThumbnail(model, target, { width = 320, height = 400, quality = 0.85 } = {}) {
  if (!model || !target) return null
  let renderer
  try {
    renderer = new WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
    renderer.setSize(width, height, false)
    renderer.outputColorSpace = SRGBColorSpace
    renderer.toneMapping = NoToneMapping
    const scene = new Scene()
    scene.background = new Color(BACKDROP)
    const camera = new PerspectiveCamera(30, width / height, 0.005, 10)
    addStudioLights(scene, camera)
    const copy = stripOverlays(clone(model))
    copy.visible = true // tek görünüm düzeninde öncesi gizli olabilir
    scene.add(copy)
    camera.position.copy(standardViewPosition('front', camera, target, 0.095))
    camera.lookAt(target)
    renderer.render(scene, camera)
    return await new Promise(resolve => renderer.domElement.toBlob(resolve, 'image/jpeg', quality))
  } catch (error) {
    console.warn('Küçük resim çizilemedi.', error)
    return null
  } finally {
    renderer?.dispose()
    renderer?.forceContextLoss()
  }
}
