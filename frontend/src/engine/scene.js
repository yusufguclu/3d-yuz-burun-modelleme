// Saf Three.js motoru: sahne, ışık, kamera, model yükleme, 6 standart görünüm.
// UI'dan bağımsızdır; UI bu sınıfın metotlarını çağırır.
//
// Koordinat sözleşmesi (FLAME ile aynı):
//   +Y yukarı, yüz +Z yönüne bakar, birim METRE (1 mm = 0.001).
//   +X izleyicinin sağı = kişinin SOLU. Yani kişinin sağ tarafı -X'tedir.
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { clone } from 'three/addons/utils/SkeletonUtils.js'
import { DifferenceMap } from './differenceMap.js'
import { StretchMap } from './stretchMap.js'
import { createPhotoCamera } from './photoCamera.js'
import { PenTrace } from './penTrace.js'

function modelResources(models) {
  const resources = new Set()
  for (const model of models) {
    model?.traverse(object => {
      if (object.geometry) resources.add(object.geometry)
      if (object.skeleton) resources.add(object.skeleton)
      const materials = Array.isArray(object.material) ? object.material : [object.material]
      for (const material of materials) {
        if (!material) continue
        resources.add(material)
        for (const value of Object.values(material)) {
          if (value?.isTexture) resources.add(value)
        }
      }
    })
  }
  return resources
}

function disposeModels(removed, retained) {
  const retainedResources = modelResources(retained)
  for (const resource of modelResources(removed)) {
    if (!retainedResources.has(resource)) resource.dispose()
  }
}

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')

// Standart görünümler: yatay açı (azimut, derece) ve dikey açı (yükseklik, derece).
// azimut 0 = tam karşıdan; pozitif = kişinin SAĞ tarafına doğru dönen kamera.
export const VIEWS = {
  front:    { label: 'Ön (0°)',            az: 0,   el: 0 },
  right45:  { label: 'Sağ çapraz (+45°)',  az: 45,  el: 0 },
  left45:   { label: 'Sol çapraz (−45°)',  az: -45, el: 0 },
  right90:  { label: 'Sağ profil (+90°)',  az: 90,  el: 0 },
  left90:   { label: 'Sol profil (−90°)',  az: -90, el: 0 },
  bottom:   { label: 'Alt',                az: 0,   el: -60 },
}

// Kişinin sağı -X olduğu için "sağ" kameralar -X tarafında durur.
// Ekip başka bir yön kuralı seçerse sadece bu değeri -1/1 değiştirmek yeterli.
const RIGHT_SIDE_SIGN = -1
const LAYOUTS = {
  split: { columns: 2 },
  curtain: { columns: 1 },
  single: { columns: 1 },
}

export function fitDistance(camera, radius) {
  const vertical = THREE.MathUtils.degToRad(camera.fov / 2)
  const horizontal = Math.atan(Math.tan(vertical) * camera.aspect)
  return radius * 1.05 / Math.sin(Math.min(vertical, horizontal))
}

export function standardViewPosition(name, camera, target, radius) {
  const { az, el } = VIEWS[name]
  const azimuth = THREE.MathUtils.degToRad(az) * RIGHT_SIDE_SIGN
  const elevation = THREE.MathUtils.degToRad(el)
  return new THREE.Vector3(
    Math.sin(azimuth) * Math.cos(elevation),
    Math.sin(elevation),
    Math.cos(azimuth) * Math.cos(elevation),
  ).multiplyScalar(fitDistance(camera, radius)).add(target)
}

export function addStudioLights(scene, camera, mode = 'studio') {
  const hemi = new THREE.HemisphereLight(0xffffff, 0xd8d0c8, 1.6)
  const key = new THREE.DirectionalLight(0xffffff, 1.2)
  key.position.set(0.6, 0.8, 1.2)
  const fillL = new THREE.DirectionalLight(0xffffff, 0.6)
  fillL.position.set(-1.0, 0.3, 0.8)
  const fillB = new THREE.DirectionalLight(0xffffff, 0.4)
  fillB.position.set(0, -0.8, 1.0)
  for (const light of [hemi, key, fillL, fillB]) light.userData.lightMode = 'studio'
  // Fotoğraf ışığı: doku fotoğrafın ışığını zaten taşır. Yalnız ortam ışığı (yoğunluk π) Lambert yüzeyde
  // dokuyu olduğu gibi gösterir; sahne ışığı eklenmez, çift gölge oluşmaz.
  const flat = new THREE.AmbientLight(0xffffff, Math.PI)
  flat.userData.lightMode = 'photo'
  scene.add(hemi, flat)
  camera.add(key, fillL, fillB)
  scene.add(camera)
  setLightMode(scene, mode)
}

export function setLightMode(scene, mode) {
  scene.traverse(object => {
    if (object.isLight && object.userData.lightMode) object.visible = object.userData.lightMode === mode
  })
}

export class Viewer {
  constructor(container) {
    this.container = container
    this.model = null          // yüklenen kafa (THREE.Object3D)
    this.beforeModel = null
    this.layout = 'split'
    this.curtainPosition = 0.5
    this.differenceMap = null
    this.stretchMap = null
    this.headMesh = null       // kafanın ana mesh'i (deformasyon bunun üzerinde yapılacak)
    this.center = new THREE.Vector3()
    this.radius = 0.12         // kafa yarıçapı (metre), model yüklenince güncellenir
    this.frameTarget = new THREE.Vector3()
    this.frameRadius = 0.075
    this.onChange = () => {}   // UI'a durum bildirmek için
    this.onRender = () => {}
    this.onComparisonPass = () => {}
    this.onTurntableStop = () => {}
    this.showBefore = false     // Tek görünümde basılı tut: öncesini göster
    this.penTrace = new PenTrace()

    // Renderer
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    this.renderer.toneMapping = THREE.NoToneMapping // ten rengini olduğu gibi göster
    container.appendChild(this.renderer.domElement)

    // Sahne
    this.scene = new THREE.Scene()
    this.scene.background = null // klinik fon CSS'ten gelir (alpha: true)

    // Kamera: kafa ~0.2 m, o yüzden near çok küçük
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.005, 10)
    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.1
    this.controls.addEventListener('start', () => {
      this._tween = null
      if (this.controls.autoRotate) {
        this.controls.autoRotate = false
        this.onTurntableStop()
      }
    })

    this.lightMode = 'studio'
    addStudioLights(this.scene, this.camera, this.lightMode)
    this._tween = null
    this._clock = new THREE.Clock()

    new ResizeObserver(() => this._resize()).observe(container)
    this._resize()
    this.renderer.setAnimationLoop(() => this._tick())
  }

  _resize() {
    const w = this.container.clientWidth || 1
    const h = this.container.clientHeight || 1
    const oldDistance = this._fitDistance()
    this.width = w
    this.height = h
    if (this.photoComparison) {
      const { stage, camera } = this.photoComparison
      const width = Math.min(w, h * camera.aspect)
      const height = width / camera.aspect
      stage.style.width = width + 'px'
      stage.style.height = height + 'px'
      this.renderer.setSize(width, height, false)
    } else {
      this.renderer.setSize(w, h, false)
    }
    this.camera.aspect = w / (LAYOUTS[this.layout].columns * h)
    this._updateCameraLimits()
    if (this.model) {
      const scale = this._fitDistance() / oldDistance
      this.camera.position.sub(this.controls.target).multiplyScalar(scale).add(this.controls.target)
      if (this._tween) {
        this._tween.from.radius *= scale
        this._tween.to.radius *= scale
      }
    }
  }

  setLayout(layout) {
    if (!Object.hasOwn(LAYOUTS, layout) || layout === this.layout) return
    this.layout = layout
    this._resize()
  }

  setPhotoComparison(stage, calibration) {
    this.clearPhotoComparison()
    const scene = new THREE.Scene()
    const camera = createPhotoCamera(calibration)
    addStudioLights(scene, camera, this.lightMode)
    const model = clone(this.beforeModel)
    model.visible = true
    scene.add(model)
    const wireframe = new THREE.MeshBasicMaterial({ color: 0x0f172a, wireframe: true })
    this.photoComparison = { stage, scene, camera, model, wireframe }
    stage.appendChild(this.renderer.domElement)
    this._resize()
  }

  // 'studio' (sahne ışıkları) ya da 'photo' (yalnız doku). Fotoğraf karşılaştırması da aynı modu kullanır.
  setLightMode(mode) {
    this.lightMode = mode === 'photo' ? 'photo' : 'studio'
    setLightMode(this.scene, this.lightMode)
    if (this.photoComparison) setLightMode(this.photoComparison.scene, this.lightMode)
    return this.lightMode
  }

  setPhotoWireframe(enabled) {
    if (!this.photoComparison) return
    const { scene, wireframe } = this.photoComparison
    scene.overrideMaterial = enabled ? wireframe : null
  }

  clearPhotoComparison() {
    if (!this.photoComparison) return
    const { model, wireframe } = this.photoComparison
    model.removeFromParent()
    disposeModels([model], [this.model, this.beforeModel])
    wireframe.dispose()
    this.photoComparison = null
    this.container.appendChild(this.renderer.domElement)
    this._resize()
  }

  setCurtainPosition(fraction) {
    this.curtainPosition = THREE.MathUtils.clamp(fraction, 0, 1)
  }

  // Deri gerilme haritası; fark haritasıyla aynı anda açık olmaz.
  setStretchMap(enabled) {
    if (enabled && !this.stretchMap && this.beforeHeadMesh && this.headMesh) {
      this.setDifferenceMap(false)
      this.stretchMap = new StretchMap(this.beforeHeadMesh, this.headMesh)
    } else if (!enabled && this.stretchMap) {
      this.stretchMap.dispose()
      this.stretchMap = null
    }
    return this.stretchMap !== null
  }

  setDifferenceMap(enabled) {
    if (enabled && this.stretchMap) this.setStretchMap(false)
    if (enabled && !this.differenceMap && this.beforeHeadMesh && this.headMesh) {
      this.differenceMap = new DifferenceMap(this.beforeHeadMesh, this.headMesh)
    } else if (!enabled && this.differenceMap) {
      this.differenceMap.dispose()
      this.differenceMap = null
    }
    return this.differenceMap !== null
  }

  comparisonPasses() {
    if (this.photoComparison) return []
    const { width } = this
    if (this.layout === 'single') return [{ before: this.showBefore, x: 0, width, clipX: 0, clipWidth: width }]
    const split = this.layout === 'split'
    const cut = Math.round(width * (split ? 0.5 : this.curtainPosition))
    return [
      { before: true, x: 0, width: split ? cut : width, clipX: 0, clipWidth: cut },
      { before: false, x: split ? cut : 0, width: split ? width - cut : width, clipX: cut, clipWidth: width - cut },
    ]
  }

  setShowBefore(enabled) {
    this.showBefore = Boolean(enabled)
  }

  // Sunum modu döner tablası: ~20 sn'de tam tur. Kullanıcı dokununca durur.
  setTurntable(enabled) {
    const on = Boolean(enabled) && !reducedMotion.matches
    this.controls.autoRotate = on
    this.controls.autoRotateSpeed = 3
    return on
  }

  _tick() {
    const dt = this._clock.getDelta()
    if (this._tween) this._stepTween(dt)
    this.penTrace.tick(dt, {
      reducedMotion: reducedMotion.matches,
      suppressed: Boolean(this.differenceMap || this.stretchMap || this.photoComparison),
    })
    this.controls.update(dt)
    this._render()
    this.onRender()
  }

  renderNextFrame() {
    return new Promise((resolve, reject) => requestAnimationFrame(() => {
      try {
        this._resize()
        this._tick()
        resolve()
      } catch (error) {
        reject(error)
      }
    }))
  }

  _render() {
    const { renderer, height } = this
    if (this.photoComparison) {
      const { scene, camera } = this.photoComparison
      renderer.setScissorTest(false)
      renderer.render(scene, camera)
      return
    }
    const afterVisible = this.model?.visible
    const compare = this.layout !== 'single'
    renderer.setScissorTest(compare)
    for (const pass of this.comparisonPasses()) {
      if (!pass.clipWidth) continue
      if (this.model) this.model.visible = afterVisible && !pass.before
      if (this.beforeModel) this.beforeModel.visible = afterVisible && pass.before
      this.onComparisonPass(pass)
      renderer.setViewport(pass.x, 0, pass.width, height)
      if (compare) renderer.setScissor(pass.clipX, 0, pass.clipWidth, height)
      const overlay = this.differenceMap ?? this.stretchMap
      if (!pass.before && overlay) {
        overlay.render(() => renderer.render(this.scene, this.camera))
      } else {
        renderer.render(this.scene, this.camera)
      }
    }
    if (this.beforeModel) this.beforeModel.visible = false
    if (this.model) this.model.visible = afterVisible
  }

  // ---------- Model yükleme ----------

  async loadGLB(urlOrFile) {
    const loader = new GLTFLoader()
    let gltf
    if (urlOrFile instanceof File) {
      const buf = await urlOrFile.arrayBuffer()
      gltf = await loader.parseAsync(buf, '')
    } else {
      gltf = await loader.loadAsync(urlOrFile)
    }
    this._setModel(gltf.scene)
    return this.info()
  }

  loadPlaceholder() {
    // Burun ve kafa aynı yüzeyi paylaşır, böylece burun çevresi de deforme olur.
    const group = new THREE.Group()
    const skin = new THREE.MeshStandardMaterial({ color: 0xe0b9a0, roughness: 0.85 })
    const geometry = new THREE.SphereGeometry(0.09, 192, 144)
    geometry.scale(0.85, 1.1, 0.95)
    const positions = geometry.getAttribute('position')
    for (let i = 0; i < positions.count; i++) {
      const x = Math.abs(positions.getX(i)) < 1e-8 ? 0 : positions.getX(i)
      const y = positions.getY(i)
      const z = positions.getZ(i)
      if (z <= 0) continue
      const tip = 0.029 * Math.exp(-((x / 0.013) ** 2 + (y / 0.012) ** 2))
      const bridge = 0.021 * Math.exp(-((x / 0.013) ** 2 + ((y - 0.022) / 0.019) ** 2))
      const wing = 0.021 * Math.exp(-(((Math.abs(x) - 0.015) / 0.009) ** 2 + ((y + 0.008) / 0.010) ** 2))
      positions.setXYZ(i, x, y, z + tip + bridge + wing)
    }
    geometry.computeVertexNormals()
    const head = new THREE.Mesh(geometry, skin)
    head.userData.proceduralPlaceholder = true
    const eyeMat = new THREE.MeshStandardMaterial({ color: 0x333333 })
    for (const s of [-1, 1]) {
      const eye = new THREE.Mesh(new THREE.SphereGeometry(0.008, 16, 16), eyeMat)
      eye.position.set(0.03 * s, 0.025, 0.075)
      group.add(eye)
    }
    group.add(head)
    group.name = 'placeholder'
    this._setModel(group)
    return this.info()
  }

  clearModel() {
    this._removeModel()
    this.onChange()
  }

  _removeModel(nextModel = null) {
    this.clearPhotoComparison()
    this.setDifferenceMap(false)
    this.setStretchMap(false)
    this.penTrace.detach()
    this.model?.removeFromParent()
    this.beforeModel?.removeFromParent()
    disposeModels([this.model, this.beforeModel], [nextModel])
    this.model = null
    this.beforeModel = null
    this.headMesh = null
    this.beforeHeadMesh = null
    this.noseDeformer = null
  }

  _setModel(obj) {
    this._removeModel(obj)
    this.model = obj
    this.scene.add(obj)

    // Kafanın ana mesh'i = en çok vertex'e sahip mesh
    this.headMesh = null
    let headIndex = -1
    let meshIndex = 0
    obj.traverse((o) => {
      if (o.isMesh) {
        if (o.material && 'roughness' in o.material) {
          o.material.roughness = Math.max(o.material.roughness ?? 0.85, 0.8)
          o.material.metalness = 0
        }
        const n = o.geometry.attributes.position.count
        if (!this.headMesh || n > this.headMesh.geometry.attributes.position.count) {
          this.headMesh = o
          headIndex = meshIndex
        }
        meshIndex++
      }
    })
    this.beforeModel = clone(obj)
    this.beforeHeadMesh = null
    meshIndex = 0
    this.beforeModel.traverse(o => {
      if (!o.isMesh) return
      o.geometry = o.geometry.clone()
      if (meshIndex++ === headIndex) this.beforeHeadMesh = o
    })
    this.beforeModel.visible = false
    this.scene.add(this.beforeModel)
    this.penTrace.attach(this.headMesh)

    // Merkez ve boyut: kameralar modelin etrafında döner
    const box = new THREE.Box3().setFromObject(obj)
    const sphere = box.getBoundingSphere(new THREE.Sphere())
    this.center.copy(sphere.center)
    this.radius = sphere.radius || 0.12
    this.frameTarget.copy(this.center)
    if (!box.isEmpty()) this.frameTarget.z = box.max.z - 0.01
    this.frameRadius = 0.075
    this._updateCameraLimits()
    this.setView('front', false)
    this.onChange()
  }

  info() {
    const pos = this.headMesh?.geometry.attributes.position
    return {
      name: this.model?.name || 'model',
      vertexCount: pos ? pos.count : 0,
      hasUV: !!this.headMesh?.geometry.attributes.uv,
      hasTexture: !!this.headMesh?.material?.map,
      sizeMm: Math.round(this.radius * 2 * 1000),
    }
  }

  // ---------- 6 standart görünüm ----------

  setFraming(target, radius, view = this.currentView, animate = true) {
    this.frameTarget.copy(target)
    this.frameRadius = radius
    this._updateCameraLimits()
    this.setView(view, animate)
  }

  _fitDistance() {
    return fitDistance(this.camera, this.frameRadius)
  }

  _updateCameraLimits() {
    const fitDistance = this._fitDistance()
    this.controls.minDistance = this.frameRadius * 0.65
    this.controls.maxDistance = Math.max(this.radius * 8, fitDistance * 2)
    this.camera.far = Math.max(10, this.controls.maxDistance + this.radius * 2)
    this.camera.updateProjectionMatrix()
  }

  viewPosition(name) {
    return standardViewPosition(name, this.camera, this.frameTarget, this.frameRadius)
  }

  setView(name, animate = true) {
    if (!VIEWS[name]) return
    this.currentView = name
    const to = this.viewPosition(name)
    if (!animate) {
      this.camera.position.copy(to)
      this.camera.up.set(0, 1, 0)
      this.controls.target.copy(this.frameTarget)
      this._tween = null
      return
    }
    // Küresel yörüngede yumuşak geçiş (düz çizgi yerine kafanın etrafından döner)
    const from = this.camera.position.clone().sub(this.controls.target)
    const toRel = to.clone().sub(this.frameTarget)
    this._tween = {
      t: 0, dur: 0.6,
      fromTarget: this.controls.target.clone(),
      toTarget: this.frameTarget.clone(),
      from: new THREE.Spherical().setFromVector3(from),
      to: new THREE.Spherical().setFromVector3(toRel),
    }
    // En kısa yoldan dönsün
    let d = this._tween.to.theta - this._tween.from.theta
    if (d > Math.PI) this._tween.to.theta -= 2 * Math.PI
    if (d < -Math.PI) this._tween.to.theta += 2 * Math.PI
  }

  _stepTween(dt) {
    const tw = this._tween
    tw.t = Math.min(1, tw.t + dt / tw.dur)
    const k = tw.t < 0.5 ? 4 * tw.t ** 3 : 1 - (-2 * tw.t + 2) ** 3 / 2 // easeInOutCubic
    const s = new THREE.Spherical(
      THREE.MathUtils.lerp(tw.from.radius, tw.to.radius, k),
      THREE.MathUtils.lerp(tw.from.phi, tw.to.phi, k),
      THREE.MathUtils.lerp(tw.from.theta, tw.to.theta, k),
    )
    this.controls.target.lerpVectors(tw.fromTarget, tw.toTarget, k)
    this.camera.position.setFromSpherical(s).add(this.controls.target)
    if (tw.t >= 1) this._tween = null
  }
}
