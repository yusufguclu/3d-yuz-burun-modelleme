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
  single: { columns: 1 },
}

export class Viewer {
  constructor(container) {
    this.container = container
    this.model = null          // yüklenen kafa (THREE.Object3D)
    this.beforeModel = null
    this.layout = 'split'
    this.headMesh = null       // kafanın ana mesh'i (deformasyon bunun üzerinde yapılacak)
    this.center = new THREE.Vector3()
    this.radius = 0.12         // kafa yarıçapı (metre), model yüklenince güncellenir
    this.onChange = () => {}   // UI'a durum bildirmek için

    // Renderer
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    this.renderer.toneMapping = THREE.NoToneMapping // ten rengini olduğu gibi göster
    container.appendChild(this.renderer.domElement)

    // Sahne
    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color(0xf3f4f6)

    // Kamera: kafa ~0.2 m, o yüzden near çok küçük
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.005, 10)
    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.1
    this.controls.addEventListener('start', () => { this._tween = null })

    this._setupLights()
    this._tween = null
    this._clock = new THREE.Clock()

    new ResizeObserver(() => this._resize()).observe(container)
    this._resize()
    this.renderer.setAnimationLoop(() => this._tick())
  }

  _setupLights() {
    // Yumuşak stüdyo ışığı: sert gölge yok, ten doğal görünsün
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xd8d0c8, 1.6))
    const key = new THREE.DirectionalLight(0xffffff, 1.2)
    key.position.set(0.6, 0.8, 1.2)
    const fillL = new THREE.DirectionalLight(0xffffff, 0.6)
    fillL.position.set(-1.0, 0.3, 0.8)
    const fillB = new THREE.DirectionalLight(0xffffff, 0.4)
    fillB.position.set(0, -0.8, 1.0)
    // Işıklar kameraya bağlı: model hangi açıdan bakılırsa bakılsın eşit aydınlanır
    this.camera.add(key, fillL, fillB)
    this.scene.add(this.camera)
  }

  _resize() {
    const w = this.container.clientWidth || 1
    const h = this.container.clientHeight || 1
    const oldDistance = this._fitDistance()
    this.width = w
    this.height = h
    this.renderer.setSize(w, h, false)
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

  _tick() {
    const dt = this._clock.getDelta()
    if (this._tween) this._stepTween(dt)
    this.controls.update()
    this._render()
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
    const { renderer, width, height } = this
    const split = this.layout === 'split'
    renderer.setScissorTest(split)
    if (!split) {
      renderer.setViewport(0, 0, width, height)
      renderer.render(this.scene, this.camera)
      return
    }

    const halfWidth = width / 2
    const afterVisible = this.model?.visible
    if (this.model) this.model.visible = false
    if (this.beforeModel) this.beforeModel.visible = afterVisible
    renderer.setViewport(0, 0, halfWidth, height)
    renderer.setScissor(0, 0, halfWidth, height)
    renderer.render(this.scene, this.camera)

    if (this.beforeModel) this.beforeModel.visible = false
    if (this.model) this.model.visible = afterVisible
    renderer.setViewport(halfWidth, 0, halfWidth, height)
    renderer.setScissor(halfWidth, 0, halfWidth, height)
    renderer.render(this.scene, this.camera)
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

  _setModel(obj) {
    if (this.model) this.scene.remove(this.model)
    if (this.beforeModel) {
      this.scene.remove(this.beforeModel)
      this.beforeModel.traverse(o => { if (o.isMesh) o.geometry.dispose() })
    }
    this.model = obj
    this.scene.add(obj)

    // Kafanın ana mesh'i = en çok vertex'e sahip mesh
    this.headMesh = null
    obj.traverse((o) => {
      if (o.isMesh) {
        if (o.material && 'roughness' in o.material) {
          o.material.roughness = Math.max(o.material.roughness ?? 0.85, 0.8)
          o.material.metalness = 0
        }
        const n = o.geometry.attributes.position.count
        if (!this.headMesh || n > this.headMesh.geometry.attributes.position.count) this.headMesh = o
      }
    })
    this.beforeModel = clone(obj)
    this.beforeModel.traverse(o => { if (o.isMesh) o.geometry = o.geometry.clone() })
    this.beforeModel.visible = false
    this.scene.add(this.beforeModel)

    // Merkez ve boyut: kameralar modelin etrafında döner
    const box = new THREE.Box3().setFromObject(obj)
    const sphere = box.getBoundingSphere(new THREE.Sphere())
    this.center.copy(sphere.center)
    this.radius = sphere.radius || 0.12
    this.controls.target.copy(this.center)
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

  _fitDistance() {
    const verticalHalfFov = THREE.MathUtils.degToRad(this.camera.fov / 2)
    const horizontalHalfFov = Math.atan(Math.tan(verticalHalfFov) * this.camera.aspect)
    return this.radius * 1.15 / Math.sin(Math.min(verticalHalfFov, horizontalHalfFov))
  }

  _updateCameraLimits() {
    const fitDistance = this._fitDistance()
    this.controls.minDistance = this.radius * 1.2
    this.controls.maxDistance = Math.max(this.radius * 8, fitDistance * 2)
    this.camera.far = Math.max(10, this.controls.maxDistance + this.radius * 2)
    this.camera.updateProjectionMatrix()
  }

  viewPosition(name) {
    const v = VIEWS[name]
    const az = THREE.MathUtils.degToRad(v.az) * RIGHT_SIDE_SIGN
    const el = THREE.MathUtils.degToRad(v.el)
    // Kafayı ekrana sığdıracak uzaklık
    const dist = this._fitDistance()
    return new THREE.Vector3(
      Math.sin(az) * Math.cos(el),
      Math.sin(el),
      Math.cos(az) * Math.cos(el),
    ).multiplyScalar(dist).add(this.center)
  }

  setView(name, animate = true) {
    if (!VIEWS[name]) return
    this.currentView = name
    const to = this.viewPosition(name)
    if (!animate) {
      this.camera.position.copy(to)
      this.camera.up.set(0, 1, 0)
      this.controls.target.copy(this.center)
      this._tween = null
      return
    }
    // Küresel yörüngede yumuşak geçiş (düz çizgi yerine kafanın etrafından döner)
    const from = this.camera.position.clone().sub(this.center)
    const toRel = to.clone().sub(this.center)
    this._tween = {
      t: 0, dur: 0.6,
      from: new THREE.Spherical().setFromVector3(from),
      to: new THREE.Spherical().setFromVector3(toRel),
    }
    // En kısa yoldan dönsün
    let d = this._tween.to.theta - this._tween.from.theta
    if (d > Math.PI) this._tween.to.theta -= 2 * Math.PI
    if (d < -Math.PI) this._tween.to.theta += 2 * Math.PI
    this.controls.target.copy(this.center)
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
    this.camera.position.setFromSpherical(s).add(this.center)
    if (tw.t >= 1) this._tween = null
  }
}
