import './style.css'
import Alpine from 'alpinejs'
import { Vector3 } from 'three'
import { Viewer, VIEWS } from './engine/scene.js'
import { photoAnchorPoints } from './engine/photoCamera.js'
import { NoseDeformer } from './engine/noseTools.js'
import { VertexPicker } from './engine/vertexPicker.js'
import { downloadFile, downloadJson, exportGlb, exportObj, exportTexture, makeChangesDocument } from './modelExport.js'
import { renderPickerLabels } from './pickerLabels.js'
import { MEASUREMENTS, ModelMeasurements } from './engine/measurements.js'
import { MeasurementGuides } from './engine/measurementGuides.js'
import { formatMeasurement, hasDisplayedDifference } from './measurementFormat.js'
import { renderMeasurementLabels } from './measurementLabels.js'
import { check, reconstruct, purge, outputPath } from './api.js'
import { MOCK_API } from './config.js'

let viewer
let picker
let modelMeasurements
let measurementGuides
let pickPointer
let curtainDrag
let staticVertexMap = null
let modelVertexMap = null
let modelAnchors = null
let flameAnchors = null
let noseMask = null

const uploadGroups = [
  { label: 'Zorunlu fotoğraflar', slots: [
    { id: 'front', label: VIEWS.front.label, angle: 0 },
    { id: 'right_45', label: VIEWS.right45.label, angle: 45 },
    { id: 'left_45', label: VIEWS.left45.label, angle: -45 },
  ] },
  { label: 'İsteğe bağlı', slots: [
    { id: 'right_90', label: VIEWS.right90.label, angle: 90 },
    { id: 'left_90', label: VIEWS.left90.label, angle: -90 },
    { id: 'video', label: 'Kısa video (5–10 sn)', video: true },
  ] },
]
const slots = uploadGroups.flatMap(group => group.slots)
const slotIds = slots.map(slot => slot.id)
const layouts = [
  { id: 'split', label: 'Yan yana' },
  { id: 'curtain', label: 'Perde' },
  { id: 'single', label: 'Tek' },
]
const mobileViewport = window.matchMedia('(width < 768px)')
const debugPicker = new URLSearchParams(window.location.search).get('debug') === 'picker'
const photoExtensions = /\.(jpg|jpeg|png|heic|heif|webp)$/i
const videoExtensions = /\.(mp4|mov)$/i
const stageLabels = {
  check: 'Girdi ve kalite kontrolü',
  landmarks: 'Yüz noktaları',
  geometry: 'Geometri',
  fit: 'Model uyarlama',
  nose: 'Burun uyarlama',
  texture: 'Doku',
  export: 'Dışa aktarma',
  reconstruction: 'Model oluşturma',
  total: 'Toplam',
}

function warningsList(warnings) {
  return Array.isArray(warnings) ? warnings.filter(warning => typeof warning === 'string' && warning) : []
}

async function makePreview(file, video) {
  if (video) return { url: null, warning: null }
  const url = URL.createObjectURL(file)
  const image = new Image()
  image.src = url
  try {
    await image.decode()
    const warning = Math.min(image.naturalWidth, image.naturalHeight) < 600
      ? 'Fotoğraf çok küçük, daha yüksek çözünürlüklü bir fotoğraf seçin.' : null
    return { url, warning }
  } catch {
    URL.revokeObjectURL(url)
    return { url: null, warning: null }
  }
}

function isVertexMap(map) {
  return Array.isArray(map) && map.every(id => Number.isInteger(id) && id >= 0 && id < 5023)
}

async function loadOptionalJson(path) {
  try {
    const response = await fetch(path, { headers: { Accept: 'application/json' } })
    if (response.status === 404) return null
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    return await response.json()
  } catch (error) {
    console.warn(`${path} okunamadı.`, error)
    return null
  }
}

Alpine.data('app', () => ({
  screen: 'upload',
  uploadGroups,
  slots,
  acceptFiles: '.jpg,.jpeg,.png,.heic,.heif,.webp,.mp4,.mov',
  uploads: {},
  unassigned: [],
  nextUploadId: 0,
  checking: false,
  swapFrom: null,
  uploadWarnings: [],
  uploadError: '',
  generating: false,
  progressLabel: '',
  clockStarted: null,
  clockTimer: null,
  elapsed: 0,
  modelTime: null,
  stageTimes: [],
  modelWarnings: [],
  modelId: null,
  exportModelId: '',
  paftaModelId: null,
  exporting: false,
  exportError: '',
  deleting: false,
  deleteNotice: '',
  deleteError: '',
  views: VIEWS,
  layouts,
  mobileViewport: mobileViewport.matches,
  layout: mobileViewport.matches ? 'curtain' : 'split',
  layoutChosen: false,
  photoCameras: {},
  photoActive: false,
  photoSlot: '',
  photoOpacity: 50,
  photoWireframe: false,
  photoShowAnchors: true,
  photoPoints: [],
  photoMessage: '',
  photoRequest: 0,
  differenceMapOn: false,
  measurementsVisible: false,
  measurementRows: MEASUREMENTS,
  measurementValues: { before: {}, after: {} },
  formatMeasurement,
  hasDisplayedDifference,
  curtainPosition: 0.5,
  framing: 'face',
  autoCamera: true,
  currentView: 'front',
  status: 'Hazırlanıyor…',
  info: { name: '-', vertexCount: 0, hasUV: false, hasTexture: false, sizeMm: 0 },
  dragging: false,
  noseConfig: null,
  noseError: '',
  noseValues: {},
  selectedTool: null,
  noseHistory: [{}],
  historyIndex: 0,
  verification: [],
  debugPicker,
  pickedVertex: null,
  pickerAnchor: '',
  pickerAnchorNames: [],

  get canGenerate() {
    return !this.generating && !this.checking && !this.unassigned.length &&
      this.uploadGroups[0].slots.every(slot => this.uploads[slot.id])
  },
  get photoViews() { return slots.filter(({ id, video }) => !video && this.photoCameras[id]) },
  get viewLabel() { return VIEWS[this.currentView]?.label ?? '' },
  get hasNoseChanges() { return Object.values(this.noseValues).some(value => value !== 0) },
  get canUndoNose() { return this.historyIndex > 0 },
  get canRedoNose() { return this.historyIndex + 1 < this.noseHistory.length },
  get noseGroups() {
    const tools = this.noseConfig?.tools ?? []
    return [
      { id: 'temel', label: 'Temel', tools: tools.filter(tool => tool.level === 'temel') },
      { id: 'ek', label: 'Ek', tools: tools.filter(tool => tool.level === 'ek') },
    ].filter(group => group.tools.length)
  },

  init() {
    this.loadNoseConfig()
    mobileViewport.addEventListener('change', event => {
      this.mobileViewport = event.matches
      if (this.layoutChosen) return
      this.layout = event.matches ? 'curtain' : 'split'
      viewer?.setLayout(this.layout)
    })
  },

  ensureViewer() {
    if (viewer) return
    viewer = new Viewer(document.getElementById('viewer'))
    viewer.setLayout(this.layout)
    window.viewer = viewer // tarayıcı konsolundan test için
    let drawPickerLabels = () => {}
    if (this.debugPicker) {
      picker = new VertexPicker(viewer)
      drawPickerLabels = renderPickerLabels(viewer, picker, document.getElementById('picker-labels'))
    }
    measurementGuides = new MeasurementGuides(viewer.scene)
    const drawMeasurementLabels = renderMeasurementLabels(viewer, measurementGuides, document.getElementById('measurement-labels'), this)
    const onComparisonPass = viewer.onComparisonPass
    viewer.onComparisonPass = pass => {
      onComparisonPass(pass)
      measurementGuides.show(pass, viewer.camera, this.measurementsVisible)
    }
    viewer.onRender = () => {
      drawPickerLabels()
      drawMeasurementLabels()
    }
    viewer.onChange = () => {
      this.info = viewer.info()
      this.currentView = viewer.currentView
      this.differenceMapOn = false
      this.exportError = ''
      this.initNose()
    }
  },

  startClock() {
    if (this.clockStarted !== null) return
    this.clockStarted = performance.now()
    this.clockTimer = setInterval(() => {
      this.elapsed = (performance.now() - this.clockStarted) / 1000
    }, 100)
  },

  stopClock() {
    clearInterval(this.clockTimer)
    this.clockTimer = null
    this.clockStarted = null
  },

  async addUploads(fileList) {
    if (!fileList?.length || this.generating || this.checking) return
    this.startClock()
    this.checking = true
    this.uploadError = ''
    this.uploadWarnings = []
    const available = slotIds.filter(id => id !== 'video' && !this.uploads[id])
    let photoIndex = 0
    const incoming = Array.from(fileList, file => {
      const video = videoExtensions.test(file.name)
      const preferred = !video && photoExtensions.test(file.name) ? slotIds.indexOf(available[photoIndex++]) : -1
      return { file, video, preferred }
    })
    try {
      const results = await Promise.allSettled(incoming.map(async ({ file, video, preferred }) => {
        if (!video && !photoExtensions.test(file.name)) throw new Error('Desteklenen bir fotoğraf veya video seçin.')
        if (video && file.size > 30_000_000) throw new Error('Video 30 MB’tan büyük. Daha küçük bir video seçin.')
        const guess = await check(file, Math.max(0, preferred))
        const { url, warning } = await makePreview(file, video)
        const warnings = warningsList(guess.warnings)
        if (warning) warnings.push(warning)
        return { id: this.nextUploadId++, file, video, url, warnings, guessedSlot: guess.slot }
      }))
      for (const [index, result] of results.entries()) {
        if (result.status === 'rejected') {
          this.uploadWarnings.push({ name: incoming[index].file.name, message: result.reason.message })
          continue
        }
        const entry = result.value
        const slot = entry.guessedSlot
        if (this.compatibleSlot(entry, slot) && !this.uploads[slot]) this.uploads[slot] = entry
        else this.unassigned.push(entry)
      }
    } finally {
      this.checking = false
    }
  },

  compatibleSlot(entry, id) {
    return slotIds.includes(id) && entry.video === (id === 'video')
  },

  swapUpload(target) {
    const from = this.swapFrom
    const entry = this.uploads[from]
    if (!entry || !this.compatibleSlot(entry, target)) return
    if (from !== target) {
      const previous = this.uploads[target]
      this.uploads[target] = entry
      if (previous) this.uploads[from] = previous
      else delete this.uploads[from]
    }
    this.swapFrom = null
  },

  assignUpload(entry, target) {
    if (!this.compatibleSlot(entry, target)) return
    const previous = this.uploads[target]
    this.uploads[target] = entry
    this.unassigned = this.unassigned.filter(item => item.id !== entry.id)
    if (previous) this.unassigned.push(previous)
  },

  removeUpload(id) {
    if (this.generating) return
    if (this.uploads[id]?.url) URL.revokeObjectURL(this.uploads[id].url)
    delete this.uploads[id]
    this.swapFrom = null
  },

  removeUnassigned(entry) {
    if (entry.url) URL.revokeObjectURL(entry.url)
    this.unassigned = this.unassigned.filter(item => item.id !== entry.id)
  },

  onUploadFile(event) {
    this.addUploads(event.target.files)
    event.target.value = ''
  },

  async generate(template = false) {
    if (this.generating || this.checking || (!template && !this.canGenerate)) return
    this.generating = true
    this.uploadError = ''
    this.progressLabel = '3D model oluşturuluyor'
    try {
      this.ensureViewer()
      const assigned = Object.entries(this.uploads)
      const files = assigned.map(([, entry]) => entry.file)
      const manualSlots = assigned.some(([slot, entry]) => slot !== entry.guessedSlot)
        ? Object.fromEntries(assigned.map(([slot], index) => [index, slot])) : undefined
      const result = template ? null : await reconstruct(files, manualSlots)
      this.progressLabel = 'Model ve ölçümler yükleniyor'
      modelVertexMap = null
      const metadataUrl = result && !MOCK_API
        ? result.model_json_url ?? `/outputs/${encodeURIComponent(result.model_id)}/model.json`
        : null
      const metadata = metadataUrl ? await loadOptionalJson(outputPath(metadataUrl)) : null
      modelAnchors = metadata?.anchors ?? result?.anchors ?? null
      const mapUrl = metadata?.vertex_map_url ?? result?.vertex_map_url
      if (mapUrl) {
        modelVertexMap = await loadOptionalJson(outputPath(mapUrl))
        if (!isVertexMap(modelVertexMap)) throw new Error('Modelin vertex eşlemesi yüklenemedi. Lütfen tekrar deneyin.')
      }
      try {
        const modelUrl = result && !MOCK_API ? outputPath(result.model_url) : result?.model_url ?? '/flame_base.glb'
        await viewer.loadGLB(modelUrl)
        if (!viewer.headMesh) throw new Error('Model mesh’i bulunamadı.')
        this.status = template ? 'FLAME şablonu yüklendi' : 'Model yüklendi'
      } catch (error) {
        if (!template && !MOCK_API) throw new Error('3D model açılamadı. Lütfen tekrar deneyin.', { cause: error })
        viewer.loadPlaceholder()
        this.status = 'Geçici kafa gösteriliyor'
      }
      if (modelVertexMap && modelVertexMap.length !== viewer.headMesh.geometry.getAttribute('position').count) {
        throw new Error('Model ve vertex eşlemesi uyuşmuyor. Lütfen tekrar deneyin.')
      }
      this.photoSlot = ''
      this.photoCameras = metadata?.cameras ?? {}
      this.screen = 'editor'
      await this.$nextTick()
      await viewer.renderNextFrame()
      this.modelTime = result && this.clockStarted !== null ? (performance.now() - this.clockStarted) / 1000 : null
      this.stopClock()
      this.stageTimes = Object.entries(result?.stage_times ?? {})
        .filter(([, seconds]) => Number.isFinite(seconds))
        .map(([stage, seconds]) => ({ stage, label: stageLabels[stage] ?? stage, seconds }))
      this.modelWarnings = warningsList(result?.warnings)
      if (result?.model_json_url && !metadata) this.modelWarnings.push('Model ölçümleri okunamadı. Varsayılan çapalar kullanılabilir.')
      this.modelId = result?.model_id ?? null
      this.exportModelId = result?.model_id ?? viewer.model.name ?? 'model'
      this.paftaModelId = MOCK_API || template ? null : this.modelId
    } catch (error) {
      this.screen = 'upload'
      this.uploadError = error.message || '3D model oluşturulamadı. Lütfen tekrar deneyin.'
    } finally {
      this.generating = false
    }
  },

  newPhotos() {
    if (this.generating || this.deleting) return
    this.closePhotoComparison()
    this.photoSlot = ''
    this.photoCameras = {}
    for (const id of Object.keys(this.uploads)) this.removeUpload(id)
    for (const entry of this.unassigned) this.removeUnassigned(entry)
    this.stopClock()
    this.elapsed = 0
    this.uploadWarnings = []
    this.uploadError = ''
    this.modelTime = null
    this.stageTimes = []
    this.modelWarnings = []
    this.modelId = null
    this.exportModelId = ''
    this.paftaModelId = null
    this.deleteNotice = ''
    this.deleteError = ''
    this.screen = 'upload'
  },

  async deleteData() {
    if (!this.modelId || this.deleting) return
    this.deleting = true
    this.deleteError = ''
    try {
      await purge()
      this.modelId = null
      this.deleteNotice = 'Fotoğraflar ve model sunucudan silindi.'
    } catch (error) {
      this.deleteError = error.message
    } finally {
      this.deleting = false
    }
  },

  async loadNoseConfig() {
    try {
      const [response, map, mask, anchors] = await Promise.all([
        fetch('/nose_tools.json'),
        loadOptionalJson('/vertex_map.json'),
        loadOptionalJson('/nose_mask.json'),
        loadOptionalJson('/flame_anchors.json'),
      ])
      flameAnchors = anchors
      if (isVertexMap(map)) {
        staticVertexMap = map
      } else if (map !== null) {
        console.warn('vertex_map.json geçersiz, vertex kimlikleri birebir kullanılacak.')
      }
      if (Array.isArray(mask?.vertex_ids) && Array.isArray(mask.weights) &&
          mask.vertex_ids.length === mask.weights.length &&
          mask.vertex_ids.every(id => Number.isInteger(id) && id >= 0 && id < 5023) &&
          mask.weights.every(weight => Number.isFinite(weight) && weight >= 0 && weight <= 1)) {
        noseMask = mask
      } else {
        console.warn('nose_mask.json bulunamadı veya geçersiz, yüz kilidi uygulanmayacak.')
      }
      if (!response.ok) throw new Error(response.statusText)
      this.noseConfig = await response.json()
      if (viewer?.headMesh) this.initNose()
    } catch (error) {
      console.error(error)
      this.noseError = 'Burun araçları yüklenemedi.'
    }
  },

  initNose() {
    this.selectedTool = null
    this.noseValues = {}
    this.noseHistory = [{}]
    this.historyIndex = 0
    this.verification = []
    const head = viewer.headMesh
    const vertexMap = modelVertexMap ?? staticVertexMap
    const map = head && vertexMap?.length === head.geometry.getAttribute('position').count ? vertexMap : null
    viewer.noseDeformer = this.noseConfig && head
      ? new NoseDeformer(head, Alpine.raw(this.noseConfig), map, noseMask, modelAnchors, flameAnchors)
      : null
    modelMeasurements = viewer.noseDeformer && viewer.beforeHeadMesh
      ? new ModelMeasurements(viewer.beforeHeadMesh, head, viewer.noseDeformer)
      : null
    this.refreshMeasurements()
    this.setFraming(this.framing, this.currentView, false)
    if (picker) {
      picker.setModel(viewer.noseDeformer, flameAnchors)
      this.pickedVertex = null
      this.pickerAnchor = ''
      this.pickerAnchorNames = [...new Set([
        ...Object.keys(flameAnchors?.anchors ?? {}),
        ...Object.keys(this.noseConfig?.fallback_anchors ?? {}),
        ...Object.keys(viewer.noseDeformer?.anchors ?? {}),
      ])]
    }
  },

  selectNoseTool(tool) {
    if (this.selectedTool === tool.id) return
    this.selectedTool = tool.id
    if (!this.autoCamera) return
    const view = tool.ref_view ?? tool.ref_views?.[0]
    if (view) this.setFraming(this.framing, view)
  },

  formatNoseValue(tool) {
    const value = this.noseValues[tool.id] ?? 0
    const sign = value < 0 ? '−' : value > 0 ? '+' : ''
    const unit = tool.unit === '°' || tool.unit === '%' ? tool.unit : ` ${tool.unit}`
    return `${sign}${Math.abs(value).toFixed(1)}${unit}`
  },

  updateNose(tool, value) {
    this.selectNoseTool(tool)
    this.noseValues[tool.id] = value
    viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))
    this.refreshMeasurements()
  },

  commitNose() {
    const last = this.noseHistory[this.historyIndex]
    if (Object.keys({ ...last, ...this.noseValues }).some(id =>
      (last[id] ?? 0) !== (this.noseValues[id] ?? 0)
    )) {
      this.noseHistory.splice(this.historyIndex + 1, Infinity, { ...this.noseValues })
      this.historyIndex++
    }
  },

  undoNose() {
    if (this.canUndoNose) this.restoreNose(this.historyIndex - 1)
  },

  redoNose() {
    if (this.canRedoNose) this.restoreNose(this.historyIndex + 1)
  },

  restoreNose(index) {
    this.historyIndex = index
    this.noseValues = { ...this.noseHistory[index] }
    viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))
    this.refreshMeasurements()
  },

  resetNose() {
    if (!this.hasNoseChanges) return
    this.noseValues = {}
    viewer.noseDeformer?.reset()
    this.refreshMeasurements()
    this.commitNose()
  },

  verifyNose() {
    const tools = this.noseConfig?.tools ?? []
    const results = viewer.noseDeformer?.verify() ?? []
    this.verification = results.map(result => ({
      ...result,
      name: tools.find(tool => tool.id === result.tool_id)?.name ?? result.tool_id,
      unit: result.unit ?? tools.find(tool => tool.id === result.tool_id)?.unit ?? '',
    }))
  },

  setView(key) {
    viewer.setView(key)
    this.currentView = key
  },

  setFraming(level, view = this.currentView, animate = true) {
    this.framing = level
    viewer.setFraming(this.framingTarget(level), level === 'nose' ? 0.035 : 0.075, view, animate)
    this.currentView = viewer.currentView
  },

  framingTarget(level) {
    const deformer = viewer.noseDeformer
    const anchors = deformer?.anchors
    const tip = anchors?.pronasale ?? deformer?.noseTip
    const target = new Vector3()
    if (!tip) {
      target.copy(viewer.frameTarget)
    } else {
      const tool = deformer.tools.find(item => item.id === this.selectedTool)
      const points = level === 'nose' ? tool?.anchors : anchors.nasion && anchors.subnasale ? [anchors.nasion, anchors.subnasale] : null
      if (points?.length) {
        for (const point of points) target.add(new Vector3(...point))
        target.divideScalar(points.length)
      } else {
        target.fromArray(tip)
        if (level === 'face') target.z -= 0.01
      }
      viewer.headMesh.localToWorld(target)
    }
    return target
  },

  refreshMeasurements() {
    const snapshot = modelMeasurements?.read()
    this.measurementValues = { before: snapshot?.before.values ?? {}, after: snapshot?.after.values ?? {} }
    if (this.measurementsVisible) measurementGuides.update(snapshot)
  },

  toggleMeasurements() {
    this.measurementsVisible = !this.measurementsVisible
    if (this.measurementsVisible) this.refreshMeasurements()
  },

  measurementDifference(id) {
    const before = this.measurementValues.before[id]
    const after = this.measurementValues.after[id]
    return Number.isFinite(before) && Number.isFinite(after) ? after - before : null
  },

  async openPhotoComparison(slot = this.photoViews[0]?.id) {
    const camera = Alpine.raw(this.photoCameras[slot])
    if (!camera) return
    const request = ++this.photoRequest
    this.photoSlot = slot
    this.photoActive = true
    this.photoPoints = []
    this.photoMessage = 'Fotoğraf açılıyor…'
    viewer.clearPhotoComparison()

    const canvas = this.$refs.comparisonPhoto
    canvas.width = 0
    canvas.height = 0
    let bitmap
    try {
      bitmap = await createImageBitmap(this.uploads[slot]?.file, { imageOrientation: 'from-image' })
      if (request !== this.photoRequest) return
      canvas.width = camera.width
      canvas.height = camera.height
      canvas.getContext('2d').drawImage(bitmap, 0, 0, camera.width, camera.height)
      viewer.setPhotoComparison(this.$refs.photoStage, camera)
      viewer.setPhotoWireframe(this.photoWireframe)
      this.photoPoints = photoAnchorPoints(camera, modelAnchors)
      this.photoMessage = ''
    } catch {
      if (request === this.photoRequest) this.photoMessage = 'Bu fotoğraf tarayıcıda gösterilemiyor.'
    } finally {
      bitmap?.close()
    }
  },

  closePhotoComparison() {
    if (!this.photoActive) return
    this.photoRequest++
    this.photoActive = false
    this.photoPoints = []
    this.photoMessage = ''
    viewer.clearPhotoComparison()
    this.$refs.comparisonPhoto.width = 0
    this.$refs.comparisonPhoto.height = 0
  },

  setPhotoWireframe(enabled) {
    this.photoWireframe = enabled
    viewer.setPhotoWireframe(enabled)
  },

  setLayout(layout) {
    this.closePhotoComparison()
    this.layoutChosen = true
    viewer.setLayout(layout)
    this.layout = viewer.layout
  },

  toggleDifferenceMap() {
    this.differenceMapOn = viewer.setDifferenceMap(!this.differenceMapOn)
  },

  setCurtain(fraction) {
    viewer.setCurtainPosition(fraction)
    this.curtainPosition = viewer.curtainPosition
  },

  startCurtain(event) {
    if (curtainDrag || event.button !== 0) return
    const handle = event.currentTarget
    handle.setPointerCapture(event.pointerId)
    curtainDrag = {
      id: event.pointerId,
      enabled: viewer.controls.enabled,
      startX: event.clientX,
      position: this.curtainPosition,
    }
    viewer.controls.enabled = false
  },

  moveCurtain(event) {
    if (curtainDrag?.id !== event.pointerId) return
    const { width } = viewer.container.getBoundingClientRect()
    if (width) this.setCurtain(curtainDrag.position + (event.clientX - curtainDrag.startX) / width)
  },

  stopCurtain(event) {
    if (curtainDrag?.id !== event.pointerId) return
    viewer.controls.enabled = curtainDrag.enabled
    curtainDrag = null
  },

  stepCurtain(event) {
    const positions = { ArrowLeft: this.curtainPosition - 0.03, ArrowRight: this.curtainPosition + 0.03, Home: 0, End: 1 }
    if (!Object.hasOwn(positions, event.key)) return
    event.preventDefault()
    this.setCurtain(positions[event.key])
  },

  startPick(event) {
    if (this.photoActive || !picker || event.target !== viewer.renderer.domElement || !event.isPrimary || event.button !== 0) return
    pickPointer = { id: event.pointerId, x: event.clientX, y: event.clientY }
  },

  movePick(event) {
    if (pickPointer?.id !== event.pointerId) return
    if (Math.hypot(event.clientX - pickPointer.x, event.clientY - pickPointer.y) > 5) pickPointer = null
  },

  cancelPick(event) {
    if (pickPointer?.id === event.pointerId) pickPointer = null
  },

  finishPick(event) {
    if (pickPointer?.id !== event.pointerId) return
    this.movePick(event)
    if (pickPointer) this.pickedVertex = picker.pick(event.clientX, event.clientY) ?? this.pickedVertex
    pickPointer = null
  },

  assignPickerAnchor() {
    picker?.assign(this.pickerAnchor)
  },

  exportPickerAnchors() {
    if (picker?.anchorFile) downloadJson('flame_anchors.json', picker.anchorFile)
  },

  async exportModel(format) {
    if (this.exporting || this.generating || !viewer?.model) return
    const id = this.exportModelId || 'model'
    const filename = String(id).replace(/[^\p{L}\p{N}_.-]/gu, '-')
    this.exporting = true
    this.exportError = ''
    try {
      if (format === 'changes') {
        this.refreshMeasurements()
        downloadJson(`${filename}-degisiklikler.json`, makeChangesDocument(id,
          viewer.noseDeformer?.getChanges() ?? {}, new Date(), Alpine.raw(this.measurementValues)))
      } else if (format === 'sheet-png' || format === 'sheet-pdf') {
        const { createPafta, encodePafta } = await import('./pafta.js')
        this.refreshMeasurements()
        const extension = format === 'sheet-pdf' ? 'pdf' : 'png'
        const sheet = createPafta({
          modelId: this.paftaModelId, before: viewer.beforeModel, after: viewer.model, target: this.framingTarget('face'),
          changes: viewer.noseDeformer?.getChanges() ?? {}, measurements: Alpine.raw(this.measurementValues),
        })
        const file = await encodePafta(sheet, extension)
        downloadFile(`${filename}-pafta.${extension}`, file, file.type)
      } else if (format === 'obj') {
        const obj = await exportObj(viewer.model)
        const png = await exportTexture(viewer.headMesh)
        downloadFile(`${filename}-duzenlenmis.obj`, obj, 'text/plain')
        if (png) downloadFile(`${filename}-texture.png`, png, 'image/png')
      } else {
        const original = format === 'original'
        const glb = await exportGlb(original ? viewer.beforeModel : viewer.model)
        downloadFile(`${filename}-${original ? 'orijinal' : 'duzenlenmis'}.glb`, glb, 'model/gltf-binary')
      }
    } catch (error) {
      console.error(error)
      this.exportError = 'Dosya dışa aktarılamadı. Lütfen tekrar deneyin.'
    } finally {
      this.exporting = false
    }
  },

  async loadFile(file) {
    if (!file) return
    this.status = `${file.name} yükleniyor…`
    try {
      modelVertexMap = null
      modelAnchors = null
      await viewer.loadGLB(file)
      this.closePhotoComparison()
      this.photoSlot = ''
      this.photoCameras = {}
      this.info = { ...viewer.info(), name: file.name }
      this.exportModelId = file.name.replace(/\.[^.]+$/, '')
      this.paftaModelId = null
      this.currentView = 'front'
      this.status = `${file.name} yüklendi`
    } catch (e) {
      console.error(e)
      this.status = 'Dosya açılamadı (geçerli bir GLB mi?)'
    }
  },

  onFile(e) { this.loadFile(e.target.files[0]); e.target.value = '' },
  onDrop(e) { this.dragging = false; this.loadFile(e.dataTransfer.files[0]) },
}))

window.Alpine = Alpine
Alpine.start()

// Klavye kısayolları: 1-6 standart görünümler
const keys = Object.keys(VIEWS)
window.addEventListener('keydown', (e) => {
  const app = Alpine.$data(document.querySelector('[x-data]'))
  if (app.screen !== 'editor' || e.defaultPrevented) return
  const target = e.target
  const writing = target.isContentEditable || target.matches?.('textarea, select, input:not([type="range"])')
  if (writing) return
  if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'z') {
    e.preventDefault()
    if (e.shiftKey) app.redoNose()
    else app.undoNose()
    return
  }
  const i = Number(e.key) - 1
  if (!e.ctrlKey && !e.metaKey && !e.altKey && i >= 0 && i < keys.length && target.tagName !== 'INPUT') app.setView(keys[i])
})
