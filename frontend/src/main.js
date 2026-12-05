import './style.css'
import Alpine from 'alpinejs'
import { Viewer, VIEWS } from './engine/scene.js'
import { NoseDeformer } from './engine/noseTools.js'
import { check, reconstruct, purge, outputPath } from './api.js'
import { MOCK_API } from './config.js'

let viewer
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
  deleting: false,
  deleteNotice: '',
  deleteError: '',
  views: VIEWS,
  layout: 'split',
  currentView: 'front',
  status: 'Hazırlanıyor…',
  info: { name: '-', vertexCount: 0, hasUV: false, hasTexture: false, sizeMm: 0 },
  dragging: false,
  noseConfig: null,
  noseError: '',
  noseValues: {},
  selectedTool: null,
  noseHistory: [{}],
  verification: [],

  get canGenerate() {
    return !this.generating && !this.checking && !this.unassigned.length &&
      this.uploadGroups[0].slots.every(slot => this.uploads[slot.id])
  },
  get viewLabel() { return VIEWS[this.currentView]?.label ?? '' },
  get hasNoseChanges() { return Object.values(this.noseValues).some(value => value !== 0) },
  get canUndoNose() { return this.noseHistory.length > 1 },
  get noseGroups() {
    const tools = this.noseConfig?.tools ?? []
    return [
      { id: 'temel', label: 'Temel', tools: tools.filter(tool => tool.level === 'temel') },
      { id: 'ek', label: 'Ek', tools: tools.filter(tool => tool.level === 'ek') },
    ].filter(group => group.tools.length)
  },

  init() {
    this.loadNoseConfig()
  },

  ensureViewer() {
    if (viewer) return
    viewer = new Viewer(document.getElementById('viewer'))
    window.viewer = viewer // tarayıcı konsolundan test için
    viewer.onChange = () => {
      this.info = viewer.info()
      this.currentView = viewer.currentView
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
      const metadata = result?.model_json_url ? await loadOptionalJson(outputPath(result.model_json_url)) : null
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
    } catch (error) {
      this.screen = 'upload'
      this.uploadError = error.message || '3D model oluşturulamadı. Lütfen tekrar deneyin.'
    } finally {
      this.generating = false
    }
  },

  newPhotos() {
    if (this.generating || this.deleting) return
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
    this.verification = []
    const head = viewer.headMesh
    const vertexMap = modelVertexMap ?? staticVertexMap
    const map = head && vertexMap?.length === head.geometry.getAttribute('position').count ? vertexMap : null
    viewer.noseDeformer = this.noseConfig && head
      ? new NoseDeformer(head, Alpine.raw(this.noseConfig), map, noseMask, modelAnchors, flameAnchors)
      : null
  },

  selectNoseTool(tool) {
    this.selectedTool = tool.id
    this.setView(tool.ref_view)
  },

  formatNoseValue(tool) {
    const value = this.noseValues[tool.id] ?? 0
    const sign = value < 0 ? '−' : value > 0 ? '+' : ''
    const unit = tool.unit === '°' || tool.unit === '%' ? tool.unit : ` ${tool.unit}`
    return `${sign}${Math.abs(value).toFixed(1)}${unit}`
  },

  updateNose(tool, value) {
    this.noseValues[tool.id] = value
    viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))
  },

  commitNose() {
    const last = this.noseHistory.at(-1)
    if (Object.keys({ ...last, ...this.noseValues }).some(id =>
      (last[id] ?? 0) !== (this.noseValues[id] ?? 0)
    )) {
      this.noseHistory.push({ ...this.noseValues })
    }
  },

  undoNose() {
    if (!this.canUndoNose) return
    this.noseHistory.pop()
    this.noseValues = { ...this.noseHistory.at(-1) }
    viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))
  },

  resetNose() {
    if (!this.hasNoseChanges) return
    this.noseValues = {}
    viewer.noseDeformer?.reset()
    this.commitNose()
  },

  verifyNose() {
    const tools = this.noseConfig?.tools ?? []
    const results = viewer.noseDeformer?.verify() ?? []
    this.verification = results.map(result => ({
      ...result,
      name: tools.find(tool => tool.id === result.tool_id)?.name ?? result.tool_id,
      unit: tools.find(tool => tool.id === result.tool_id)?.unit ?? '',
    }))
  },

  setView(key) {
    viewer.setView(key)
    this.currentView = key
  },

  setLayout(layout) {
    viewer.setLayout(layout)
    this.layout = viewer.layout
  },

  async loadFile(file) {
    if (!file) return
    this.status = `${file.name} yükleniyor…`
    try {
      modelVertexMap = null
      modelAnchors = null
      await viewer.loadGLB(file)
      this.info = { ...viewer.info(), name: file.name }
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
  const i = Number(e.key) - 1
  if (i >= 0 && i < keys.length && e.target.tagName !== 'INPUT') {
    const app = Alpine.$data(document.querySelector('[x-data]'))
    if (app.screen === 'editor') app.setView(keys[i])
  }
})
