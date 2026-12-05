import './style.css'
import Alpine from 'alpinejs'
import { Viewer, VIEWS } from './engine/scene.js'
import { NoseDeformer } from './engine/noseTools.js'
import { reconstruct, deleteSession } from './api.js'
import { MOCK_API } from './config.js'

let viewer
let staticVertexMap = null
let modelVertexMap = null
let noseMask = null

const uploadGroups = [
  { label: 'Zorunlu fotoğraflar', required: true, slots: [
    { id: 'front', label: VIEWS.front.label, angle: 0 },
    { id: 'right_45', label: VIEWS.right45.label, angle: 45 },
    { id: 'left_45', label: VIEWS.left45.label, angle: -45 },
  ] },
  { label: 'İsteğe bağlı', required: false, slots: [
    { id: 'right_90', label: VIEWS.right90.label, angle: 90 },
    { id: 'left_90', label: VIEWS.left90.label, angle: -90 },
    { id: 'video', label: 'Kısa video (5–10 sn)', video: true },
  ] },
]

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
  uploads: {},
  pendingUploads: {},
  uploadWarnings: {},
  uploadError: '',
  generating: false,
  elapsed: 0,
  modelTime: null,
  serverTime: null,
  sessionId: null,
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

  get canGenerate() {
    return !this.generating && !Object.keys(this.pendingUploads).length &&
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

  async selectUpload(slot, file) {
    if (!file || this.generating) return
    const { id, video } = slot
    const token = Symbol(id)
    this.pendingUploads[id] = token
    delete this.uploadWarnings[id]
    this.uploadError = ''
    let url
    try {
      const validType = video
        ? file.type.startsWith('video/') || (!file.type && /\.(mp4|mov|webm|m4v|ogv)$/i.test(file.name))
        : file.type.startsWith('image/') || (!file.type && /\.(jpe?g|png|webp|avif|heic|heif|gif|bmp)$/i.test(file.name))
      if (!validType) throw new Error(video ? 'Bir video dosyası seçin.' : 'Bir fotoğraf dosyası seçin.')
      if (video && file.size > 30_000_000) throw new Error('Video 30 MB’tan büyük. Daha küçük bir video seçin.')
      url = URL.createObjectURL(file)
      if (!video) {
        const image = new Image()
        image.src = url
        await image.decode().catch(() => { throw new Error('Fotoğraf açılamadı. Başka bir fotoğraf seçin.') })
        if (Math.min(image.naturalWidth, image.naturalHeight) < 600) {
          throw new Error('Fotoğraf çok küçük, daha yüksek çözünürlüklü bir fotoğraf seçin.')
        }
      }
      if (this.pendingUploads[id] !== token) return
      if (this.uploads[id]) URL.revokeObjectURL(this.uploads[id].url)
      this.uploads[id] = { file, url }
      url = null
    } catch (error) {
      if (this.pendingUploads[id] === token) this.uploadWarnings[id] = error.message
    } finally {
      if (url) URL.revokeObjectURL(url)
      if (this.pendingUploads[id] === token) delete this.pendingUploads[id]
    }
  },

  removeUpload(id) {
    if (this.generating) return
    if (this.uploads[id]) URL.revokeObjectURL(this.uploads[id].url)
    delete this.uploads[id]
    delete this.pendingUploads[id]
    delete this.uploadWarnings[id]
  },

  onUploadFile(slot, event) {
    this.selectUpload(slot, event.target.files[0])
    event.target.value = ''
  },

  async generate(template = false) {
    if (this.generating || (!template && !this.canGenerate)) return
    const started = performance.now()
    this.generating = true
    this.elapsed = 0
    this.uploadError = ''
    const timer = setInterval(() => { this.elapsed = (performance.now() - started) / 1000 }, 100)
    try {
      this.ensureViewer()
      const files = Object.fromEntries(Object.entries(this.uploads).map(([id, upload]) => [id, upload.file]))
      const result = template ? null : await reconstruct(files)
      modelVertexMap = null
      if (result?.vertex_map_url) {
        modelVertexMap = await loadOptionalJson(result.vertex_map_url)
        if (!isVertexMap(modelVertexMap)) throw new Error('Modelin vertex eşlemesi yüklenemedi. Lütfen tekrar deneyin.')
      }
      try {
        await viewer.loadGLB(result?.model_url ?? '/flame_base.glb')
        if (!viewer.headMesh) throw new Error('Model mesh’i bulunamadı.')
        this.status = template ? 'FLAME şablonu yüklendi' : 'Model yüklendi'
      } catch (error) {
        if (!template && !MOCK_API) throw new Error('3D model açılamadı. Lütfen tekrar deneyin.', { cause: error })
        viewer.loadPlaceholder()
        this.status = 'Geçici kafa gösteriliyor'
      }
      this.screen = 'editor'
      await this.$nextTick()
      await viewer.renderNextFrame()
      this.modelTime = result ? (performance.now() - started) / 1000 : null
      this.serverTime = Number.isFinite(result?.elapsed_seconds) ? result.elapsed_seconds : null
      this.sessionId = result?.session_id ?? null
    } catch (error) {
      this.screen = 'upload'
      this.uploadError = error.message || '3D model oluşturulamadı. Lütfen tekrar deneyin.'
    } finally {
      clearInterval(timer)
      this.generating = false
    }
  },

  newPhotos() {
    if (this.generating || this.deleting) return
    for (const id of Object.keys(this.uploads)) this.removeUpload(id)
    this.pendingUploads = {}
    this.uploadWarnings = {}
    this.uploadError = ''
    this.modelTime = null
    this.serverTime = null
    this.sessionId = null
    this.deleteNotice = ''
    this.deleteError = ''
    this.screen = 'upload'
  },

  async deleteData() {
    if (!this.sessionId || this.deleting) return
    this.deleting = true
    this.deleteError = ''
    try {
      await deleteSession(this.sessionId)
      this.sessionId = null
      this.deleteNotice = 'Fotoğraflar ve model sunucudan silindi.'
    } catch (error) {
      this.deleteError = error.message
    } finally {
      this.deleting = false
    }
  },

  async loadNoseConfig() {
    try {
      const [response, map, mask] = await Promise.all([
        fetch('/nose_tools.json'),
        loadOptionalJson('/vertex_map.json'),
        loadOptionalJson('/nose_mask.json'),
      ])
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
    const head = viewer.headMesh
    const vertexMap = modelVertexMap ?? staticVertexMap
    const map = head && vertexMap?.length === head.geometry.getAttribute('position').count ? vertexMap : null
    viewer.noseDeformer = this.noseConfig && head
      ? new NoseDeformer(head, Alpine.raw(this.noseConfig), map, noseMask)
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
