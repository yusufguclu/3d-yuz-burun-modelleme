import './style.css'
import Alpine from 'alpinejs'
import { Viewer, VIEWS } from './engine/scene.js'
import { NoseDeformer } from './engine/noseTools.js'

const viewer = new Viewer(document.getElementById('viewer'))
window.viewer = viewer // tarayıcı konsolundan test için
let vertexMap = null
let noseMask = null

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
  views: VIEWS,
  layout: viewer.layout,
  currentView: 'front',
  status: 'Hazırlanıyor…',
  info: { name: '-', vertexCount: 0, hasUV: false, hasTexture: false, sizeMm: 0 },
  dragging: false,
  noseConfig: null,
  noseError: '',
  noseValues: {},
  selectedTool: null,
  noseHistory: [{}],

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

  async init() {
    viewer.onChange = () => {
      this.info = viewer.info()
      this.currentView = viewer.currentView
      this.initNose()
    }
    const loadNoseConfig = this.loadNoseConfig()
    // Önce ortak şablonu dene; yoksa geçici kafayı göster
    try {
      await viewer.loadGLB('/flame_base.glb')
      this.status = 'FLAME şablonu yüklendi'
    } catch {
      viewer.loadPlaceholder()
      this.status = 'flame_base.glb bulunamadı, geçici kafa gösteriliyor'
    }
    await loadNoseConfig
  },

  async loadNoseConfig() {
    try {
      const [response, map, mask] = await Promise.all([
        fetch('/nose_tools.json'),
        loadOptionalJson('/vertex_map.json'),
        loadOptionalJson('/nose_mask.json'),
      ])
      if (Array.isArray(map) && map.every(id => Number.isInteger(id) && id >= 0 && id < 5023)) {
        vertexMap = map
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
      if (viewer.headMesh) this.initNose()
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
    const map = head && vertexMap?.length === head.geometry.getAttribute('position').count ? vertexMap : null
    viewer.noseDeformer = this.noseConfig && head
      ? new NoseDeformer(head, this.noseConfig, map, noseMask)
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
    viewer.noseDeformer?.apply(this.noseValues)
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
    viewer.noseDeformer?.apply(this.noseValues)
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
    Alpine.$data(document.querySelector('[x-data]')).setView(keys[i])
  }
})
