import './style.css'
import Alpine from 'alpinejs'
import { Viewer, VIEWS } from './engine/scene.js'

const viewer = new Viewer(document.getElementById('viewer'))
window.viewer = viewer // tarayıcı konsolundan test için

Alpine.data('app', () => ({
  views: VIEWS,
  currentView: 'front',
  status: 'Hazırlanıyor…',
  info: { name: '-', vertexCount: 0, hasUV: false, hasTexture: false, sizeMm: 0 },
  dragging: false,

  get viewLabel() { return VIEWS[this.currentView]?.label ?? '' },

  async init() {
    viewer.onChange = () => { this.info = viewer.info() }
    // Önce ortak şablonu dene; yoksa geçici kafayı göster
    try {
      await viewer.loadGLB('/flame_base.glb')
      this.status = 'FLAME şablonu yüklendi'
    } catch {
      viewer.loadPlaceholder()
      this.status = 'flame_base.glb bulunamadı, geçici kafa gösteriliyor'
    }
  },

  setView(key) {
    viewer.setView(key)
    this.currentView = key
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
