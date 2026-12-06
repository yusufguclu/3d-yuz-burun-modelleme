import './style.css'
import Alpine from 'alpinejs'
import { Vector3 } from 'three'
import { Viewer, VIEWS } from './engine/scene.js'
import { photoAnchorPoints } from './engine/photoCamera.js'
import { NoseDeformer } from './engine/noseTools.js'
import { enableRelight, setRelight, setSkinStretch, syncBeforeNormals, updateSkinStretch } from './engine/skinRelight.js'
import { STRETCH_RANGE } from './engine/stretchMap.js'
import { VertexPicker } from './engine/vertexPicker.js'
import { downloadFile, downloadJson, exportGlb, exportObjZip, makeChangesDocument } from './modelExport.js'
import { renderPickerLabels } from './pickerLabels.js'
import { MEASUREMENTS, ModelMeasurements } from './engine/measurements.js'
import { MeasurementGuides } from './engine/measurementGuides.js'
import { formatMeasurement, hasDisplayedDifference } from './measurementFormat.js'
import { renderMeasurementLabels } from './measurementLabels.js'
import { check, reconstruct, purge, outputPath, listModels, updateModel, uploadThumb, deleteModel } from './api.js'
import { MOCK_API } from './config.js'
import { changeLabel, clearScenarioStorage, createSerialQueue, formatSavedDate, savedResult } from './library.js'
import { renderThumbnail } from './thumbnail.js'

let viewer
let picker
let modelMeasurements
let measurementGuides
let pickPointer
let curtainDrag
let modelVertexMap = null
let modelAnchors = null
let flameAnchors = null
let noseMask = null

// Fotoğraf açıları (arka ucun yuva adları). Bir açıda birden çok fotoğraf olabilir.
const ANGLES = [
  { id: 'front', label: 'Ön', angle: 0, core: true },
  { id: 'right_45', label: 'Sağ çapraz', angle: 45, core: true },
  { id: 'left_45', label: 'Sol çapraz', angle: -45, core: true },
  { id: 'right_90', label: 'Sağ profil', angle: 90 },
  { id: 'left_90', label: 'Sol profil', angle: -90 },
  { id: 'bottom', label: 'Alt açı', angle: 0 },
]
const ANGLE_IDS = ANGLES.map(angle => angle.id)
const MIN_PHOTOS = 3
const VIEW_SHORT = { front: 'Ön', right45: 'Sağ 45°', left45: 'Sol 45°', right90: 'Sağ profil', left90: 'Sol profil', bottom: 'Alt' }
const VIEWS_UI = Object.fromEntries(Object.entries(VIEWS).map(([key, view]) => [key, { ...view, short: VIEW_SHORT[key] ?? view.label }]))
const VIEW_LIST = Object.entries(VIEWS_UI).map(([key, view], index) => ({ key, ...view, index }))
// Baş yönünü gösteren küçük çizimler (40×40). "Sol" görünümler aynalanır.
const VIEW_ICONS = {
  front: 'M20 6c-7 0-11 5-11 13s5 15 11 15 11-7 11-15S27 6 20 6Z M15 18h2 M23 18h2 M20 19v5h2 M17 28h6',
  right45: 'M18 6c-7 0-10 5-10 13s4 15 10 15c5 0 8-3 9-7l2-1-1-2 2-1-2-5c0-7-4-12-10-12Z M21 17h2 M20 28h4',
  right90: 'M17 6c-7 0-10 5-10 12 0 6 3 10 5 12v4h10c2 0 3-1 3-3v-2l3-1-1-2 2-1-3-6c0-8-4-13-9-13Z M23 16h1',
  bottom: 'M20 7c-8 0-12 6-12 13 0 7 5 13 12 13s12-6 12-13c0-7-4-13-12-13Z M15.5 22.5a1.5 1 0 1 0 3 0a1.5 1 0 1 0-3 0 M21.5 22.5a1.5 1 0 1 0 3 0a1.5 1 0 1 0-3 0 M17 18c1-2 5-2 6 0',
}
VIEW_ICONS.left45 = VIEW_ICONS.right45
VIEW_ICONS.left90 = VIEW_ICONS.right90
const TOOL_REGIONS = [
  { id: 'dorsum', label: 'Sırt', tools: ['dorsal_hump', 'dorsal_width', 'radix'] },
  { id: 'tip', label: 'Uç', tools: ['tip_projection', 'tip_rotation', 'tip_width', 'supratip', 'nose_length'] },
  { id: 'alar', label: 'Kanatlar ve taban', tools: ['alar_base_width', 'alar_flare', 'columella'] },
  { id: 'align', label: 'Hizalama', tools: ['deviation'] },
]
const AESTHETICS = [
  { id: 'goode_ratio', label: 'Goode oranı', ideal: [0.55, 0.60], scale: [0.40, 0.75], unit: '', digits: 2 },
  { id: 'nasolabial_deg', label: 'Nazolabial açı', ideal: [90, 110], scale: [70, 135], unit: '°', digits: 1 },
  { id: 'nasofrontal_deg', label: 'Nazofrontal açı', ideal: [115, 135], scale: [100, 170], unit: '°', digits: 1 },
]
// Ölçümler için iç kantüs (göz iç köşesi) çapaları. FLAME köşeleri, MediaPipe 133/362 noktalarının
// landmark_mapping.json'daki üçgenlerine en yakın köşe (≤ 0,5 mm). Arka uç bunları göndermezse buradan gelir.
const EXTRA_FLAME_ANCHORS = {
  endocanthion_r: { vertex: 2518, offset_from_tip_mm: [-18.8, 29.0, -40.3] },
  endocanthion_l: { vertex: 1369, offset_from_tip_mm: [17.5, 29.2, -39.1] },
}
const SCENARIO_KEY = 'burun3d.senaryolar'
const MAX_SCENARIOS = 3

const layouts = [
  { id: 'split', label: 'Yan yana' },
  { id: 'curtain', label: 'Perde' },
  { id: 'single', label: 'Tek' },
]
const mobileViewport = window.matchMedia('(width < 768px)')
const debugPicker = new URLSearchParams(window.location.search).get('debug') === 'picker'
const photoExtensions = /\.(jpg|jpeg|png|heic|heif|webp)$/i
const videoExtensions = /\.(mp4|mov)$/i
// Arka ucun dosya başına sınırıyla aynı (BURUN_MAX_UPLOAD_MB, varsayılan 600).
const MAX_VIDEO_MB = 600
// Sunucunun aşama süreleri (stage_times, saniye): Teknik sekmesinde gösterilir.
const STAGE_LABELS = [
  ['check', 'Yükleme ve kontrol'],
  ['landmarks', 'Yüz noktaları'],
  ['geometry', 'Yüz şekli'],
  ['texture', 'Doku'],
  ['export', 'Model dosyası'],
  ['total', 'Sunucu toplamı'],
]
// Modeli oluştururken sunucuya giden dosyalar, sırasıyla (kameraların view_index'i bu sıraya bakar).
// { file, preview }: preview, tarayıcının açamadığı (HEIC) fotoğraf için arka ucun JPEG kopyasıdır.
let sentFiles = []
// Burun ayarlarının otomatik kaydı sırayla gider: en son ayar en son yazılır.
const saveQueue = createSerialQueue()
const SAVE_FAILED = 'Ayarlar kaydedilemedi.'
// Kronometre: "3D modeli oluştur"a basınca başlar, model ekranda ilk kez çizilince durur.
let buildTimer = null
let buildStart = 0
let buildAbort = null
// Kaydırıcı geçmişi: klavyeyle ardışık değişiklikler bu bekleme sonunda tek geri alma adımı olur.
// Fareyle sürükleme bırakınca hemen yazılır.
const NOSE_COMMIT_DELAY_MS = 1000
let noseCommitTimer = null
let sliderPointerActive = false

function formatSeconds(seconds) {
  return seconds.toFixed(1).replace('.', ',') + ' sn'
}

async function decodeBitmap(source) {
  return createImageBitmap(source, { imageOrientation: 'from-image' })
}

// model.json'daki kameraları { anahtar: kamera } biçimine getirir. Arka uç liste döner (view_index, slot,
// kind); eski biçim yuva adıyla anahtarlı nesnedir. Video kareleri fotoğraf karşılaştırmasına alınmaz.
function normalizeCameras(cameras) {
  const label = slot => ANGLES.find(angle => angle.id === slot)?.label ?? slot ?? 'Fotoğraf'
  const entries = Array.isArray(cameras)
    ? cameras.filter(camera => camera && camera.kind !== 'frame' && Number.isInteger(camera.view_index))
      .map(camera => ['v' + camera.view_index, camera])
    : Object.entries(cameras ?? {}).filter(([, camera]) => camera && typeof camera === 'object')
  const seen = {}
  return Object.fromEntries(entries.map(([key, camera]) => {
    const slot = camera.slot ?? key
    seen[slot] = (seen[slot] ?? 0) + 1
    return [key, { ...camera, _label: label(slot) + (seen[slot] > 1 ? ' ' + seen[slot] : '') }]
  }))
}

// /api/reconstruct yanıtından (ya da model.json'dan) kişiye özellik kanıtı: Teknik sekmesi ve video rozeti.
// Alanlar arka uçta değişebilir; olmayan satır gösterilmez.
function summarizeReconstruction(result) {
  if (!result || typeof result !== 'object') return null
  const metrics = result.metrics ?? {}
  const views = Array.isArray(result.views) ? result.views : []
  const rows = []
  const photos = views.filter(view => view.kind === 'image').length
  let videoFrames = views.filter(view => view.kind === 'frame').length
  if (!videoFrames) videoFrames = views.filter(view => view.kind === 'video').reduce((sum, view) => sum + (view.frames?.length ?? 0), 0)
  if (photos || videoFrames) {
    rows.push({ label: 'Kullanılan girdi', value: [photos && `${photos} fotoğraf`, videoFrames && `${videoFrames} video karesi`].filter(Boolean).join(' + ') })
  }
  const nose = metrics.nose
  if (nose && typeof nose === 'object') {
    const profiles = Array.isArray(nose.profiles) ? nose.profiles : []
    const used = profiles.filter(item => !item.skip)
    const contours = used.filter(item => item.kind === 'kenar').length
    const silhouettes = used.length - contours
    const sources = [silhouettes && `${silhouettes} profil silueti`, contours && `${contours} çapraz kontur`].filter(Boolean).join(', ')
    rows.push({
      label: 'Burun ince ayarı',
      value: nose.applied ? 'Uygulandı' : 'Uygulanmadı',
      ok: Boolean(nose.applied),
      note: nose.applied ? (sources ? `Kaynak: ${sources}.` : '') : (typeof nose.reason === 'string' ? nose.reason : ''),
    })
    const skipped = profiles.filter(item => item.skip).length
    if (skipped) rows.push({ label: 'Atlanan görünüm', value: String(skipped), note: 'Kadraj dışı ya da hizalaması zayıf görünümler burun ayarına katılmadı.' })
  }
  const scale = metrics.scale ?? metrics.fit?.scale
  if (scale && typeof scale.applied === 'boolean') {
    const method = scale.mode === 'iris' ? 'İris ölçümüyle' : scale.mode === 'flame' ? 'FLAME ölçeğiyle' : 'Uygulandı'
    const factor = Number.isFinite(scale.scale) ? ' ×' + formatMeasurement(scale.scale, '', false, 2) : ''
    rows.push({
      label: 'Ölçek',
      value: scale.applied ? method + factor : 'Uygulanmadı',
      note: typeof scale.warning === 'string' ? scale.warning : '',
    })
  }
  return { rows, videoFrames }
}

function warningsList(warnings) {
  return Array.isArray(warnings) ? warnings.filter(warning => typeof warning === 'string' && warning) : []
}

// fallbackUrl: arka ucun JPEG önizlemesi (data URL). Chrome/Edge HEIC açamaz; o zaman bu gösterilir.
async function makePreview(file, video, fallbackUrl = null) {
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
    return { url: fallbackUrl, warning: null }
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
  angles: ANGLES,
  minPhotos: MIN_PHOTOS,
  acceptFiles: '.jpg,.jpeg,.png,.heic,.heif,.webp,.mp4,.mov',
  photos: [],
  video: null,
  nextUploadId: 0,
  checking: false,
  uploadWarnings: [],
  uploadError: '',
  generating: false,
  cancelling: false,
  progressLabel: '',
  elapsedSeconds: 0,
  buildSeconds: null,
  stageTimes: null,
  lightMode: 'studio',
  reconstruction: null,
  modelWarnings: [],
  modelId: null,
  geometrySource: null,
  exportModelId: '',
  paftaModelId: null,
  modelCreatedAt: null,
  exporting: false,
  exportError: '',
  deleting: false,
  deleteNotice: '',
  deleteError: '',
  // Yüklü modeller
  savedModels: [],
  libraryError: '',
  previousScreen: 'upload',
  renamingId: null,
  renameText: '',
  openingId: null,
  savedModelId: null, // açık model kayıtlıysa onun kimliği (otomatik kayıt buna yazar)
  savedName: '',
  views: VIEWS_UI,
  viewList: VIEW_LIST,
  layouts,
  tab: 'tools',
  presentation: false,
  prePresentation: null,
  turntable: false,
  holdingBefore: false,
  scenarios: [],
  activeScenario: null,
  scenarioName: '',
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
  stretchMapOn: false,
  stretchStats: null,
  stretchRangePct: Math.round(STRETCH_RANGE * 100),
  relightOn: true,
  skinStretchOn: true,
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
  noseCommitPending: false,
  verification: [],
  debugPicker,
  pickedVertex: null,
  pickerAnchor: '',
  pickerAnchorNames: [],

  get unplacedCount() { return this.photos.filter(photo => !photo.slot).length },
  // Ön yuvada yüzü bulunan en az bir fotoğraf olmalı: arka uç ön fotoğrafta yüz yoksa modeli kuramaz.
  get hasUsableFront() { return this.photos.some(photo => photo.slot === 'front' && photo.faceFound) },
  get photosReady() {
    return this.photos.length >= MIN_PHOTOS && !this.unplacedCount && this.hasUsableFront
  },
  get canGenerate() {
    return !this.generating && !this.checking && !this.unplacedCount && (this.photosReady || Boolean(this.video))
  },
  // Yalnız video ile model: arka uç videonun ön ve çapraz karelerini fotoğraf gibi kullanır.
  get videoOnly() { return Boolean(this.video) && !this.photosReady },
  // Hangi açıda kaç fotoğraf var: yükleme ekranındaki açı şeridi.
  get coverage() {
    return ANGLES.map(angle => ({ ...angle, count: this.photos.filter(photo => photo.slot === angle.id).length }))
  },
  // Düğme kapalıyken nedenini tek cümleyle söyler.
  get generateHint() {
    if (this.checking) return ''
    if (this.unplacedCount) return this.unplacedCount === 1 ? 'Bir fotoğrafın açısını seçin ya da kaldırın.' : `${this.unplacedCount} fotoğrafın açısını seçin ya da kaldırın.`
    if (this.video && !this.photosReady) return ''
    if (this.photos.length < MIN_PHOTOS) return `En az ${MIN_PHOTOS} fotoğraf gerekli, şu an ${this.photos.length}.`
    if (!this.photos.some(photo => photo.slot === 'front')) return 'Bir ön fotoğraf ekleyin.'
    if (!this.hasUsableFront) return 'Ön fotoğrafta yüz bulunamadı; yüzün net göründüğü bir ön fotoğraf ekleyin.'
    const missing = ANGLES.filter(angle => angle.core && !this.photos.some(photo => photo.slot === angle.id))
    return missing.length ? `${missing.map(angle => angle.label).join(' ve ')} fotoğrafı da eklenirse burun daha doğru çıkar.` : ''
  },
  get elapsedText() { return formatSeconds(this.elapsedSeconds) },
  get buildSecondsText() { return this.buildSeconds === null ? '' : formatSeconds(this.buildSeconds) },
  get stageTimeRows() {
    const times = this.stageTimes ?? {}
    return STAGE_LABELS.filter(([id]) => Number.isFinite(times[id]))
      .map(([id, label]) => ({ id, label, text: formatSeconds(times[id]) }))
  },
  get photoViews() { return Object.entries(this.photoCameras).map(([id, camera]) => ({ id, label: camera._label })) },
  get viewLabel() { return VIEWS[this.currentView]?.label ?? '' },
  get hasNoseChanges() { return Object.values(this.noseValues).some(value => value !== 0) },
  get canUndoNose() { return this.historyIndex > 0 || this.noseCommitPending },
  get canRedoNose() { return !this.noseCommitPending && this.historyIndex + 1 < this.noseHistory.length },
  get tabs() {
    const tabs = [
      { id: 'tools', label: 'Araçlar' },
      { id: 'measures', label: 'Ölçümler' },
      { id: 'scenarios', label: 'Senaryolar' },
      { id: 'tech', label: 'Teknik' },
    ]
    if (this.debugPicker) tabs.push({ id: 'picker', label: 'Köşe' })
    return tabs
  },
  get toolGroups() {
    const tools = this.noseConfig?.tools ?? []
    const byId = new Map(tools.map(tool => [tool.id, tool]))
    const placed = new Set(TOOL_REGIONS.flatMap(region => region.tools))
    const groups = TOOL_REGIONS.map(region => ({
      id: region.id, label: region.label, tools: region.tools.map(id => byId.get(id)).filter(Boolean),
    }))
    groups.push({ id: 'other', label: 'Diğer', tools: tools.filter(tool => !placed.has(tool.id)) })
    return groups.filter(group => group.tools.length)
  },
  get changeChips() {
    return (this.noseConfig?.tools ?? []).filter(tool => this.isModified(tool))
      .map(tool => ({ id: tool.id, name: tool.name, text: this.formatNoseValue(tool) }))
  },
  get modelLabel() {
    if (this.savedName) return this.savedName
    if (this.modelCreatedAt !== null) {
      return 'Model · ' + new Intl.DateTimeFormat('tr-TR', {
        hour: '2-digit', minute: '2-digit', timeZone: 'Europe/Istanbul',
      }).format(this.modelCreatedAt)
    }
    if (this.paftaModelId) return 'Model: ' + this.paftaModelId
    if (this.info.name && this.info.name !== 'model' && this.info.name !== 'flame_base' && this.info.name !== 'placeholder') return this.info.name
    return this.info.name === 'placeholder' ? 'Geçici kafa' : 'FLAME şablonu'
  },
  get nextScenarioLetter() { return 'ABC'[this.scenarios.length] ?? '' },
  get activeScenarioLabel() {
    const scenario = this.scenarios.find(item => item.id === this.activeScenario)
    if (!scenario) return ''
    return this.sameValues(scenario.values, this.noseValues) ? scenario.name : scenario.name + ' (değiştirildi)'
  },
  get aestheticRows() {
    const { before, after } = this.measurementValues
    const position = (value, [low, high]) => Math.min(100, Math.max(0, (value - low) / (high - low) * 100))
    const format = (value, row) => formatMeasurement(value, row.unit, false, row.digits)
    return AESTHETICS.filter(row => Number.isFinite(before[row.id]) && Number.isFinite(after[row.id])).map(row => ({
      ...row,
      beforeText: format(before[row.id], row),
      afterText: format(after[row.id], row),
      idealText: format(row.ideal[0], { ...row, unit: '' }) + '–' + format(row.ideal[1], row),
      beforePos: position(before[row.id], row.scale),
      afterPos: position(after[row.id], row.scale),
      idealLeft: position(row.ideal[0], row.scale),
      idealWidth: position(row.ideal[1], row.scale) - position(row.ideal[0], row.scale),
      inAfter: after[row.id] >= row.ideal[0] && after[row.id] <= row.ideal[1],
    }))
  },
  get verificationPassed() { return this.verification.length > 0 && this.verification.every(row => row.ok) },
  get verificationSummary() {
    const passed = this.verification.filter(row => row.ok).length
    return `${passed} / ${this.verification.length} araç doğrulamayı geçti`
  },
  get noseGroups() {
    const tools = this.noseConfig?.tools ?? []
    return [
      { id: 'temel', label: 'Temel', tools: tools.filter(tool => tool.level === 'temel') },
      { id: 'ek', label: 'Ek', tools: tools.filter(tool => tool.level === 'ek') },
    ].filter(group => group.tools.length)
  },

  init() {
    this.loadNoseConfig()
    this.refreshSavedModels()
    mobileViewport.addEventListener('change', event => {
      this.mobileViewport = event.matches
      if (this.layoutChosen) return
      this.layout = event.matches ? 'curtain' : 'split'
      viewer?.setLayout(this.layout)
    })
  },

  viewIcon(key) { return VIEW_ICONS[key] ?? VIEW_ICONS.front },
  slotIcon(slot) {
    if (slot.id === 'bottom') return VIEW_ICONS.bottom
    const angle = Math.abs(slot.angle ?? 0)
    return angle === 90 ? VIEW_ICONS.right90 : angle === 45 ? VIEW_ICONS.right45 : VIEW_ICONS.front
  },
  zeroFraction(tool) {
    const span = tool.max - tool.min
    return span > 0 ? Math.min(1, Math.max(0, (0 - tool.min) / span)) : 0
  },
  trackStyle(tool) {
    const span = tool.max - tool.min || 1
    const zero = this.zeroFraction(tool) * 100
    const value = Math.min(100, Math.max(0, ((this.noseValues[tool.id] ?? 0) - tool.min) / span * 100))
    return { '--a': Math.min(zero, value) + '%', '--b': Math.max(zero, value) + '%' }
  },
  isModified(tool) { return (this.noseValues[tool.id] ?? 0) !== 0 },
  sameValues(first, second) {
    const ids = new Set([...Object.keys(first ?? {}), ...Object.keys(second ?? {})])
    return [...ids].every(id => (first?.[id] ?? 0) === (second?.[id] ?? 0))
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
      this.stretchMapOn = false
      this.stretchStats = null
      this.exportError = ''
      this.initNose()
    }
  },

  async addUploads(fileList) {
    if (!fileList?.length || this.generating || this.checking) return
    this.checking = true
    this.uploadError = ''
    this.uploadWarnings = []
    const known = new Set([...this.photos, this.video].filter(Boolean).map(entry => `${entry.file.name}:${entry.file.size}`))
    const incoming = Array.from(fileList, (file, index) => ({ file, video: videoExtensions.test(file.name), index }))
      .filter(({ file, video }) => {
        const key = `${file.name}:${file.size}`
        if (known.has(key)) {
          if (!video) this.uploadWarnings.push({ name: file.name, message: 'Bu fotoğraf zaten eklendi' })
          return false
        }
        if (!video) known.add(key)
        return true
      })
    try {
      const results = await Promise.allSettled(incoming.map(async ({ file, video, index }) => {
        if (!video && !photoExtensions.test(file.name)) throw new Error('Desteklenen bir fotoğraf veya video seçin.')
        if (video && file.size > MAX_VIDEO_MB * 1024 * 1024) throw new Error(`Video ${MAX_VIDEO_MB} MB’tan büyük. Daha kısa bir video seçin.`)
        const guess = await check(file, this.photos.length + index)
        const preview = typeof guess.preview === 'string' && guess.preview.startsWith('data:image/') ? guess.preview : null
        const { url, warning } = await makePreview(file, video, preview)
        const warnings = warningsList(guess.warnings)
        if (warning) warnings.push(warning)
        const guessedSlot = ANGLE_IDS.includes(guess.slot) ? guess.slot : null
        const faceFound = guess.face_found !== false
        return { id: this.nextUploadId++, file, preview, video, url, warnings, guessedSlot, slot: guessedSlot ?? '', faceFound }
      }))
      for (const [index, result] of results.entries()) {
        if (result.status === 'rejected') {
          this.uploadWarnings.push({ name: incoming[index].file.name, message: result.reason.message })
          continue
        }
        const entry = result.value
        if (!entry.video) {
          this.photos.push(entry)
          continue
        }
        if (this.video) this.uploadWarnings.push({ name: this.video.file.name, message: 'yerine yeni video kullanılacak.' })
        this.video = entry
      }
    } finally {
      this.checking = false
    }
  },

  setPhotoSlot(photo, slot) {
    photo.slot = ANGLE_IDS.includes(slot) ? slot : ''
  },

  removePhoto(photo) {
    if (this.generating) return
    if (photo.url) URL.revokeObjectURL(photo.url)
    this.photos = this.photos.filter(item => item.id !== photo.id)
  },

  removeVideo() {
    if (!this.generating) this.video = null
  },

  onUploadFile(event) {
    this.addUploads(event.target.files)
    event.target.value = ''
  },

  startBuildTimer() {
    this.stopBuildTimer()
    buildStart = performance.now()
    this.elapsedSeconds = 0
    buildTimer = setInterval(() => { this.elapsedSeconds = (performance.now() - buildStart) / 1000 }, 100)
  },

  stopBuildTimer() {
    if (buildTimer) clearInterval(buildTimer)
    buildTimer = null
    return (performance.now() - buildStart) / 1000
  },

  cancelGenerate() {
    if (!this.generating || !buildAbort) return
    this.cancelling = true
    buildAbort.abort()
  },

  async generate(template = false) {
    if (this.generating || this.checking || (!template && !this.canGenerate)) return
    this.generating = true
    this.cancelling = false
    this.uploadError = ''
    this.progressLabel = '3D model oluşturuluyor'
    this.elapsedSeconds = 0
    // Kronometre yalnız gerçek model için: düğmeye basınca başlar, model ekranda çizilince durur.
    if (!template) this.startBuildTimer()
    const abort = template ? null : new AbortController()
    buildAbort = abort
    try {
      this.ensureViewer()
      // Fotoğraflar önce, video en sonda. Yalnız açısı elle değiştirilen fotoğraflar manual_slots'a girer.
      const entries = [...this.photos, ...(this.video ? [this.video] : [])]
      const files = entries.map(entry => entry.file)
      const changed = this.photos.map((photo, index) => [index, photo]).filter(([, photo]) => photo.slot !== photo.guessedSlot)
      const manualSlots = changed.length ? Object.fromEntries(changed.map(([index, photo]) => [index, photo.slot])) : undefined
      if (!template) this.progressLabel = 'Dosyalar gönderiliyor'
      const result = template ? null : await reconstruct(files, manualSlots, {
        signal: abort.signal,
        onUploadProgress: fraction => {
          if (fraction < 1) this.progressLabel = `Dosyalar gönderiliyor (%${Math.round(fraction * 100)})`
        },
        onUploaded: () => { this.progressLabel = 'Yüz şekli ve doku hesaplanıyor' },
      })
      const receivedAt = Date.now()
      buildAbort = null
      sentFiles = template ? [] : entries.map(entry => ({ file: entry.file, preview: entry.preview ?? null }))
      await this.loadModelResult(result, { template, receivedAt })
      if (template) {
        this.buildSeconds = null
        this.stageTimes = null
      } else {
        this.buildSeconds = this.stopBuildTimer()
        this.stageTimes = result?.stage_times && typeof result.stage_times === 'object' ? result.stage_times : null
      }
      // Yüklü modeller: sunucu kopyaladıysa ayarlar bu kayda yazılır; küçük resim de şimdi çizilir.
      this.savedModelId = !MOCK_API && result?.saved ? result.model_id : null
      this.savedName = ''
      if (this.savedModelId) this.captureThumbnail(this.savedModelId)
    } catch (error) {
      this.stopBuildTimer()
      this.screen = 'upload'
      // İptal sunucudaki işi durdurmaz: sunucu başladığı modeli bitirene kadar yeni istek bekler.
      this.uploadError = error?.name === 'AbortError'
        ? 'Model oluşturma iptal edildi. Sunucu başladığı işi bitirene kadar bir sonraki deneme biraz gecikebilir.'
        : error.message || '3D model oluşturulamadı. Lütfen tekrar deneyin.'
    } finally {
      if (buildAbort === abort) buildAbort = null
      this.generating = false
      this.cancelling = false
    }
  },

  // Yeni taramanın ya da kayıtlı modelin sonucunu yükler, editörü açar ve ilk kareyi çizer.
  // result null ise FLAME şablonu (Şablonla dene). Kronometre çağıranda kalır.
  async loadModelResult(result, { template = false, receivedAt = null } = {}) {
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
    this.photoCameras = normalizeCameras(metadata?.cameras ?? result?.cameras)
    this.progressLabel = 'Model ekrana çiziliyor'
    this.screen = 'editor'
    await this.$nextTick()
    await viewer.renderNextFrame()
    this.modelWarnings = warningsList(result?.warnings)
    if (result?.model_json_url && !metadata) this.modelWarnings.push('Model ölçümleri okunamadı. Varsayılan çapalar kullanılabilir.')
    this.modelId = result?.model_id ?? null
    this.geometrySource = result?.geometry_source ?? metadata?.geometry_source ?? null
    // Kayıtlı modelin sonucu yalnız adresleri taşır; ayrıntı model.json'da
    this.reconstruction = summarizeReconstruction(result?.views ? result : (metadata ?? result))
    if (this.geometrySource && this.geometrySource !== 'fit') {
      this.modelWarnings.push('Bu modelin şekli ortalama şablondan geliyor; kişiye özel yüz oturtma çalışmadı. Doku kişiye ait, burun şekli değil.')
    }
    this.exportModelId = result?.model_id ?? viewer.model.name ?? 'model'
    this.paftaModelId = MOCK_API || template ? null : this.modelId
    const createdAt = [result?.created_at, metadata?.created_at].map(value => Date.parse(value)).find(Number.isFinite)
    this.modelCreatedAt = template ? null : createdAt ?? receivedAt ?? Date.now()
    this.loadScenarios()
    return metadata
  },

  newPhotos() {
    if (this.generating || this.deleting) return
    this.returnToUpload()
  },

  returnToUpload() {
    this.exitPresentation()
    this.stopHoldBefore()
    this.closePhotoComparison()
    this.photoSlot = ''
    this.photoCameras = {}
    for (const photo of [...this.photos]) this.removePhoto(photo)
    this.video = null
    sentFiles = []
    this.buildSeconds = null
    this.stageTimes = null
    this.uploadWarnings = []
    this.uploadError = ''
    this.modelWarnings = []
    this.modelId = null
    this.geometrySource = null
    this.reconstruction = null
    this.exportModelId = ''
    this.modelCreatedAt = null
    this.paftaModelId = null
    this.savedModelId = null
    this.savedName = ''
    this.deleteNotice = ''
    this.deleteError = ''
    this.screen = 'upload'
  },

  clearDeletedData() {
    try { localStorage.removeItem(this.scenarioStorageKey()) } catch { /* depolama erişimi yok */ }
    modelVertexMap = null
    modelAnchors = null
    this.scenarios = []
    this.activeScenario = null
    this.scenarioName = ''
    this.measurementsVisible = false
    this.photoRequest++
    this.photoPoints = []
    this.photoMessage = ''
    this.exportError = ''
    this.tab = 'tools'
    viewer?.clearModel()
    this.returnToUpload()
  },

  async deleteData() {
    if (this.deleting || this.generating || this.exporting) return
    this.deleting = true
    this.deleteError = ''
    this.deleteNotice = ''
    try {
      await purge()
      this.savedModelId = null
      this.savedName = ''
      this.savedModels = []
      const stayInLibrary = this.screen === 'library'
      this.clearDeletedData()
      try { clearScenarioStorage(localStorage, SCENARIO_KEY + ':') } catch { /* depolama yoksa bir şey kalmamıştır */ }
      if (stayInLibrary) this.screen = 'library'
      this.deleteNotice = 'Fotoğraflar, modeller ve yüklü modeller silindi.'
    } catch (error) {
      this.deleteError = error.message
    } finally {
      this.deleting = false
    }
  },

  // ---------- Yüklü modeller ----------
  async refreshSavedModels() {
    try {
      this.savedModels = await listModels()
      this.libraryError = ''
    } catch (error) {
      this.libraryError = error.message
    }
  },

  savedMeta(entry) { return formatSavedDate(entry.created_at) + ' · ' + changeLabel(entry.change_count) },

  openLibrary() {
    if (this.generating || this.deleting) return
    if (this.screen !== 'library') this.previousScreen = this.screen
    this.exitPresentation()
    this.deleteNotice = ''
    this.deleteError = ''
    this.screen = 'library'
    this.refreshSavedModels()
  },

  closeLibrary() {
    this.cancelRename()
    this.screen = this.previousScreen === 'editor' ? 'editor' : 'upload'
  },

  startRename(entry) {
    this.renamingId = entry.id
    this.renameText = entry.name
  },

  cancelRename() {
    this.renamingId = null
    this.renameText = ''
  },

  async commitRename(entry) {
    // Enter ve ardından gelen blur aynı adı iki kez göndermesin
    if (this.renamingId !== entry.id) return
    const name = this.renameText.trim()
    this.cancelRename()
    if (!name || name === entry.name) return
    try {
      const updated = await updateModel(entry.id, { name })
      Object.assign(entry, updated)
      if (entry.id === this.savedModelId) this.savedName = updated.name
      this.libraryError = ''
    } catch (error) {
      this.libraryError = error.message
    }
  },

  async removeSavedModel(entry) {
    if (!window.confirm('Bu model kalıcı olarak silinsin mi?')) return
    try {
      await deleteModel(entry.id)
      if (entry.id === this.savedModelId) {
        this.savedModelId = null
        this.savedName = ''
      }
      try { localStorage.removeItem(SCENARIO_KEY + ':' + entry.id) } catch { /* depolama yok */ }
    } catch (error) {
      this.libraryError = error.message
    }
    await this.refreshSavedModels()
  },

  async openSavedModel(entry) {
    if (this.openingId || this.generating) return
    this.openingId = entry.id
    this.libraryError = ''
    try {
      this.ensureViewer()
      this.closePhotoComparison()
      sentFiles = [] // fotoğraflar saklanmıyor
      await this.loadModelResult(savedResult(entry))
      this.photoCameras = {} // "Fotoğraf" düğmesi gizlenir
      this.buildSeconds = null
      this.stageTimes = null
      this.savedModelId = entry.id
      this.savedName = entry.name
      this.applySavedNose(entry.nose_values)
      if (!entry.thumb_url) this.captureThumbnail(entry.id)
    } catch (error) {
      this.screen = 'library'
      this.libraryError = error.message || 'Model açılamadı. Lütfen tekrar deneyin.'
    } finally {
      this.openingId = null
    }
  },

  // Kayıtlı burun ayarları sonrasına uygulanır; "Geri al" orijinale döner.
  applySavedNose(values) {
    const saved = { ...(values ?? {}) }
    const hasValues = Object.keys(saved).length > 0
    this.noseValues = saved
    this.noseHistory = hasValues ? [{}, { ...saved }] : [{}]
    this.historyIndex = hasValues ? 1 : 0
    viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))
    this.refreshMeasurements()
  },

  async captureThumbnail(id) {
    try {
      const blob = await renderThumbnail(viewer.beforeModel, this.framingTarget('face'))
      if (blob) await uploadThumb(id, blob)
    } catch (error) {
      console.warn('Küçük resim kaydedilemedi.', error)
    }
    await this.refreshSavedModels()
    if (id === this.savedModelId) this.savedName = this.savedModels.find(entry => entry.id === id)?.name ?? this.savedName
  },

  // Açık model kayıtlıysa son burun ayarlarını sunucuya yazar (sessiz; sırayla).
  persistNose() {
    const id = this.savedModelId
    if (!id || MOCK_API) return
    const values = Object.fromEntries(Object.entries(Alpine.raw(this.noseValues)).filter(([, value]) => value))
    saveQueue(() => updateModel(id, { nose_values: values })).catch(error => {
      if (error?.status === 404) {
        // Kayıt silinmiş: bu model artık kaydedilmez
        if (this.savedModelId === id) {
          this.savedModelId = null
          this.savedName = ''
        }
      } else if (!this.modelWarnings.includes(SAVE_FAILED)) {
        this.modelWarnings.push(SAVE_FAILED)
      }
    })
  },

  async loadNoseConfig() {
    try {
      const [response, mask, anchors] = await Promise.all([
        fetch('/nose_tools.json'),
        loadOptionalJson('/nose_mask.json'),
        loadOptionalJson('/flame_anchors.json'),
      ])
      flameAnchors = { ...(anchors ?? {}), anchors: { ...EXTRA_FLAME_ANCHORS, ...(anchors?.anchors ?? {}) } }
      // assets/nose_mask.json köşeleri `vertices` alanında tutar; eski biçim `vertex_ids`.
      const maskIds = mask?.vertex_ids ?? mask?.vertices
      if (Array.isArray(maskIds) && Array.isArray(mask.weights) &&
          maskIds.length === mask.weights.length &&
          maskIds.every(id => Number.isInteger(id) && id >= 0 && id < 5023) &&
          mask.weights.every(weight => Number.isFinite(weight) && weight >= 0 && weight <= 1)) {
        noseMask = { vertex_ids: maskIds, weights: mask.weights }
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
    clearTimeout(noseCommitTimer)
    noseCommitTimer = null
    this.noseCommitPending = false
    this.selectedTool = null
    this.noseValues = {}
    this.noseHistory = [{}]
    this.historyIndex = 0
    this.verification = []
    viewer.penTrace.toolId = null
    const head = viewer.headMesh
    // UV'li GLB'ler her köşenin FLAME numarasını _FLAME_INDEX özniteliğinde taşır (assets/README.md).
    const flameIndex = head?.geometry.getAttribute('_flame_index')
    const embeddedMap = flameIndex ? Array.from(flameIndex.array, Math.round) : null
    const vertexMap = modelVertexMap ?? (isVertexMap(embeddedMap) ? embeddedMap : null)
    const map = head && vertexMap?.length === head.geometry.getAttribute('position').count ? vertexMap : null
    viewer.noseDeformer = this.noseConfig && head
      ? new NoseDeformer(head, Alpine.raw(this.noseConfig), map, noseMask, modelAnchors, flameAnchors)
      : null
    if (viewer.noseDeformer) {
      enableRelight(head, this.relightOn)
      setSkinStretch(head, this.skinStretchOn)
      syncBeforeNormals(viewer.beforeHeadMesh, head)
    }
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
    viewer?.penTrace.setTool(viewer.noseDeformer, tool.id)
    viewer?.penTrace.pulse(1.6)
    if (!this.autoCamera) return
    const view = tool.ref_view ?? tool.ref_views?.[0]
    if (view) this.setFraming(this.framing, view)
  },

  formatNoseValue(tool) {
    const value = this.noseValues[tool.id] ?? 0
    const sign = value < 0 ? '−' : value > 0 ? '+' : ''
    const unit = tool.unit === '°' || tool.unit === '%' ? tool.unit : ` ${tool.unit}`
    return `${sign}${Math.abs(value).toFixed(1).replace('.', ',')}${unit}`
  },

  updateNose(tool, value) {
    this.selectNoseTool(tool)
    viewer?.penTrace.pulse(1.2)
    this.noseValues[tool.id] = value
    viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))
    this.refreshMeasurements()
  },

  // Kaydırıcının her "change" olayı (klavyede her ok basışı) geçmişe ayrı adım yazmasın: ardışık
  // değişiklikler kısa bir bekleme sonunda tek adımda birleşir. Geri al ve kaydırıcıdan çıkış bekleyeni hemen yazar.
  // Kaydırıcıda fare/dokunma mı klavye mi kullanıldığını "change" olayına bildirir.
  sliderPointer(active) { sliderPointerActive = active },

  onSliderChange() {
    if (sliderPointerActive) {
      sliderPointerActive = false
      this.commitNose()
    } else {
      this.scheduleNoseCommit()
    }
  },

  scheduleNoseCommit() {
    clearTimeout(noseCommitTimer)
    this.noseCommitPending = true
    noseCommitTimer = setTimeout(() => this.commitNose(), NOSE_COMMIT_DELAY_MS)
  },

  flushNoseCommit() {
    if (this.noseCommitPending) this.commitNose()
  },

  commitNose() {
    clearTimeout(noseCommitTimer)
    noseCommitTimer = null
    this.noseCommitPending = false
    const last = this.noseHistory[this.historyIndex]
    if (Object.keys({ ...last, ...this.noseValues }).some(id =>
      (last[id] ?? 0) !== (this.noseValues[id] ?? 0)
    )) {
      this.noseHistory.splice(this.historyIndex + 1, Infinity, { ...this.noseValues })
      this.historyIndex++
      this.persistNose()
    }
  },

  undoNose() {
    this.flushNoseCommit()
    if (this.canUndoNose) this.restoreNose(this.historyIndex - 1)
  },

  redoNose() {
    this.flushNoseCommit()
    if (this.canRedoNose) this.restoreNose(this.historyIndex + 1)
  },

  restoreNose(index) {
    this.historyIndex = index
    this.noseValues = { ...this.noseHistory[index] }
    viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))
    this.refreshMeasurements()
    this.persistNose()
  },

  resetNose() {
    if (!this.hasNoseChanges) return
    this.flushNoseCommit()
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

  resetTool(toolOrId) {
    const id = typeof toolOrId === 'string' ? toolOrId : toolOrId.id
    if (!(this.noseValues[id] ?? 0)) return
    this.flushNoseCommit()
    const values = { ...this.noseValues }
    delete values[id]
    this.noseValues = values
    viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))
    this.refreshMeasurements()
    this.commitNose()
  },

  focusTool(id) {
    const tool = this.noseConfig?.tools.find(item => item.id === id)
    if (!tool) return
    this.tab = 'tools'
    this.selectNoseTool(tool)
    viewer?.penTrace.pulse(1.6)
    this.$nextTick(() => document.getElementById('tool-row-' + id)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }))
  },

  // ---------- Basılı tut: öncesini göster (yalnız Tek görünüm) ----------
  startHoldBefore() {
    if (this.layout !== 'single' || this.photoActive || !viewer) return
    this.holdingBefore = true
    viewer.setShowBefore(true)
  },

  stopHoldBefore() {
    if (!this.holdingBefore) return
    this.holdingBefore = false
    viewer?.setShowBefore(false)
  },

  // ---------- Senaryolar ----------
  scenarioStorageKey() { return SCENARIO_KEY + ':' + (this.exportModelId || 'model') },

  loadScenarios() {
    this.activeScenario = null
    try {
      const saved = JSON.parse(localStorage.getItem(this.scenarioStorageKey()) ?? '[]')
      this.scenarios = Array.isArray(saved) ? saved.slice(0, MAX_SCENARIOS) : []
    } catch {
      this.scenarios = []
    }
  },

  persistScenarios() {
    try { localStorage.setItem(this.scenarioStorageKey(), JSON.stringify(Alpine.raw(this.scenarios))) } catch { /* depolama yoksa bellekte kalır */ }
  },

  saveScenario() {
    if (!this.hasNoseChanges || this.scenarios.length >= MAX_SCENARIOS) return
    const values = Object.fromEntries(Object.entries(Alpine.raw(this.noseValues)).filter(([, value]) => value))
    const scenario = { id: Date.now().toString(36), name: this.scenarioName.trim() || 'Plan ' + this.nextScenarioLetter, values }
    this.scenarios = [...this.scenarios, scenario]
    this.activeScenario = scenario.id
    this.scenarioName = ''
    this.persistScenarios()
  },

  applyScenario(scenario) {
    this.flushNoseCommit()
    this.noseValues = { ...scenario.values }
    viewer.noseDeformer?.apply(Alpine.raw(this.noseValues))
    this.refreshMeasurements()
    this.commitNose()
    this.activeScenario = scenario.id
  },

  deleteScenario(scenario) {
    this.scenarios = this.scenarios.filter(item => item.id !== scenario.id)
    if (this.activeScenario === scenario.id) this.activeScenario = null
    this.persistScenarios()
  },

  scenarioSummary(scenario) {
    const tools = this.noseConfig?.tools ?? []
    const parts = Object.entries(scenario.values).map(([id, value]) => {
      const tool = tools.find(item => item.id === id)
      if (!tool) return null
      const sign = value < 0 ? '−' : '+'
      return `${tool.name} ${sign}${Math.abs(value).toFixed(1).replace('.', ',')}${tool.unit === 'mm' ? ' mm' : tool.unit}`
    }).filter(Boolean)
    return parts.join(', ') || 'Değişiklik yok'
  },

  // ---------- Sunum modu ----------
  async enterPresentation() {
    if (this.presentation || !viewer) return
    this.stopHoldBefore()
    this.closePhotoComparison()
    this.prePresentation = { layout: this.layout, framing: this.framing, view: this.currentView, chosen: this.layoutChosen }
    this.presentation = true
    await this.$nextTick()
    viewer.setLayout('split')
    this.layout = viewer.layout
    viewer.setFraming(this.framingTarget('face'), 0.095, 'front', false)
    this.framing = 'face'
    this.currentView = 'front'
    viewer.onTurntableStop = () => { this.turntable = false }
    this.turntable = viewer.setTurntable(true)
  },

  async exitPresentation() {
    if (!this.presentation) return
    this.turntable = viewer.setTurntable(false)
    this.presentation = false
    await this.$nextTick()
    const previous = this.prePresentation ?? { layout: 'split', framing: 'face', view: 'front', chosen: false }
    viewer.setLayout(previous.layout)
    this.layout = viewer.layout
    this.layoutChosen = previous.chosen
    this.setFraming(previous.framing, previous.view, false)
  },

  toggleTurntable() {
    this.turntable = viewer.setTurntable(!this.turntable)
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
    this.stretchStats = viewer?.stretchMap ? { ...viewer.stretchMap.update() } : null
    updateSkinStretch(viewer?.headMesh)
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
      const source = Number.isInteger(camera.view_index) ? sentFiles[camera.view_index]
        : this.photos.find(photo => photo.slot === slot)
      // Tarayıcı fotoğrafı açamazsa (Chrome/Edge'de HEIC) arka ucun JPEG kopyası kullanılır.
      bitmap = await decodeBitmap(source.file).catch(async error => {
        if (!source.preview) throw error
        return decodeBitmap(await (await fetch(source.preview)).blob())
      })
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
    this.stopHoldBefore()
    this.closePhotoComparison()
    this.layoutChosen = true
    viewer.setLayout(layout)
    this.layout = viewer.layout
  },

  toggleLightMode() {
    this.lightMode = viewer.setLightMode(this.lightMode === 'photo' ? 'studio' : 'photo')
  },

  toggleDifferenceMap() {
    this.differenceMapOn = viewer.setDifferenceMap(!this.differenceMapOn)
    if (this.differenceMapOn) this.stretchMapOn = false
  },

  toggleStretchMap() {
    this.stretchMapOn = viewer.setStretchMap(!this.stretchMapOn)
    if (this.stretchMapOn) this.differenceMapOn = false
    this.stretchStats = viewer.stretchMap ? { ...viewer.stretchMap.update() } : null
  },

  toggleRelight() {
    this.relightOn = !this.relightOn
    setRelight(viewer?.headMesh, this.relightOn)
  },

  toggleSkinStretch() {
    this.skinStretchOn = !this.skinStretchOn
    setSkinStretch(viewer?.headMesh, this.skinStretchOn)
  },

  formatPercent(value) {
    return '%' + Math.round((value ?? 0) * 100)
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
    const filename = String(this.modelId ? 'model' : id).replace(/[^\p{L}\p{N}_.-]/gu, '-')
    this.exporting = true
    this.exportError = ''
    try {
      if (format === 'changes') {
        this.refreshMeasurements()
        downloadJson(`${filename}-degisiklikler.json`, makeChangesDocument(id,
          viewer.noseDeformer?.getChanges() ?? {}, new Date(), Alpine.raw(this.measurementValues), this.activeScenarioLabel || null))
      } else if (format === 'sheet-png' || format === 'sheet-pdf') {
        const { createPafta, encodePafta } = await import('./pafta.js')
        this.refreshMeasurements()
        const extension = format === 'sheet-pdf' ? 'pdf' : 'png'
        const sheet = createPafta({
          modelLabel: this.modelLabel, before: viewer.beforeModel, after: viewer.model, target: this.framingTarget('face'),
          changes: viewer.noseDeformer?.getChanges() ?? {}, measurements: Alpine.raw(this.measurementValues),
          scenario: this.activeScenarioLabel || null,
        })
        const file = await encodePafta(sheet, extension)
        downloadFile(`${filename}-pafta.${extension}`, file, file.type)
      } else if (format === 'obj') {
        const zip = await exportObjZip(viewer.model)
        downloadFile(`${filename}-duzenlenmis.zip`, zip, 'application/zip')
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
      this.reconstruction = null
      this.geometrySource = null
      this.buildSeconds = null
      this.stageTimes = null
      this.modelId = null
      this.info = { ...viewer.info(), name: file.name }
      this.exportModelId = file.name.replace(/\.[^.]+$/, '')
      this.modelCreatedAt = Date.now()
      this.loadScenarios()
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
const appData = () => Alpine.$data(document.querySelector('[x-data]'))
window.addEventListener('keydown', (e) => {
  const app = appData()
  if (app.screen !== 'editor' || e.defaultPrevented) return
  const target = e.target
  const writing = target.isContentEditable || target.matches?.('textarea, select, input:not([type="range"])')
  if (writing) return
  if (e.key === 'Escape' && app.presentation) {
    app.exitPresentation()
    return
  }
  if (e.code === 'Space' && !e.repeat && app.layout === 'single' && !target.matches?.('button, summary, [role="slider"]')) {
    e.preventDefault()
    app.startHoldBefore()
    return
  }
  if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'z') {
    e.preventDefault()
    if (e.shiftKey) app.redoNose()
    else app.undoNose()
    return
  }
  const i = Number(e.key) - 1
  if (!e.ctrlKey && !e.metaKey && !e.altKey && i >= 0 && i < keys.length && target.tagName !== 'INPUT') app.setView(keys[i])
})

window.addEventListener('keyup', (e) => {
  if (e.code === 'Space') appData().stopHoldBefore()
})
window.addEventListener('blur', () => appData().stopHoldBefore())
