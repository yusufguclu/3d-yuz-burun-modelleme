import { MOCK_API } from './config.js'

const mockSlots = ['front', 'right_45', 'left_45', 'right_90', 'left_90']
const yawBySlot = { front: 0, right_45: 45, left_45: -45, right_90: 90, left_90: -90 }

// Model oluşturma bu süreden uzun sürerse istek kesilir (sunucu takılırsa düğme sonsuza kadar dönmesin).
export const RECONSTRUCT_TIMEOUT_MS = 5 * 60 * 1000

// Arka uç hataları {"error": "<Türkçe mesaj>", "code": "..."} biçiminde döner (backend/README.md);
// FastAPI'nin varsayılan {"detail": "..."} biçimi de desteklenir.
function errorFromPayload(status, payload, failure) {
  const message = typeof payload?.error === 'string' ? payload.error : typeof payload?.detail === 'string' ? payload.detail : null
  // Geliştirme sunucusu arka uca ulaşamazsa (proxy hedefi kapalı) gövdesiz 5xx döner.
  const error = new Error(message ?? (status >= 500 ? 'Arka uç sunucusuna ulaşılamadı. Sunucunun açık olduğundan emin olun.' : failure))
  error.status = status // ör. 404: kayıtlı model silinmiş
  return error
}

function abortError() {
  return new DOMException('Model oluşturma iptal edildi.', 'AbortError')
}

async function send(method, path, body, failure, headers) {
  let response
  try {
    response = await fetch(path, { method, body, headers })
  } catch {
    throw new Error('Sunucuya ulaşılamadı. Bağlantıyı kontrol edin.')
  }
  if (response.ok) return response
  const payload = await response.json().catch(() => null)
  throw errorFromPayload(response.status, payload, failure)
}

function post(path, body, failure) {
  return send('POST', path, body, failure)
}

// fetch yükleme ilerlemesini bildirmez; bu yüzden XMLHttpRequest. Yanıt gövdesi JSON olarak döner.
function postWithProgress(path, body, { failure, onUploadProgress, onUploaded, signal, timeoutMs }) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(abortError())
    const xhr = new XMLHttpRequest()
    xhr.open('POST', path)
    xhr.responseType = 'json'
    xhr.timeout = timeoutMs ?? 0
    xhr.upload.onprogress = event => {
      if (event.lengthComputable) onUploadProgress?.(event.loaded / event.total)
    }
    xhr.upload.onload = () => onUploaded?.()
    const onAbort = () => xhr.abort()
    signal?.addEventListener('abort', onAbort, { once: true })
    const done = () => signal?.removeEventListener('abort', onAbort)
    xhr.onload = () => {
      done()
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response)
      else reject(errorFromPayload(xhr.status, xhr.response, failure))
    }
    xhr.onerror = () => { done(); reject(new Error('Sunucuya ulaşılamadı. Bağlantıyı kontrol edin.')) }
    xhr.onabort = () => { done(); reject(abortError()) }
    xhr.ontimeout = () => {
      done()
      const seconds = Math.max(1, Math.round((timeoutMs ?? 0) / 1000))
      const span = seconds >= 60 ? `${Math.round(seconds / 60)} dakikadır` : `${seconds} saniyedir`
      reject(new Error(`Sunucu ${span} yanıt vermiyor. Sunucuyu yeniden başlatıp tekrar deneyin.`))
    }
    xhr.send(body)
  })
}

export async function check(file, mockIndex = 0) {
  if (MOCK_API) {
    const name = file.name.normalize('NFKD').toLowerCase().replace(/\p{Diacritic}/gu, '')
    const slot = /\.(mp4|mov)$/.test(name) ? 'video' :
      /(^|[^a-z])(front|on)([^a-z]|$)/.test(name) ? 'front' :
      /right|sag/.test(name) ? (name.includes('90') ? 'right_90' : 'right_45') :
      /left|sol/.test(name) ? (name.includes('90') ? 'left_90' : 'left_45') :
      mockSlots[mockIndex % mockSlots.length]
    return { slot, yaw: yawBySlot[slot] ?? null, warnings: [] }
  }
  const body = new FormData()
  body.append('file', file)
  const response = await post('/api/check', body, 'Dosya kontrol edilemedi. Lütfen tekrar deneyin.')
  return response.json()
}

export function outputPath(value) {
  const url = new URL(value, window.location.origin)
  if (!['/outputs/', '/saved/', '/api/'].some(prefix => url.pathname.startsWith(prefix))) {
    throw new Error('Sunucu geçersiz bir model adresi döndürdü.')
  }
  return url.pathname + url.search
}

function mockDelay(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(abortError())
    const timer = setTimeout(resolve, ms)
    signal?.addEventListener('abort', () => { clearTimeout(timer); reject(abortError()) }, { once: true })
  })
}

// options: { onUploadProgress(0..1), onUploaded(), signal, timeoutMs }
export async function reconstruct(files, manualSlots, options = {}) {
  if (MOCK_API) {
    for (let step = 1; step <= 4; step++) {
      await mockDelay(150, options.signal)
      options.onUploadProgress?.(step / 4)
    }
    options.onUploaded?.()
    await mockDelay(1800, options.signal)
    return {
      model_id: 'mock', model_url: '/flame_base.glb', warnings: [],
      stage_times: { check: 0.6, landmarks: 0.3, geometry: 0.5, texture: 0.3, export: 0.1, total: 2.4 },
    }
  }
  const body = new FormData()
  for (const file of files) body.append('files', file)
  if (manualSlots) body.append('manual_slots', JSON.stringify(manualSlots))
  const result = await postWithProgress('/api/reconstruct', body, {
    failure: '3D model oluşturulamadı. Lütfen tekrar deneyin.',
    timeoutMs: options.timeoutMs ?? RECONSTRUCT_TIMEOUT_MS,
    onUploadProgress: options.onUploadProgress,
    onUploaded: options.onUploaded,
    signal: options.signal,
  })
  if (!result?.model_id || !result.model_url) throw new Error('Sunucudan model bilgisi alınamadı.')
  return result
}

export async function purge() {
  if (!MOCK_API) await post('/api/purge', undefined, 'Veriler silinemedi. Lütfen tekrar deneyin.')
}

// ---------- Yüklü modeller ----------
const modelPath = id => `/api/models/${encodeURIComponent(id)}`

export async function listModels() {
  if (MOCK_API) return []
  const response = await send('GET', '/api/models', undefined, 'Yüklü modeller alınamadı. Lütfen tekrar deneyin.')
  const payload = await response.json()
  return Array.isArray(payload?.models) ? payload.models : []
}

// patch: { name?, nose_values? } → güncel kayıt
export async function updateModel(id, patch) {
  const response = await send('PUT', modelPath(id), JSON.stringify(patch), 'Model kaydedilemedi.',
    { 'Content-Type': 'application/json' })
  return response.json()
}

export async function uploadThumb(id, blob) {
  const body = new FormData()
  body.append('file', blob, 'thumb.jpg')
  await send('PUT', modelPath(id) + '/thumb', body, 'Küçük resim kaydedilemedi.')
}

export async function deleteModel(id) {
  await send('DELETE', modelPath(id), undefined, 'Model silinemedi. Lütfen tekrar deneyin.')
}
