import { MOCK_API } from './config.js'

const mockSlots = ['front', 'right_45', 'left_45', 'right_90', 'left_90']
const yawBySlot = { front: 0, right_45: 45, left_45: -45, right_90: 90, left_90: -90 }

async function post(path, body, failure) {
  let response
  try {
    response = await fetch(path, { method: 'POST', body })
  } catch {
    throw new Error('Sunucuya ulaşılamadı. Bağlantıyı kontrol edin.')
  }
  if (response.ok) return response
  // Arka uç hataları {"error": "<Türkçe mesaj>", "code": "..."} biçiminde döner (backend/README.md);
  // FastAPI'nin varsayılan {"detail": "..."} biçimi de desteklenir.
  const payload = await response.json().catch(() => null)
  const message = typeof payload?.error === "string" ? payload.error : typeof payload?.detail === "string" ? payload.detail : null
  if (message) throw new Error(message)
  // Geliştirme sunucusu arka uca ulaşamazsa (proxy hedefi kapalı) gövdesiz 5xx döner.
  if (response.status >= 500) throw new Error('Arka uç sunucusuna ulaşılamadı. Sunucunun açık olduğundan emin olun.')
  throw new Error(failure)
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
  if (!url.pathname.startsWith('/outputs/') && !url.pathname.startsWith('/api/')) {
    throw new Error('Sunucu geçersiz bir model adresi döndürdü.')
  }
  return url.pathname + url.search
}

export async function reconstruct(files, manualSlots) {
  if (MOCK_API) {
    await new Promise(resolve => setTimeout(resolve, 2400))
    return { model_id: 'mock', model_url: '/flame_base.glb', stage_times: { reconstruction: 2.4 }, warnings: [] }
  }
  const body = new FormData()
  for (const file of files) body.append('files', file)
  if (manualSlots) body.append('manual_slots', JSON.stringify(manualSlots))
  const response = await post('/api/reconstruct', body, '3D model oluşturulamadı. Lütfen tekrar deneyin.')
  const result = await response.json().catch(() => null)
  if (!result?.model_id || !result.model_url) throw new Error('Sunucudan model bilgisi alınamadı.')
  return result
}

export async function purge() {
  if (!MOCK_API) await post('/api/purge', undefined, 'Veriler silinemedi. Lütfen tekrar deneyin.')
}
