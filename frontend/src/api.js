import { API_BASE_URL, MOCK_API } from './config.js'

const base = API_BASE_URL.replace(/\/+$/, '')
const requiredFields = ['front', 'right_45', 'left_45']
const optionalFields = ['right_90', 'left_90', 'video']

async function request(url, options) {
  try {
    return await fetch(url, options)
  } catch {
    throw new Error('Sunucuya ulaşılamadı. Bağlantıyı kontrol edin.')
  }
}

export async function reconstruct(files) {
  if (requiredFields.some(field => !files[field])) {
    throw new Error('Ön, sağ çapraz ve sol çapraz fotoğrafları seçin.')
  }
  if (MOCK_API) {
    await new Promise(resolve => setTimeout(resolve, 2400))
    return { session_id: 'mock', model_url: '/flame_base.glb', elapsed_seconds: 2.4, video_used: Boolean(files.video) }
  }

  const body = new FormData()
  for (const field of [...requiredFields, ...optionalFields]) {
    if (files[field]) body.append(field, files[field])
  }
  const response = await request(`${base}/api/reconstruct`, { method: 'POST', body })
  if (response.status === 400) {
    const error = await response.json().catch(() => null)
    if (typeof error?.detail === 'string') throw new Error(error.detail)
  }
  if (!response.ok) throw new Error('3D model oluşturulamadı. Lütfen tekrar deneyin.')

  const result = await response.json().catch(() => null)
  if (!result?.session_id || !result.model_url) throw new Error('Sunucudan model bilgisi alınamadı.')
  return {
    ...result,
    model_url: new URL(result.model_url, `${base}/`).href,
    vertex_map_url: result.vertex_map_url ? new URL(result.vertex_map_url, `${base}/`).href : undefined,
  }
}

export async function deleteSession(id) {
  if (MOCK_API) return
  const response = await request(`${base}/api/session/${encodeURIComponent(id)}`, { method: 'DELETE' })
  if (!response.ok) throw new Error('Veriler silinemedi. Lütfen tekrar deneyin.')
}
