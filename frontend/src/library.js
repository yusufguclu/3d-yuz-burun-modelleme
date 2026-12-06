// Yüklü modeller sayfasının saf yardımcıları (DOM ve Three yok; node --test ile sınanır).

// "6 Ara 07:11"; başka yıldaysa "6 Ara 2025 07:11"; okunamayan tarih boş metin.
export function formatSavedDate(iso, now = new Date()) {
  const date = new Date(iso)
  if (!iso || Number.isNaN(date.getTime())) return ''
  const format = new Intl.DateTimeFormat('tr-TR', {
    day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', hourCycle: 'h23',
  })
  const part = Object.fromEntries(format.formatToParts(date).map(({ type, value }) => [type, value]))
  const year = date.getFullYear() === now.getFullYear() ? '' : ` ${part.year}`
  return `${part.day} ${part.month}${year} ${part.hour}:${part.minute}`
}

export function changeLabel(count) {
  return count ? `${count} burun ayarı` : 'ayar yok'
}

// Kayıtlı modeli, yeni taramanın sonucu gibi yükleyebilmek için aynı biçime çevirir.
export function savedResult(entry) {
  return { model_id: entry.id, model_url: entry.model_url, model_json_url: entry.model_json_url, saved: true }
}

// Önekle başlayan localStorage anahtarlarını siler; silinen sayısını döner.
export function clearScenarioStorage(storage, prefix) {
  const keys = []
  for (let index = 0; index < storage.length; index++) {
    const key = storage.key(index)
    if (key?.startsWith(prefix)) keys.push(key)
  }
  for (const key of keys) storage.removeItem(key)
  return keys.length
}

// Görevleri sırayla çalıştırır: son kaydedilen durum en son yazılır. Bir görevin hatası sonrakini durdurmaz.
export function createSerialQueue() {
  let tail = Promise.resolve()
  return task => {
    const run = tail.then(task)
    tail = run.catch(() => {})
    return run
  }
}
