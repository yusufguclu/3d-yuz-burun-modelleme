// Yüklü modeller yardımcıları. Çalıştırma (frontend/ içinde): TZ=Europe/Istanbul node --test src/library.test.js
import test from 'node:test'
import assert from 'node:assert/strict'
import { changeLabel, clearScenarioStorage, createSerialQueue, formatSavedDate, savedResult } from './library.js'

test('formatSavedDate', () => {
  const now = new Date('2026-12-06T09:00:00+03:00')
  assert.equal(formatSavedDate('2026-12-06T07:11:00+03:00', now), '6 Ara 07:11')
  assert.equal(formatSavedDate('2025-12-06T07:11:00+03:00', now), '6 Ara 2025 07:11')
  assert.equal(formatSavedDate('bozuk', now), '')
})

test('changeLabel', () => {
  assert.equal(changeLabel(0), 'ayar yok')
  assert.equal(changeLabel(3), '3 burun ayarı')
})

test('savedResult', () => {
  assert.deepEqual(savedResult({ id: 'a', model_url: '/saved/a/model.glb', model_json_url: '/saved/a/model.json' }),
    { model_id: 'a', model_url: '/saved/a/model.glb', model_json_url: '/saved/a/model.json', saved: true })
})

test('clearScenarioStorage', () => {
  const data = new Map([['burun3d.senaryolar:x', '[]'], ['burun3d.senaryolar:y', '[]'], ['baska', '1']])
  const fake = {
    get length() { return data.size },
    key(index) { return [...data.keys()][index] ?? null },
    removeItem(key) { data.delete(key) },
  }
  assert.equal(clearScenarioStorage(fake, 'burun3d.senaryolar:'), 2)
  assert.deepEqual([...data.keys()], ['baska'])
})

test('createSerialQueue: son görev en son biter, hata zinciri kırmaz', async () => {
  const enqueue = createSerialQueue()
  const done = []
  const first = enqueue(() => new Promise(resolve => setTimeout(() => { done.push('a'); resolve() }, 30)))
  const second = enqueue(() => Promise.reject(new Error('kayıt hatası')))
  const third = enqueue(async () => { done.push('c') })
  await first
  await assert.rejects(second, /kayıt hatası/)
  await third
  assert.deepEqual(done, ['a', 'c'])
})
