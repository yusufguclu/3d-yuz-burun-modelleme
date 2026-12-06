// Deri ışığını şekle uyarlama.
//
// Doku fotoğraftan gelir ve fotoğraftaki ışığı (sırttaki parlama, uç altındaki gölge) taşır. Burun
// değişince doku köşelerle birlikte gerilir ama bu "gömülü" ışık eski şekle göre kalır: kemer insede
// eski kemerin parlaması yerinde durur. Burada her parçada doku rengi şu oranla çarpılır:
//   k = ışık(yeni yüzey yönü) / ışık(özgün yüzey yönü),  ışık(n) = a + (1 − a) · max(0, n · l)
// Değişmeyen yerde k = 1 (hiçbir şey değişmez). l, ön fotoğrafa özgü tipik ışık: önden, biraz yukarıdan.
// Etki [K_MIN, K_MAX] ile sınırlı; aşırı koyu/açık leke çıkmaz.
import { BufferAttribute, Vector3 } from 'three'
import { vertexAreas } from './stretchMap.js'

const LIGHT_DIR = new Vector3(0.0, 0.45, 1.0).normalize()   // model uzayı: +Y yukarı, +Z yüzün önü
const AMBIENT = 0.4
const K_MIN = 0.72
const K_MAX = 1.3
// Deri gerilmesi (yüzeyde): köşe çevresindeki alan değişimi STRETCH_FULL'da tam etki.
// Gerilen deri kanı çekilmiş gibi hafif açılır ve solar; sıkışan deri hafif koyulaşır (kıvrım).
const STRETCH_FULL = 0.2
const BLANCH = 0.45       // tam gerilmede soluk/açık renge karışım oranı
const FOLD = 0.8          // tam sıkışmada kıvrım tonuna (≈ %15 koyu) karışım oranı

// Özgün yüzey yönleri: deformasyon motorunun kendi hesapladığı (dikiş düzeltmeli) normaller.
export function captureBaseNormals(geometry) {
  const normal = geometry.getAttribute('normal')
  if (!normal) return null
  const base = new BufferAttribute(new Float32Array(normal.array), 3)
  geometry.setAttribute('normal0', base)
  return base
}

// Sonradaki (düzenlenen) kafanın malzemesine uygulanır. Öncesi modeli aynı malzemeyi paylaştığı için
// malzeme kopyalanır; öncesi her zaman özgün ışıkla görünür.
export function enableRelight(mesh, enabled = true) {
  if (!mesh?.geometry.getAttribute('normal0')) return null
  const original = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material
  if (!original || original.userData.relight) return original?.userData.relight ?? null
  const material = original.clone()
  const position = mesh.geometry.getAttribute('position')
  const stretch = new BufferAttribute(new Float32Array(position.count), 1)
  mesh.geometry.setAttribute('skinStretch', stretch)
  mesh.userData.skinBaseArea = vertexAreas(position, mesh.geometry.getIndex(), new Float64Array(position.count))
  mesh.userData.skinArea = new Float64Array(position.count)
  const uniforms = {
    skinOn: { value: 1 },
    relightOn: { value: enabled ? 1 : 0 },
    relightDir: { value: LIGHT_DIR.clone() },
    relightAmb: { value: AMBIENT },
  }
  material.userData.relight = uniforms
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms)
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec3 normal0;\nattribute float skinStretch;\nvarying vec3 vRelightN;\nvarying vec3 vRelightN0;\nvarying float vSkinStretch;')
      .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\nvRelightN = objectNormal;\nvRelightN0 = normal0;\nvSkinStretch = skinStretch;')
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
uniform float relightOn;
uniform float skinOn;
varying float vSkinStretch;
uniform vec3 relightDir;
uniform float relightAmb;
varying vec3 vRelightN;
varying vec3 vRelightN0;`)
      .replace('#include <map_fragment>', `#include <map_fragment>
{
  float s1 = relightAmb + (1.0 - relightAmb) * max(dot(normalize(vRelightN), relightDir), 0.0);
  float s0 = relightAmb + (1.0 - relightAmb) * max(dot(normalize(vRelightN0), relightDir), 0.0);
  float k = clamp(s1 / max(s0, 1e-3), ${K_MIN.toFixed(2)}, ${K_MAX.toFixed(2)});
  diffuseColor.rgb *= mix(1.0, k, relightOn);
  float st = clamp(vSkinStretch / ${STRETCH_FULL.toFixed(2)}, -1.0, 1.0) * skinOn;
  if (st > 0.0) {
    float l = dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114));
    vec3 pale = mix(diffuseColor.rgb, vec3(l), 0.55) * 1.07 + 0.02;
    diffuseColor.rgb = mix(diffuseColor.rgb, min(pale, vec3(1.0)), ${BLANCH.toFixed(2)} * st);
  } else {
    diffuseColor.rgb *= mix(vec3(1.0), vec3(0.85, 0.79, 0.78), ${FOLD.toFixed(2)} * -st);
  }
}`)
  }
  material.customProgramCacheKey = () => 'relight-v2'
  mesh.material = Array.isArray(mesh.material) ? [material, ...mesh.material.slice(1)] : material
  return uniforms
}

// Öncesi modeli de aynı yöntemle hesaplanmış özgün normalleri kullansın: değişiklik yokken öncesi ve
// sonrası birebir aynı gölgelensin (GLB'nin kendi normalleri motorunkinden biraz farklı olabilir).
export function syncBeforeNormals(before, after) {
  const base = after?.geometry.getAttribute('normal0')
  if (!before || !base || before.geometry.getAttribute('position').count !== base.count) return
  before.geometry.setAttribute('normal', base.clone())
}

// Her deformasyondan sonra: köşe başına alan değişimi (yeni/özgün − 1), shader'a öznitelik olarak.
export function updateSkinStretch(mesh) {
  const stretch = mesh?.geometry.getAttribute('skinStretch')
  const base = mesh?.userData.skinBaseArea
  if (!stretch || !base) return
  const area = vertexAreas(mesh.geometry.getAttribute('position'), mesh.geometry.getIndex(), mesh.userData.skinArea)
  for (let i = 0; i < stretch.count; i++) stretch.setX(i, base[i] > 1e-12 ? area[i] / base[i] - 1 : 0)
  stretch.needsUpdate = true
}

export function setSkinStretch(mesh, enabled) {
  const material = Array.isArray(mesh?.material) ? mesh.material[0] : mesh?.material
  const uniforms = material?.userData.relight
  if (uniforms) uniforms.skinOn.value = enabled ? 1 : 0
}

export function setRelight(mesh, enabled) {
  const material = Array.isArray(mesh?.material) ? mesh.material[0] : mesh?.material
  const uniforms = material?.userData.relight
  if (uniforms) uniforms.relightOn.value = enabled ? 1 : 0
  return Boolean(uniforms)
}
