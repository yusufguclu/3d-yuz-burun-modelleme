// Deri ışığını şekle uyarlama.
//
// Doku fotoğraftan gelir ve fotoğraftaki ışığı (sırttaki parlama, uç altındaki gölge) taşır. Burun
// değişince doku köşelerle birlikte gerilir ama bu "gömülü" ışık eski şekle göre kalır: kemer insede
// eski kemerin parlaması yerinde durur. Burada her parçada doku rengi şu oranla çarpılır:
//   k = ışık(yeni yüzey yönü) / ışık(özgün yüzey yönü),  ışık(n) = a + (1 − a) · max(0, n · l)
// Değişmeyen yerde k = 1 (hiçbir şey değişmez). l, ön fotoğrafa özgü tipik ışık: önden, biraz yukarıdan.
// Etki [K_MIN, K_MAX] ile sınırlı; aşırı koyu/açık leke çıkmaz.
import { BufferAttribute, Vector3 } from 'three'

const LIGHT_DIR = new Vector3(0.0, 0.45, 1.0).normalize()   // model uzayı: +Y yukarı, +Z yüzün önü
const AMBIENT = 0.4
const K_MIN = 0.72
const K_MAX = 1.3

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
  const uniforms = {
    relightOn: { value: enabled ? 1 : 0 },
    relightDir: { value: LIGHT_DIR.clone() },
    relightAmb: { value: AMBIENT },
  }
  material.userData.relight = uniforms
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, uniforms)
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nattribute vec3 normal0;\nvarying vec3 vRelightN;\nvarying vec3 vRelightN0;')
      .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\nvRelightN = objectNormal;\nvRelightN0 = normal0;')
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
uniform float relightOn;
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
}`)
  }
  material.customProgramCacheKey = () => 'relight-v1'
  mesh.material = material
  return uniforms
}

// Öncesi modeli de aynı yöntemle hesaplanmış özgün normalleri kullansın: değişiklik yokken öncesi ve
// sonrası birebir aynı gölgelensin (GLB'nin kendi normalleri motorunkinden biraz farklı olabilir).
export function syncBeforeNormals(before, after) {
  const base = after?.geometry.getAttribute('normal0')
  if (!before || !base || before.geometry.getAttribute('position').count !== base.count) return
  before.geometry.setAttribute('normal', base.clone())
}

export function setRelight(mesh, enabled) {
  const material = Array.isArray(mesh?.material) ? mesh.material[0] : mesh?.material
  const uniforms = material?.userData.relight
  if (uniforms) uniforms.relightOn.value = enabled ? 1 : 0
  return Boolean(uniforms)
}
