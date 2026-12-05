import { Matrix4, PerspectiveCamera, MathUtils } from 'three'

export function createPhotoCamera({ R, t, f, cx, cy, width, height }) {
  const camera = new PerspectiveCamera(MathUtils.radToDeg(2 * Math.atan(height / (2 * f))), width / height, 0.01, 10)
  const view = new Matrix4().set(
    R[0][0], R[0][1], R[0][2], t[0],
    -R[1][0], -R[1][1], -R[1][2], -t[1],
    -R[2][0], -R[2][1], -R[2][2], -t[2],
    0, 0, 0, 1,
  )
  camera.matrixAutoUpdate = false
  camera.matrix.copy(view).invert()
  camera.updateMatrixWorld(true)

  // Three.js ileri ekseni −Z; OpenCV piksel başlangıcı sol üsttür.
  camera.projectionMatrix.elements[8] = 1 - 2 * cx / width
  camera.projectionMatrix.elements[9] = 2 * cy / height - 1
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert()
  return camera
}

export function photoAnchorPoints({ R, t, f, cx, cy, width, height }, anchors) {
  return ['pronasale', 'alar_base_r', 'alar_base_l', 'subnasale'].flatMap(name => {
    const point = anchors?.[name]
    if (!Array.isArray(point) || point.length !== 3 || !point.every(Number.isFinite)) return []
    const [x, y, z] = R.map((row, i) => row[0] * point[0] + row[1] * point[1] + row[2] * point[2] + t[i])
    if (z <= 0) return []
    const u = (f * x / z + cx) / width
    const v = (f * y / z + cy) / height
    return u >= 0 && u <= 1 && v >= 0 && v <= 1 ? [{ name, u, v }] : []
  })
}
