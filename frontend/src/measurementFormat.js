const decimals = [1, 2].map(digits => new Intl.NumberFormat('tr-TR', {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
}))

export function hasDisplayedDifference(value, digits = 1) {
  return Number.isFinite(value) && Math.abs(value) >= 0.5 / 10 ** digits
}

export function formatMeasurement(value, unit, difference = false, digits = 1) {
  if (!Number.isFinite(value)) return '—'
  const nonzero = hasDisplayedDifference(value, digits)
  const sign = nonzero && value < 0 ? '−' : difference && nonzero ? '+' : ''
  const suffix = unit === '°' ? unit : unit ? ' ' + unit : ''
  return sign + decimals[digits - 1].format(Math.abs(value)) + suffix
}
