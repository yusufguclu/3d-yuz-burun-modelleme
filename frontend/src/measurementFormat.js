const decimal = new Intl.NumberFormat('tr-TR', { minimumFractionDigits: 1, maximumFractionDigits: 1 })

export function formatMeasurement(value, unit, difference = false) {
  if (!Number.isFinite(value)) return '—'
  const rounded = Math.round(Math.abs(value) * 10) / 10
  const sign = rounded && value < 0 ? '−' : difference && rounded ? '+' : ''
  const suffix = unit === '°' ? unit : unit ? ' ' + unit : ''
  return sign + decimal.format(rounded) + suffix
}
