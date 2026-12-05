export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'
export const MOCK_API = import.meta.env.VITE_MOCK_API === '1' || new URLSearchParams(window.location.search).has('mock')
