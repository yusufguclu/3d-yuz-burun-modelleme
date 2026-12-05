export const MOCK_API = import.meta.env.VITE_MOCK_API === '1' || new URLSearchParams(window.location.search).has('mock')
