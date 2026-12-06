import { defineConfig } from 'vite'
import tailwindcss from '@tailwindcss/vite'

const target = process.env.VITE_API_TARGET || 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [tailwindcss()],
  server: {
    host: process.env.VITE_HOST === '1',
    port: 5173,
    proxy: { '/api': target, '/outputs': target, '/saved': target },
  },
  publicDir: '../assets',
})
