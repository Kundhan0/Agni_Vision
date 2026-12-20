import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const backendHttp = process.env.VITE_BACKEND_HTTP || 'http://127.0.0.1:8026'
const backendWs = process.env.VITE_BACKEND_WS || 'ws://127.0.0.1:8026'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5176,
    proxy: {
      '/api': backendHttp,
      '/evidence': backendHttp,
      '/ws': {
        target: backendWs,
        ws: true,
      },
    },
  },
})
