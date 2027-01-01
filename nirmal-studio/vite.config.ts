import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    watch: {
      ignored: ['**/src-tauri/**'],
    },
  },
  build: {
    // The pinned, lazily loaded Three.js renderer is about 537 kB minified.
    chunkSizeWarningLimit: 550,
    rollupOptions: {
      input: {
        main: 'index.html',
        splash: 'splash/index.html',
      },
    },
  },
  envPrefix: ['VITE_', 'TAURI_ENV_'],
})
