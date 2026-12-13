import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

// Dev: run the API on :8000 and `npm run dev`; production: FastAPI serves ./dist
const api = { target: 'http://localhost:8000' }
export default defineConfig({
  base: './',
  plugins: [react()],
  server: { proxy: { '/infer': api, '/shots': api, '/criticality': api, '/results': api, '/models': api, '/data': api } },
  test: { environment: 'node' },
})
