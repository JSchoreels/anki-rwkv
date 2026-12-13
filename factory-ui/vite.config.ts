import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'node:path';

export default defineConfig({
  plugins: [react()],
  base: '/anki-rwkv/',
  publicDir: '../pages',
  appType: 'mpa',
  build: {
    rolldownOptions: {
      input: [
        resolve(import.meta.dirname, 'factory.html'),
        resolve(import.meta.dirname, 'factory-archive.html'),
      ],
    },
  },
});
