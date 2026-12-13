import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'node:path';
import { readdirSync } from 'node:fs';

const root = import.meta.dirname;

export default defineConfig({
  plugins: [react()],
  base: '/anki-rwkv/',
  publicDir: '../pages',
  appType: 'mpa',
  build: {
    rolldownOptions: {
      input: readdirSync(root).filter(name => name.endsWith('.html')).map(name => resolve(root, name)),
    },
  },
});
