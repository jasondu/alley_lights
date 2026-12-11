import { cp } from 'node:fs/promises';
import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  publicDir: 'docs',
  build: { copyPublicDir: false },
  plugins: [{
    name: 'copy-relight-assets',
    async writeBundle() {
      await Promise.all([
        cp('docs/Image', 'dist/Image', { recursive: true }),
        cp('docs/layers', 'dist/layers', { recursive: true }),
      ]);
    },
  }],
});
