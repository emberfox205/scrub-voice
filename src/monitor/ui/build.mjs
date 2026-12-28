import * as esbuild from 'esbuild';
import * as sass from 'sass';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const staticDir = path.resolve(__dirname, '../static');
const vendorDir = path.join(staticDir, 'vendor');
const fontsDir = path.join(vendorDir, 'fonts');

fs.mkdirSync(fontsDir, { recursive: true });

// 1. Bundle selected Carbon Web Components into single offline ESM/IIFE script
await esbuild.build({
  entryPoints: [path.join(__dirname, 'carbon-entry.js')],
  bundle: true,
  minify: true,
  format: 'iife',
  outfile: path.join(vendorDir, 'carbon-components.js'),
  logLevel: 'info',
});

// 2. Copy Latin1 woff2 fonts (400 Regular & 600 SemiBold) for IBM Plex Sans & Mono
const fontCopies = [
  [
    path.join(__dirname, 'node_modules/@ibm/plex-sans/fonts/split/woff2/IBMPlexSans-Regular-Latin1.woff2'),
    path.join(fontsDir, 'IBMPlexSans-Regular-Latin1.woff2'),
  ],
  [
    path.join(__dirname, 'node_modules/@ibm/plex-sans/fonts/split/woff2/IBMPlexSans-SemiBold-Latin1.woff2'),
    path.join(fontsDir, 'IBMPlexSans-SemiBold-Latin1.woff2'),
  ],
  [
    path.join(__dirname, 'node_modules/@ibm/plex-mono/fonts/split/woff2/IBMPlexMono-Regular-Latin1.woff2'),
    path.join(fontsDir, 'IBMPlexMono-Regular-Latin1.woff2'),
  ],
  [
    path.join(__dirname, 'node_modules/@ibm/plex-mono/fonts/split/woff2/IBMPlexMono-SemiBold-Latin1.woff2'),
    path.join(fontsDir, 'IBMPlexMono-SemiBold-Latin1.woff2'),
  ],
];

for (const [src, dst] of fontCopies) {
  fs.copyFileSync(src, dst);
}

const fontFacesCss = `
@font-face {
  font-family: "IBM Plex Sans";
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url("/static/vendor/fonts/IBMPlexSans-Regular-Latin1.woff2") format("woff2");
}
@font-face {
  font-family: "IBM Plex Sans";
  font-style: normal;
  font-weight: 600;
  font-display: swap;
  src: url("/static/vendor/fonts/IBMPlexSans-SemiBold-Latin1.woff2") format("woff2");
}
@font-face {
  font-family: "IBM Plex Mono";
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url("/static/vendor/fonts/IBMPlexMono-Regular-Latin1.woff2") format("woff2");
}
@font-face {
  font-family: "IBM Plex Mono";
  font-style: normal;
  font-weight: 600;
  font-display: swap;
  src: url("/static/vendor/fonts/IBMPlexMono-SemiBold-Latin1.woff2") format("woff2");
}
`;

// 3. Compile Carbon g100 theme, reset, type classes, and 2x Grid CSS
const carbonResult = sass.compile(path.join(__dirname, 'carbon-theme.scss'), {
  loadPaths: [path.join(__dirname, 'node_modules')],
  style: 'compressed',
  quietDeps: true,
});

fs.writeFileSync(
  path.join(vendorDir, 'carbon-styles.css'),
  `${fontFacesCss}\n${carbonResult.css}`,
  'utf8',
);

// 4. Compile authored monitor layout SCSS into static/style.css
const monitorResult = sass.compile(path.join(__dirname, 'monitor.scss'), {
  loadPaths: [path.join(__dirname, 'node_modules')],
  style: 'expanded',
  quietDeps: true,
});

fs.writeFileSync(path.join(staticDir, 'style.css'), monitorResult.css, 'utf8');
console.log('Carbon UI build complete.');
