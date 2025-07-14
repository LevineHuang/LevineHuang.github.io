import { renderCard } from './cardRenderer.ts';
import * as fs from 'fs';
import * as path from 'path';
import { promisify } from 'util';
import { exec } from 'child_process';

const execPromise = promisify(exec);

const config = {
  backgroundImage: '/Users/huanglvjun/P01-ApprePaintings/00-画作/001-Seven/01-芦苇.jpeg',
  logoImage: '/Users/huanglvjun/P01-ApprePaintings/00-画作/001-Seven/01-芦苇.jpeg',
  title: '标题文字',
  description: '文字简介文字简介文字简介文字简介文字简介文字简介文字简介。文字简介文字简介文字简介文字简介文字简介文字简介文字简介。',
  width: 800,
  height: 600,
};

renderCard(config).then(async (buffer) => {
  const pngPath = 'output/card.png';
  const jpgPath = 'output/card.jpg';

  fs.writeFileSync(pngPath, buffer);
  console.log('Card rendered successfully as PNG!');

  // Convert PNG to JPG using ImageMagick
  await execPromise(`convert ${pngPath} ${jpgPath}`);
  console.log('Card converted to JPG successfully!');
}).catch((error) => {
  console.error('Error rendering card:', error);
});