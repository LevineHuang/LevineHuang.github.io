import { createCanvas, loadImage } from 'canvas';

interface CardConfig {
  backgroundImage: string;
  logoImage: string;
  title: string;
  description: string;
  width: number;
  height: number;
}

export async function renderCard(config: CardConfig): Promise<Buffer> {
  const canvas = createCanvas(config.width, config.height);
  const ctx = canvas.getContext('2d');

  // Load background image
  const background = await loadImage(config.backgroundImage);
  ctx.drawImage(background, 0, 0, config.width, config.height);

  // Load logo image
  const logo = await loadImage(config.logoImage);
  const logoSize = Math.min(config.width, config.height) / 5;
  ctx.drawImage(logo, config.width / 2 - logoSize / 2, config.height / 10, logoSize, logoSize);

  // Draw title
  ctx.font = 'bold 32px Arial';
  ctx.textAlign = 'center';
  ctx.fillStyle = '#FFFFFF';
  ctx.fillText(config.title, config.width / 2, config.height / 2);

  // Draw description
  ctx.font = '24px Arial';
  ctx.textAlign = 'center';
  ctx.fillStyle = '#FFFFFF';
  ctx.fillText(config.description, config.width / 3, config.height / 2 + 100);

  return canvas.toBuffer();
}