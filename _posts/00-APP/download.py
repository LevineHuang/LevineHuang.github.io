import asyncio
from douyin_tiktok_scraper.scraper import Scraper

async def download_douyin_video(video_url: str):
    # 初始化爬虫
    api = Scraper()
    
    # 解析视频信息
    result = await api.hybrid_parsing(video_url)
    
    # 提取无水印视频地址
    # 注意：实际返回的字典结构可能需要根据库的版本来调整
    no_watermark_url = result.get('nwm_video_url_HQ')  # 或查看 result 中其他视频链接字段
    
    if no_watermark_url:
        print(f"视频描述: {result.get('desc')}")
        print(f"无水印视频链接: {no_watermark_url}")
        # 这里可以添加用 requests 下载视频的代码
        # video_data = requests.get(no_watermark_url).content
        # with open('video.mp4', 'wb') as f:
        #     f.write(video_data)
    else:
        print("未能提取到视频下载链接。")

# 使用你的链接
video_url = "https://www.douyin.com/video/7493354268502641930"
asyncio.run(download_douyin_video(video_url))