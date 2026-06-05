# Agnes MCP

基于 Agnes AI API 的 MCP 服务器，提供视频生成和图片生成能力

## 安装

```bash
python -m venv venv
venv\Scripts\activate
pip install -e ".[dev]"
```

## 配置

在项目根目录创建 `.env` 文件：

```text
AGNES_API_KEY=your-api-key-here
```

## 启动

```bash
python -m agnes_mcp
```

## 工具

### `create_video_task` — 创建视频生成任务

支持 t2v（文生视频）、i2v（图生视频）、frames2v（关键帧动画）。

### `create_image_task` — 创建图片生成任务

支持 t2i（文生图）、i2i（图生图）。图片支持 URL 和 base64 输入，可混用。

### `get_task` — 查询任务结果

- 图片任务：直接返回已缓存的结果
- 视频任务：可轮询等待完成（设置 `wait=true`）

## 技术栈

- Python 3.10+
- FastMCP（MCP 协议）
- httpx（异步 HTTP）
- pydantic-settings（配置管理）
